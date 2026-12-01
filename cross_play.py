"""Cross-play: can agents from separately trained teams coordinate with each other?

Train several teams per algorithm, each with a different seed. Then pair agent 0
(who starts on the left) from team i with agent 1 (who starts on the right) from
team j and measure how often they meet. Cell (i, j) of each matrix is that pairing.

The diagonal is self-play: partners who trained together. The off-diagonal cells
are cross-play: partners who have never met. A large drop from diagonal to
off-diagonal means each team settled on its own arbitrary convention.

All pairings play the ordinary, unmirrored game, so Other-Play agents are judged
on the same task as everyone else.

    poetry run python cross_play.py                # 5 seeds, every algorithm
    poetry run python cross_play.py --seeds 8 --algorithms ippo ippo_other_play
"""

import argparse
import contextlib
import io
import json

import torch

import coma
import iac
import ippo
import ippo_other_play
import mappo
from common import UPDATES, evaluation_stats

ALGORITHMS = {
    "iac": iac.train,
    "coma": coma.train,
    "ippo": ippo.train,
    "mappo": mappo.train,
    "ippo_other_play": ippo_other_play.train,
}


def train_teams(train, seeds, updates):
    """Train one team per seed, hiding the per-update progress reports."""
    teams = []
    for seed in seeds:
        torch.manual_seed(seed)
        with contextlib.redirect_stdout(io.StringIO()):
            teams.append(train(updates))
    return teams


def cross_play_matrix(teams, episodes=200):
    """Success rate and mean return for every (left agent's team, right agent's team)."""
    success = torch.zeros(len(teams), len(teams))
    returns = torch.zeros(len(teams), len(teams))
    for i, left_team in enumerate(teams):
        for j, right_team in enumerate(teams):
            success[i, j], returns[i, j] = evaluation_stats(
                [left_team[0], right_team[1]], episodes
            )
    return success, returns


def summarise(matrix):
    """Split a matrix into its self-play diagonal and cross-play off-diagonal."""
    self_play = matrix.diagonal()
    cross_play = matrix[~torch.eye(len(matrix), dtype=torch.bool)]
    return {
        "self_play_mean": self_play.mean().item(),
        "cross_play_mean": cross_play.mean().item(),
        "cross_play_worst": cross_play.min().item(),
    }


def format_matrix(matrix):
    """Render success rates as a small table: rows = left agent's team, columns = right."""
    header = "left \\ right " + "".join(f"{j:>7}" for j in range(len(matrix)))
    rows = [
        f"{i:>12} " + "".join(f"{value:>7.0%}" for value in row)
        for i, row in enumerate(matrix.tolist())
    ]
    return "\n".join([header, *rows])


def main():
    """Run the cross-play experiment and print one matrix per algorithm."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5, help="teams per algorithm")
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument(
        "--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS)
    )
    parser.add_argument("--output", help="optional path for a JSON copy of results")
    args = parser.parse_args()
    torch.set_num_threads(1)

    results = {}
    for name in args.algorithms:
        print(f"\n== {name}: training {args.seeds} teams ==", flush=True)
        teams = train_teams(ALGORITHMS[name], range(args.seeds), args.updates)
        success, returns = cross_play_matrix(teams)
        summary = summarise(success)
        print("Success rate:")
        print(format_matrix(success))
        print(
            f"self-play {summary['self_play_mean']:.1%} | "
            f"cross-play {summary['cross_play_mean']:.1%} "
            f"(worst pairing {summary['cross_play_worst']:.1%})"
        )
        results[name] = {
            **summary,
            "success": success.tolist(),
            "return": returns.tolist(),
        }

    print("\n== Summary (success rate) ==")
    print(f"{'algorithm':<16}{'self-play':>11}{'cross-play':>12}{'worst':>8}")
    for name, result in results.items():
        print(
            f"{name:<16}{result['self_play_mean']:>11.1%}"
            f"{result['cross_play_mean']:>12.1%}{result['cross_play_worst']:>8.1%}"
        )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            json.dump(
                {"seeds": args.seeds, "updates": args.updates, "results": results},
                file,
                indent=2,
            )
        print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
