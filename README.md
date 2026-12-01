# Minimal multi-agent RL

Five small PyTorch implementations for learning and comparing cooperative RL.
Each file is self-contained: environment, models, training and evaluation.
Code is intentionally repeated so you can read one algorithm without shared abstractions.

## Algorithms

| File | Algorithm | Key idea |
|---|---|---|
| [iac.py](iac.py) | Independent Actor-Critic | Separate actor and state-value critic per agent. |
| [coma.py](coma.py) | COMA | Central action-value critic; counterfactual baseline averages over one agent's actions while holding its teammate's action fixed. |
| [ippo.py](ippo.py) | Independent PPO | Separate critics with clipped, per-agent policy updates. |
| [mappo.py](mappo.py) | Multi-Agent PPO | PPO actors with a shared central state-value critic. |
| [ippo_other_play.py](ippo_other_play.py) | IPPO + Other-Play | IPPO with independently mirrored observations and actions for each agent, fixed per episode. |

Start with IAC versus COMA to understand credit assignment, then compare IPPO
with MAPPO and Other-Play.

## Run

Requires Python 3.11 and Poetry. PyTorch is the only runtime dependency.

```sh
poetry install
poetry run python iac.py
poetry run python coma.py
poetry run python ippo.py
poetry run python mappo.py
poetry run python ippo_other_play.py
```

Each runs 200 updates of 32 episodes with seed 0. Hyperparameters are
constants at the top of `common.py`.
Reports show success rate and mean discounted return over 200 evaluation episodes.

## Shared task

Two agents start at opposite ends of a five-cell line: `[A, ., ., ., B]`.
They simultaneously choose left, stay or right, earning +1 when they meet and
−0.05 otherwise. Episodes end on meeting or after eight moves. Both observe both
positions and remaining time. With discount 0.95, the optimal return is 0.90.

Other-Play independently reflects each agent's coordinate frame and maps its
chosen actions back to the environment. PPO learns from the stored local views
and actions. Evaluation covers all four frame combinations. To measure cross-play,
train two teams with different seeds and call `evaluate([team_a[0], team_b[1]])`;
repeat with the opposite pairing.

## Simplifications

These are teaching examples, not benchmark reproductions. They use small networks
and complete-episode returns, without recurrent memory, GAE or entropy bonuses.
PPO uses four full-batch epochs with frozen old probabilities and advantages.

Because the task is fully observed, MAPPO's critic gets no extra information here;
its difference from IPPO is shared value estimation. Other-Play demonstrates
symmetry-based training, not the paper's SAD learner. Success on this toy task
alone does not establish an advantage or coordination with unfamiliar partners.

## Cross-play experiment

[cross_play.py](cross_play.py) tests coordination with unfamiliar partners. For
each algorithm it trains several teams with different seeds, then pairs agent 0
from team *i* with agent 1 from team *j* in the ordinary game. The matrix
diagonal is self-play; the off-diagonal cells are cross-play.

```sh
poetry run python cross_play.py
poetry run python cross_play.py --seeds 8 --algorithms ippo ippo_other_play --output results.json
```

Other-Play only removes conventions tied to the left–right mirror symmetry.
Each agent keeps its own network, so teams can still settle on different role
conventions (who moves and who waits), and cross-play can drop for that reason.

## Checks and references

```sh
make test
make lint
```

[COMA](https://arxiv.org/abs/1705.08926) ·
[PPO](https://arxiv.org/abs/1707.06347) ·
[MAPPO](https://arxiv.org/abs/2103.01955) ·
[Other-Play](https://proceedings.mlr.press/v119/hu20a.html)
