"""The shared environment, hyperparameters and rollout helpers."""

import torch
from torch.distributions import Categorical

SEED = 0
UPDATES = 200
GAMMA = 0.95
HORIZON = 8
BATCH_EPISODES = 32
EPOCHS = 4
CLIP = 0.2


class Rendezvous:
    """A cooperative game: two agents on a five-cell line must land on the same cell.

    The agents start at opposite ends, [A, ., ., ., B], and every step both pick an
    action at the same time without seeing the other's choice. They share one reward:
    +1 when they meet and -0.05 for every step they don't. An episode ends when they
    meet or after HORIZON (8) steps, whichever comes first.

    The best play is for both to step inward twice and meet in the middle (cell 2),
    for a discounted return of -0.05 + 0.95 * 1 = 0.90. Because several meeting
    points are equally good, the agents must settle on a shared convention, which is
    what makes this a coordination problem rather than two single-agent ones.
    """

    def __init__(self):
        # Agent 0 starts on the leftmost cell, agent 1 on the rightmost.
        self.positions = torch.tensor([0, 4])
        # Number of steps taken so far in this episode.
        self.time = 0

    def state(self):
        """Return what both agents observe: [pos_0 / 4, pos_1 / 4, time remaining].

        Every entry is scaled to [0, 1] so the networks see similar-sized inputs.
        Time remaining is 1 at the first decision and 1/8 at the last one; it
        reaches 0 only once the episode has timed out. Both agents receive this
        same vector, so the game is fully observed; there is no hidden
        information, only simultaneous decisions.
        """
        return torch.cat(
            (self.positions.float() / 4, torch.tensor([1 - self.time / HORIZON]))
        )

    def step(self, actions):
        """Move both agents at once and return (shared reward, episode done).

        `actions` holds one action per agent: 0 = left, 1 = stay, 2 = right.
        Subtracting 1 turns these into moves of -1, 0 or +1. Moves off either end
        are clamped, so an agent pushing against a wall stays where it is.

        Only landing on the same cell counts as meeting. Two adjacent agents that
        both step toward each other swap places and miss, so the agents must agree
        on who moves and who waits once they are next to each other.
        """
        self.positions = (self.positions + actions - 1).clamp(0, 4)
        self.time += 1
        met = bool(self.positions[0] == self.positions[1])
        return (1.0 if met else -0.05), met or self.time == HORIZON


def discounted_returns(rewards):
    """Compute reward-to-go separately within one completed episode."""
    returns, value = [], 0.0
    for reward in reversed(rewards):
        value = reward + GAMMA * value
        returns.append(value)
    return list(reversed(returns))


@torch.no_grad()
def collect(policies, episodes=BATCH_EPISODES):
    """Sample fresh episodes and flatten them into a training batch."""
    states, actions, returns, weights = [], [], [], []
    for _ in range(episodes):
        env, rewards = Rendezvous(), []
        done = False
        while not done:
            state = env.state()
            action = torch.stack(
                [Categorical(logits=p(state)).sample() for p in policies]
            )
            states.append(state)
            actions.append(action)
            weights.append(GAMMA**env.time)
            reward, done = env.step(action)
            rewards.append(reward)
        returns.extend(discounted_returns(rewards))
    return (
        torch.stack(states),
        torch.stack(actions),
        torch.tensor(returns),
        torch.tensor(weights),
    )


@torch.no_grad()
def evaluation_stats(policies, episodes=200):
    """Return success rate and mean return without changing training randomness."""
    # Keep evaluation from changing the next training batch's random samples.
    with torch.random.fork_rng():
        torch.manual_seed(12345)
        wins, total = 0, 0.0
        for _ in range(episodes):
            env, rewards = Rendezvous(), []
            done = False
            while not done:
                state = env.state()
                action = torch.stack(
                    [Categorical(logits=p(state)).sample() for p in policies]
                )
                reward, done = env.step(action)
                rewards.append(reward)
            wins += reward == 1.0
            total += discounted_returns(rewards)[0]
    return wins / episodes, total / episodes


def evaluate(policies, episodes=200):
    """Format success rate and mean return for progress reports."""
    success, mean_return = evaluation_stats(policies, episodes)
    return f"success={success:.1%} return={mean_return:.3f}"


def action_log_probs(policies, states, actions):
    """Return a separate sampled-action log-probability for each actor."""
    # One ratio per agent, not the product of agents' action probabilities.
    return torch.stack(
        [
            Categorical(logits=policy(states)).log_prob(actions[:, i])
            for i, policy in enumerate(policies)
        ],
        dim=1,
    )


def clipped_objective(log_probs, old_log_probs, advantages):
    """Clip favourable policy-ratio changes while retaining unfavourable ones."""
    ratios = (log_probs - old_log_probs.detach()).exp()
    advantages = advantages.detach()
    return torch.minimum(
        ratios * advantages, ratios.clamp(1 - CLIP, 1 + CLIP) * advantages
    )
