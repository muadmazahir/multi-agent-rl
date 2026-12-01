"""IPPO+OP + Other-Play: independently mirror each agent's coordinates per episode."""

import torch
from torch import nn
from torch.distributions import Categorical

from common import (
    BATCH_EPISODES,
    EPOCHS,
    GAMMA,
    SEED,
    UPDATES,
    Rendezvous,
    clipped_objective,
    discounted_returns,
)


def observations(state, mirrored):
    """Give each agent its own coordinate frame, preserving agent identity and time."""
    views = state.repeat(2, 1)
    # Reflect BOTH positions; do not swap the two agents' identities.
    views[:, :2] = torch.where(mirrored[:, None], 1 - views[:, :2], views[:, :2])
    return views


def environment_actions(actions, mirrored):
    """Undo each agent's relabelling: left <-> right, stay remains stay."""
    return torch.where(mirrored, 2 - actions, actions)


@torch.no_grad()
def collect(policies, episodes=BATCH_EPISODES):
    """Sample fresh episodes and flatten them into a training batch."""
    states, actions, returns, weights = [], [], [], []
    for _ in range(episodes):
        env, rewards = Rendezvous(), []
        # Independent symmetries, fixed throughout this episode.
        mirrored = torch.randint(2, (2,)).bool()
        done = False
        while not done:
            state = observations(env.state(), mirrored)
            action = torch.stack(
                [
                    Categorical(logits=p(state[i])).sample()
                    for i, p in enumerate(policies)
                ]
            )
            # Store LOCAL observations and LOCAL actions for PPO likelihoods.
            states.append(state)
            actions.append(action)
            weights.append(GAMMA**env.time)
            reward, done = env.step(environment_actions(action, mirrored))
            rewards.append(reward)
        returns.extend(discounted_returns(rewards))
    return (
        torch.stack(states),
        torch.stack(actions),
        torch.tensor(returns),
        torch.tensor(weights),
    )


@torch.no_grad()
def evaluate(policies, episodes=200):
    """Measure success and return without changing training randomness."""
    # Keep evaluation from changing the next training batch's random samples.
    with torch.random.fork_rng():
        torch.manual_seed(12345)
        wins, total = 0, 0.0
        for episode in range(episodes):
            env, rewards = Rendezvous(), []
            # Cover all four frame pairs equally (with the default 200 episodes).
            mirrored = torch.tensor([bool(episode % 2), bool((episode // 2) % 2)])
            done = False
            while not done:
                state = observations(env.state(), mirrored)
                action = torch.stack(
                    [
                        Categorical(logits=p(state[i])).sample()
                        for i, p in enumerate(policies)
                    ]
                )
                reward, done = env.step(environment_actions(action, mirrored))
                rewards.append(reward)
            wins += reward == 1.0
            total += discounted_returns(rewards)[0]
    return f"success={wins / episodes:.1%} return={total / episodes:.3f}"


def action_log_probs(policies, states, actions):
    """Return a separate sampled-action log-probability for each actor."""
    # One ratio per agent, not the product of agents' action probabilities.
    return torch.stack(
        [
            Categorical(logits=policy(states[:, i])).log_prob(actions[:, i])
            for i, policy in enumerate(policies)
        ],
        dim=1,
    )


def train(updates=UPDATES):
    """Collect episodes, update the actors and critic, and report progress."""
    # Two independent actors: private coordinate view (3) -> hidden (32) -> action logits (3).
    policies = nn.ModuleList(
        [nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 3)) for _ in range(2)]
    )
    # One value network per agent, each predicting its expected team return.
    critics = nn.ModuleList(
        [nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 1)) for _ in range(2)]
    )
    actor_optimizer = torch.optim.Adam(policies.parameters(), lr=0.003)
    critic_optimizer = torch.optim.Adam(critics.parameters(), lr=0.01)
    print(f"IPPO+OP    0: {evaluate(policies)}")

    for update in range(1, updates + 1):
        states, actions, returns, weights = collect(policies)
        # Freeze the behaviour policy and baseline before any updates to this batch.
        with torch.no_grad():
            old_log_probs = action_log_probs(policies, states, actions)
            values = torch.cat(
                [critic(states[:, i]) for i, critic in enumerate(critics)], dim=1
            )
            advantages = returns[:, None] - values

        for _ in range(EPOCHS):
            log_probs = action_log_probs(policies, states, actions)
            objective = clipped_objective(log_probs, old_log_probs, advantages)
            actor_loss = -(weights[:, None] * objective).sum() / BATCH_EPISODES
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            values = torch.cat(
                [critic(states[:, i]) for i, critic in enumerate(critics)], dim=1
            )
            critic_loss = (values - returns[:, None]).square().mean()
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

        if update % 50 == 0 or update == updates:
            print(f"IPPO+OP {update:4d}: {evaluate(policies)}")
    return policies


if __name__ == "__main__":
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    train()
