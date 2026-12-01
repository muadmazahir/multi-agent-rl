"""Multi-Agent PPO: decentralised actors and one central team-value critic."""

import torch
from torch import nn

from common import (
    BATCH_EPISODES,
    EPOCHS,
    SEED,
    UPDATES,
    action_log_probs,
    clipped_objective,
    collect,
    evaluate,
)


def train(updates=UPDATES):
    """Collect episodes, update the actors and critic, and report progress."""
    # Two independent actors: state (3) -> hidden (32) -> action logits (3).
    policies = nn.ModuleList(
        [nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 3)) for _ in range(2)]
    )
    # One central critic: global state (3) -> shared expected team return (1).
    critic = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 1))
    actor_optimizer = torch.optim.Adam(policies.parameters(), lr=0.003)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=0.01)
    print(f"MAPPO    0: {evaluate(policies)}")

    for update in range(1, updates + 1):
        states, actions, returns, weights = collect(policies)
        # Freeze the behaviour policy and baseline before any updates to this batch.
        with torch.no_grad():
            old_log_probs = action_log_probs(policies, states, actions)
            values = critic(states)
            advantages = returns[:, None] - values  # Broadcast to both actors.

        for _ in range(EPOCHS):
            log_probs = action_log_probs(policies, states, actions)
            objective = clipped_objective(log_probs, old_log_probs, advantages)
            actor_loss = -(weights[:, None] * objective).sum() / BATCH_EPISODES
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            values = critic(states)
            critic_loss = (values - returns[:, None]).square().mean()
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

        if update % 50 == 0 or update == updates:
            print(f"MAPPO {update:4d}: {evaluate(policies)}")
    return policies


if __name__ == "__main__":
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    train()
