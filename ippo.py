"""Independent PPO: each actor has its own state-value critic."""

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
    # One value network per agent, each predicting its expected team return.
    critics = nn.ModuleList(
        [nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 1)) for _ in range(2)]
    )
    actor_optimizer = torch.optim.Adam(policies.parameters(), lr=0.003)
    critic_optimizer = torch.optim.Adam(critics.parameters(), lr=0.01)
    print(f"IPPO    0: {evaluate(policies)}")

    for update in range(1, updates + 1):
        states, actions, returns, weights = collect(policies)
        # Freeze the behaviour policy and baseline before any updates to this batch.
        with torch.no_grad():
            old_log_probs = action_log_probs(policies, states, actions)
            values = torch.cat([critic(states) for critic in critics], dim=1)
            advantages = returns[:, None] - values

        for _ in range(EPOCHS):
            log_probs = action_log_probs(policies, states, actions)
            objective = clipped_objective(log_probs, old_log_probs, advantages)
            actor_loss = -(weights[:, None] * objective).sum() / BATCH_EPISODES
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            values = torch.cat([critic(states) for critic in critics], dim=1)
            critic_loss = (values - returns[:, None]).square().mean()
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

        if update % 50 == 0 or update == updates:
            print(f"IPPO {update:4d}: {evaluate(policies)}")
    return policies


if __name__ == "__main__":
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    train()
