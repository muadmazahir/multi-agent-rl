"""Independent actor-critic: each agent learns its own state-value baseline."""

import torch
from torch import nn
from torch.distributions import Categorical

from common import BATCH_EPISODES, SEED, UPDATES, collect, evaluate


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
    print(f"IAC    0: {evaluate(policies)}")

    for update in range(1, updates + 1):
        states, actions, returns, weights = collect(policies)
        values = torch.cat([critic(states) for critic in critics], dim=1)

        critic_loss = (values - returns[:, None]).square().mean()
        critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_optimizer.step()

        values = torch.cat([critic(states) for critic in critics], dim=1)
        advantage = (returns[:, None] - values).detach()

        # Same policy-gradient update as COMA; only the advantage differs.
        log_probs = torch.stack(
            [
                Categorical(logits=policy(states)).log_prob(actions[:, i])
                for i, policy in enumerate(policies)
            ],
            dim=1,
        )
        actor_loss = -(weights[:, None] * log_probs * advantage).sum() / BATCH_EPISODES
        actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_optimizer.step()
        if update % 50 == 0 or update == updates:
            print(f"IAC {update:4d}: {evaluate(policies)}")
    return policies


if __name__ == "__main__":
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    train()
