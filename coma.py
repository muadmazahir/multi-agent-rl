"""COMA: a shared Q critic and a counterfactual baseline for each agent."""

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn.functional import one_hot

from common import BATCH_EPISODES, SEED, UPDATES, collect, evaluate


def critic_inputs(states, actions, agent):
    """Condition on the state, teammate action, and focal agent identity."""
    # Exclude this agent's action: all three alternatives are output together.
    # PyTorch exposes one_hot as a callable C extension.
    other_action = one_hot(actions[:, 1 - agent], 3).float()  # pylint: disable=not-callable
    identity = torch.full((len(states), 1), float(agent))
    return torch.cat((states, other_action, identity), dim=1)


def counterfactual_advantage(q_values, probabilities, actions):
    """Subtract the policy-weighted alternatives from the chosen action value."""
    chosen_q = q_values.gather(1, actions[:, None]).squeeze(1)
    baseline = (probabilities * q_values).sum(dim=1)
    return (chosen_q - baseline).detach()


def train(updates=UPDATES):
    """Collect episodes, update the actors and critic, and report progress."""
    # Two independent actors: state (3) -> hidden (32) -> action logits (3).
    policies = nn.ModuleList(
        [nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 3)) for _ in range(2)]
    )
    # State (3) + teammate action (3) + agent ID (1) -> three action values.
    critic = nn.Sequential(nn.Linear(7, 32), nn.Tanh(), nn.Linear(32, 3))
    actor_optimizer = torch.optim.Adam(policies.parameters(), lr=0.003)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=0.01)
    print(f"COMA    0: {evaluate(policies)}")

    for update in range(1, updates + 1):
        states, actions, returns, weights = collect(policies)
        inputs = [critic_inputs(states, actions, i) for i in range(2)]
        q_values = torch.stack([critic(x) for x in inputs], dim=1)
        chosen_q = q_values.gather(2, actions[:, :, None]).squeeze(2)

        # Train only observed actions. Counterfactuals are learned across samples.
        critic_loss = (chosen_q - returns[:, None]).square().mean()
        critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_optimizer.step()

        actor_loss = 0
        for i, policy in enumerate(policies):
            distribution = Categorical(logits=policy(states))
            advantage = counterfactual_advantage(
                critic(inputs[i]), distribution.probs, actions[:, i]
            )
            actor_loss -= (
                weights * distribution.log_prob(actions[:, i]) * advantage
            ).sum() / BATCH_EPISODES
        actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_optimizer.step()
        if update % 50 == 0 or update == updates:
            print(f"COMA {update:4d}: {evaluate(policies)}")
    return policies


if __name__ == "__main__":
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    train()
