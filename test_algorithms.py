"""Small checks for errors that can silently change the algorithm."""

import unittest

import torch

import common
import ippo_other_play
from coma import counterfactual_advantage, critic_inputs
from cross_play import cross_play_matrix, summarise


class AlgorithmTests(unittest.TestCase):
    """Algorithmtests."""

    def test_environment(self):
        """Environment."""
        env = common.Rendezvous()
        self.assertEqual(env.step(torch.tensor([2, 0])), (-0.05, False))
        self.assertEqual(env.positions.tolist(), [1, 3])
        self.assertEqual(env.step(torch.tensor([2, 0])), (1.0, True))
        self.assertEqual(env.positions.tolist(), [2, 2])

    def test_timeout_and_boundaries(self):
        """Timeout and boundaries."""
        env = common.Rendezvous()
        for step in range(8):
            self.assertEqual(env.step(torch.tensor([0, 2])), (-0.05, step == 7))
        self.assertEqual(env.positions.tolist(), [0, 4])
        self.assertEqual(env.state()[-1].item(), 0)

    def test_returns(self):
        """Returns."""
        self.assertEqual(common.discounted_returns([1.0]), [1.0])
        self.assertAlmostEqual(common.discounted_returns([-0.05, 1.0])[0], 0.90)

    def test_counterfactual_example_and_detach(self):
        """Counterfactual example and detach."""
        q = torch.tensor([[10.0, 0.0], [0.0, 10.0]], requires_grad=True)
        p = torch.tensor([[0.8, 0.2], [0.4, 0.6]], requires_grad=True)
        advantage = counterfactual_advantage(q, p, torch.tensor([0, 1]))
        torch.testing.assert_close(advantage, torch.tensor([2.0, 4.0]))
        self.assertFalse(advantage.requires_grad)
        # A policy-weighted baseline makes the expected advantage zero.
        all_advantages = q - (p * q).sum(1, keepdim=True)
        torch.testing.assert_close((p * all_advantages).sum(1), torch.zeros(2))

    def test_critic_excludes_own_action(self):
        """Critic excludes own action."""
        states = torch.zeros(2, 3)
        for agent in range(2):
            actions = torch.tensor([[0, 1], [2, 0]])
            original = critic_inputs(states, actions, agent)
            actions[:, agent] = (actions[:, agent] + 1) % 3
            torch.testing.assert_close(original, critic_inputs(states, actions, agent))
            actions[:, 1 - agent] = (actions[:, 1 - agent] + 1) % 3
            self.assertFalse(
                torch.equal(original, critic_inputs(states, actions, agent))
            )


class PPOObjectiveTests(unittest.TestCase):
    """Check the clipped objective shared by IPPO, MAPPO and Other-Play."""

    objective = staticmethod(common.clipped_objective)

    def test_clipping_both_signs(self):
        """Clipping both signs."""
        # Clip only changes that improve the surrogate too far; don't hide bad moves.
        ratios = torch.tensor([1.5, 0.5, 1.5, 0.5])
        advantages = torch.tensor([2.0, 2.0, -2.0, -2.0])
        objective = self.objective(ratios.log(), torch.zeros(4), advantages)
        torch.testing.assert_close(objective, torch.tensor([2.4, 1.0, -3.0, -1.6]))

    def test_per_agent_ratios_and_shared_advantage(self):
        """Per agent ratios and shared advantage."""
        new = torch.tensor([[0.3, 0.2]]).log()
        old = torch.tensor([[0.25, 0.4]]).log()
        result = self.objective(new, old, torch.tensor([[2.0]]))
        self.assertEqual(result.shape, (1, 2))
        torch.testing.assert_close(result, torch.tensor([[2.4, 1.0]]))

    def test_fixed_rollout_data_has_no_gradients(self):
        """Fixed rollout data has no gradients."""
        new = torch.zeros(2, requires_grad=True)
        old = torch.zeros(2, requires_grad=True)
        advantage = torch.tensor([2.0, -2.0], requires_grad=True)
        self.objective(new, old, advantage).sum().backward()
        torch.testing.assert_close(new.grad, torch.tensor([2.0, -2.0]))
        self.assertIsNone(old.grad)
        self.assertIsNone(advantage.grad)

    def test_saturated_clipping_stops_gradient(self):
        """Saturated clipping stops gradient."""
        new = torch.tensor([1.5, 0.5]).log().requires_grad_()
        self.objective(new, torch.zeros(2), torch.tensor([2.0, -2.0])).sum().backward()
        torch.testing.assert_close(new.grad, torch.zeros(2))


class OtherPlayTests(unittest.TestCase):
    """Check the game symmetry and local likelihoods used by Other-Play."""

    def test_independent_views(self):
        """Each agent receives its own frame; time and identity stay intact."""
        state = torch.tensor([0.25, 1.0, 0.5])
        views = ippo_other_play.observations(state, torch.tensor([False, True]))
        torch.testing.assert_close(
            views, torch.tensor([[0.25, 1.0, 0.5], [0.75, 0.0, 0.5]])
        )
        torch.testing.assert_close(state, torch.tensor([0.25, 1.0, 0.5]))

    def test_reflection_preserves_transitions(self):
        """Reflecting positions and actions preserves rewards, including boundaries."""
        for left in range(5):
            for right in range(5):
                for first in range(3):
                    for second in range(3):
                        env = common.Rendezvous()
                        reflected = common.Rendezvous()
                        env.positions = torch.tensor([left, right])
                        reflected.positions = 4 - env.positions
                        actions = torch.tensor([first, second])
                        mapped = ippo_other_play.environment_actions(
                            actions, torch.tensor([True, True])
                        )
                        self.assertEqual(env.step(actions), reflected.step(mapped))
                        torch.testing.assert_close(
                            reflected.positions, 4 - env.positions
                        )

    def test_local_action_likelihoods(self):
        """PPO evaluates each actor on its stored private observation."""
        policies = [torch.nn.Identity(), torch.nn.Identity()]
        states = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]])
        actions = torch.tensor([[2, 0]])
        expected = (
            torch.log_softmax(states, dim=-1)
            .gather(2, actions.unsqueeze(-1))
            .squeeze(-1)
        )
        torch.testing.assert_close(
            ippo_other_play.action_log_probs(policies, states, actions), expected
        )


def fixed_policy(action):
    """A policy that (almost surely) always picks one action: 0 left, 1 stay, 2 right."""
    logits = torch.full((3,), -100.0)
    logits[action] = 100.0
    return lambda state: logits


class CrossPlayTests(unittest.TestCase):
    """Check pairing orientation and the self-play / cross-play split."""

    def test_rows_are_left_agents_and_columns_are_right_agents(self):
        """Mixing teams with different meeting conventions breaks only one pairing."""
        # Team 0 meets at the right wall: the left agent walks over, the right one waits.
        # Team 1 meets at the left wall: the left agent waits, the right one walks over.
        teams = [
            [fixed_policy(2), fixed_policy(1)],
            [fixed_policy(1), fixed_policy(0)],
        ]
        success, returns = cross_play_matrix(teams, episodes=5)
        # Walker meets walker; waiter (team 1, left) with waiter (team 0, right) never meets.
        torch.testing.assert_close(success, torch.tensor([[1.0, 1.0], [0.0, 1.0]]))
        self.assertGreater(returns[0, 1], returns[0, 0])  # meeting mid-line is faster

    def test_summary_separates_diagonal(self):
        """Self-play is the diagonal; cross-play is everything else."""
        summary = summarise(torch.tensor([[1.0, 0.5], [0.0, 0.9]]))
        self.assertAlmostEqual(summary["self_play_mean"], 0.95, places=6)
        self.assertAlmostEqual(summary["cross_play_mean"], 0.25, places=6)
        self.assertEqual(summary["cross_play_worst"], 0.0)


if __name__ == "__main__":
    unittest.main()
