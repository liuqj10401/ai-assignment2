"""Tests of part D: Q-learning. Learning is random: the tests fix the seed of the random module,
and only check what holds for any correct implementation, with a wide margin."""
import random
import unittest

from algorithms.planning import evaluate_policy, value_iteration
from algorithms.qlearning import epsilon_greedy, learned_policy, q_learning
from core.qtable import QTable
from problems.agents import nasty_model
from problems.mdp2048 import Game2048MDP
from core.environment import Environment
from tests.helpers import Chain, Gamble


class CountingSteps(Environment[str, str]):
    def __init__(self, env: Environment[str, str]) -> None:
        self.env, self.steps = env, 0

    def reset(self) -> str:
        return self.env.reset()

    def actions(self, state: str) -> list[str]:
        return self.env.actions(state)

    def step(self, state: str, action: str) -> tuple[str, float, bool]:
        self.steps += 1
        return self.env.step(state, action)


class TestEpsilonGreedy(unittest.TestCase):
    def test_greedy(self) -> None:
        q: QTable[str, str] = QTable()
        q.set("s", "b", 1.0)
        random.seed(1)
        self.assertTrue(all(epsilon_greedy(q, "s", ["a", "b", "c"], 0.0) == "b" for _ in range(100)))

    def test_explores(self) -> None:
        q: QTable[str, str] = QTable()
        q.set("s", "b", 1.0)
        random.seed(1)
        chosen = [epsilon_greedy(q, "s", ["a", "b", "c"], 0.3) for _ in range(3000)]
        self.assertAlmostEqual(chosen.count("a") / 3000, 0.1, delta=0.03)
        self.assertAlmostEqual(chosen.count("b") / 3000, 0.8, delta=0.03)


class TestQLearning(unittest.TestCase):
    def test_chain(self) -> None:
        random.seed(2)
        q = q_learning(Chain(3), 2000, alpha=0.5, gamma=1.0, epsilon=0.2)
        for s in range(3):
            self.assertAlmostEqual(q.get(s, "go"), 1.0, places=3)
            self.assertAlmostEqual(q.get(s, "stop"), 0.5, places=3)

    def test_gamble(self) -> None:
        random.seed(3)
        q = q_learning(Gamble(), 5000, alpha=0.02, gamma=0.9, epsilon=0.3)
        self.assertAlmostEqual(q.get("start", "safe"), 1.0, delta=0.01)
        self.assertAlmostEqual(q.get("start", "risky"), 1.0, delta=0.6)    # a noisy estimate
        self.assertAlmostEqual(q.get("start", "wait"), 0.9, delta=0.2)

    def test_table_and_history(self) -> None:
        random.seed(4)
        q: QTable[int, str] = QTable(initial=5.0)
        history: list[float] = []
        result = q_learning(Chain(3), 10, alpha=0.5, gamma=1.0, epsilon=0.1, q=q, history=history)
        self.assertIs(result, q)                       # learns in the table given
        self.assertEqual(len(history), 10)
        self.assertTrue(all(total in (0.5, 1.0) for total in history))
        self.assertGreater(q.get(0, "go"), 1.0)        # still optimistic after 10 episodes

    def test_max_steps(self) -> None:
        random.seed(5)
        env = CountingSteps(Gamble())
        q: QTable[str, str] = QTable()
        q.set("start", "wait", 10.0)        # so that the agent always waits: the episodes never end
        history: list[float] = []
        q_learning(env, 3, alpha=0.5, gamma=1.0, epsilon=0.0, q=q, history=history, max_steps=4)
        self.assertEqual(history, [0.0, 0.0, 0.0])
        self.assertEqual(env.steps, 12)

    def test_2048(self) -> None:
        random.seed(6)
        mdp = Game2048MDP(2, 2, 16, nasty_model(0.5), "backward")
        optimal, _ = value_iteration(mdp)
        q = q_learning(mdp, 20000, alpha=0.1, gamma=1.0, epsilon=0.1, q=QTable(initial=1.0))
        values, _ = evaluate_policy(mdp, learned_policy(mdp, q))
        self.assertGreater(mdp.start_value(values), mdp.start_value(optimal) - 0.05)


if __name__ == "__main__":
    unittest.main()
