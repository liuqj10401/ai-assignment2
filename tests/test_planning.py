"""Tests of part C: solving games, value iteration and policy evaluation."""
import unittest

from algorithms.planning import evaluate_policy, greedy_policy, q_value, solve, value_iteration
from problems.agents import nasty_model
from problems.game2048 import Adversarial2048, State, board
from problems.mdp2048 import Game2048MDP
from tests.helpers import LECTURE_TREE, Chain, Gamble, LimitedGame, Nim, TreeGame


class TestSolve(unittest.TestCase):
    def test_lecture_tree(self) -> None:
        table: dict[str, float] = {}
        self.assertEqual(solve(TreeGame(LECTURE_TREE), "", table), 3)
        self.assertEqual(table[""], 3)
        self.assertEqual(table["1"], 2)
        self.assertEqual(table["2.0"], 14)
        self.assertEqual(len(table), 13)   # every state of the tree

    def test_nim(self) -> None:
        table: dict[tuple[int, bool], float] = {}
        game = LimitedGame(Nim(), 1000)
        for sticks in range(1, 40):
            self.assertEqual(solve(game, (sticks, True), table), -1 if sticks % 4 == 0 else 1)
            self.assertEqual(solve(game, (sticks, False), table), 1 if sticks % 4 == 0 else -1)

    def test_memoization(self) -> None:
        game = LimitedGame(Nim(), 1000)
        table: dict[tuple[int, bool], float] = {}
        solve(game, (30, True), table)
        self.assertLessEqual(game.generated, 3 * 61)   # each state's children are generated once
        game.generated = 0
        self.assertEqual(solve(game, (30, True), table), 1)
        self.assertEqual(game.generated, 0)            # already in the table
        table[(30, True)] = 0.5
        self.assertEqual(solve(game, (30, True), table), 0.5)   # the table is trusted

    def test_2048(self) -> None:
        start = State(board("2 . / 2 ."), True)
        self.assertEqual(solve(LimitedGame(Adversarial2048(target=8), 10_000), start, {}), 1)
        self.assertEqual(solve(LimitedGame(Adversarial2048(target=16), 10_000), start, {}), -1)


class TestValueIteration(unittest.TestCase):
    def test_q_value(self) -> None:
        mdp = Gamble()
        values = {"start": 2.0, "end": 100.0}   # a terminal state counts as 0
        self.assertEqual(q_value(mdp, values, "start", "risky", 0.9), 1.0)
        self.assertAlmostEqual(q_value(mdp, values, "start", "wait", 0.9), 1.8)

    def test_gamble(self) -> None:
        values, sweeps = value_iteration(Gamble(), gamma=0.9)
        self.assertAlmostEqual(values["start"], 1.0)
        self.assertEqual(values["end"], 0)
        self.assertEqual(sweeps, 2)

    def test_in_place(self) -> None:
        # in place, the order of the states matters: backward, one sweep is enough (and one more
        # to see that nothing changes); forward, each sweep moves the value back by one state
        for n in (1, 3, 10):
            values, sweeps = value_iteration(Chain(n, "backward"))
            self.assertEqual(sweeps, 2, f"n = {n}, backward")
            self.assertEqual(values, {s: 1.0 if s < n else 0.0 for s in range(n + 1)})
            values, sweeps = value_iteration(Chain(n, "forward"))
            self.assertEqual(sweeps, n + 1, f"n = {n}, forward")
            self.assertEqual(values, {s: 1.0 if s < n else 0.0 for s in range(n + 1)})

    def test_discount(self) -> None:
        values, _ = value_iteration(Chain(5, "backward"), gamma=0.5)
        self.assertAlmostEqual(values[4], 1.0)
        self.assertAlmostEqual(values[3], 0.5)
        self.assertAlmostEqual(values[2], 0.5)   # stopping is better from here on
        self.assertAlmostEqual(values[0], 0.5)

    def test_max_sweeps(self) -> None:
        _, sweeps = value_iteration(Chain(10, "forward"), max_sweeps=3)
        self.assertEqual(sweeps, 3)

    def test_2048(self) -> None:
        mdp = Game2048MDP(2, 2, 16, nasty_model(0.5), "backward")
        values, sweeps = value_iteration(mdp)
        self.assertAlmostEqual(mdp.start_value(values), 0.814756, places=6)
        self.assertEqual(sweeps, 2)


class TestPolicies(unittest.TestCase):
    def test_greedy(self) -> None:
        mdp = Gamble()
        values, _ = value_iteration(mdp, gamma=0.9)
        self.assertEqual(greedy_policy(mdp, values, gamma=0.9), {"start": "safe"})   # tie: the first
        self.assertEqual(greedy_policy(mdp, {"start": 2.0, "end": 0.0}, gamma=0.9), {"start": "wait"})
        chain = Chain(3)
        self.assertEqual(greedy_policy(chain, {0: 0.0, 1: 0.0, 2: 1.0, 3: 0.0}), {0: "stop", 1: "go", 2: "go"})

    def test_evaluate(self) -> None:
        chain = Chain(4, "backward")
        values, sweeps = evaluate_policy(chain, {0: "go", 1: "go", 2: "stop", 3: "go"})
        self.assertEqual(values, {0: 0.5, 1: 0.5, 2: 0.5, 3: 1.0, 4: 0.0})
        self.assertEqual(sweeps, 2)
        values, sweeps = evaluate_policy(Chain(4, "forward"), {0: "go", 1: "go", 2: "go", 3: "go"})
        self.assertEqual(values[0], 1.0)
        self.assertEqual(sweeps, 5)
        gamble_values, _ = evaluate_policy(Gamble(), {"start": "risky"}, gamma=0.9)
        self.assertAlmostEqual(gamble_values["start"], 1.0)

    def test_2048(self) -> None:
        mdp = Game2048MDP(2, 2, 16, nasty_model(0.5), "backward")
        values, _ = value_iteration(mdp)
        policy = greedy_policy(mdp, values)
        policy_values, _ = evaluate_policy(mdp, policy)
        self.assertAlmostEqual(mdp.start_value(policy_values), mdp.start_value(values))
        always_up = {s: mdp.actions(s)[0] for s in mdp.states() if not mdp.is_terminal(s)}
        up_values, _ = evaluate_policy(mdp, always_up)
        self.assertLess(mdp.start_value(up_values), mdp.start_value(values))


if __name__ == "__main__":
    unittest.main()
