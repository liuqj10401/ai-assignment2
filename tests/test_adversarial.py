"""Tests of part B: minimax, alpha-beta, ordering, and your evaluation function."""
import math
import random
import unittest

from algorithms.adversarial import alphabeta, alphabeta_decision, minimax, minimax_decision, ordered_children
from core.game import CountingGame
from problems.evaluation import empty_cells_evaluation, my_evaluation
from problems.game2048 import Adversarial2048, State, board, empty_board, place
from tests.helpers import LECTURE_TREE, Nim, TreeGame, random_tree, tree_evaluation


def no_evaluation(state: object) -> float:
    raise AssertionError("the evaluation should not be called here")


class TestMinimax(unittest.TestCase):
    def test_lecture_tree(self) -> None:
        game = TreeGame(LECTURE_TREE)
        self.assertEqual(minimax_decision(game, "", 2, no_evaluation), (3, 0))
        self.assertEqual(minimax(game, "1", 1, no_evaluation), 2)
        self.assertEqual(minimax_decision(game, "2", 1, no_evaluation), (2, 2))   # MIN to move

    def test_depth_limit(self) -> None:
        game = TreeGame(LECTURE_TREE)
        guess = {"0": 7.0, "1": 9.0, "2": 1.0}
        self.assertEqual(minimax_decision(game, "", 1, lambda s: guess[s]), (9.0, 1))
        self.assertEqual(minimax(game, "", 0, lambda s: 42.0), 42.0)
        self.assertEqual(minimax(game, "0.1", 0, no_evaluation), 12)   # terminal: its utility

    def test_ties_first_action(self) -> None:
        game = TreeGame([[1, 5], [1, 2], [0]])
        self.assertEqual(minimax_decision(game, "", 2, no_evaluation), (1, 0))

    def test_nim(self) -> None:
        game = Nim()
        for sticks in range(1, 10):
            value, action = minimax_decision(game, (sticks, True), 20, no_evaluation)
            self.assertEqual(value, -1 if sticks % 4 == 0 else 1, f"{sticks} sticks")
            if sticks % 4:
                self.assertEqual(action, sticks % 4, f"{sticks} sticks")

    def test_counts_every_node(self) -> None:
        game = CountingGame(TreeGame(LECTURE_TREE))
        minimax_decision(game, "", 2, no_evaluation)
        self.assertEqual(game.generated, 12)


class TestAlphaBeta(unittest.TestCase):
    def test_lecture_tree(self) -> None:
        game = CountingGame(TreeGame(LECTURE_TREE))
        self.assertEqual(alphabeta_decision(game, "", 2, no_evaluation), (3, 0))
        # as in the lecture, the second and third leaves of the second MIN node are pruned
        self.assertEqual(game.generated, 10)

    def test_prunes_on_equal_values(self) -> None:
        # as in the lecture, MAX prunes on a value >= beta, and MIN on a value <= alpha
        game = CountingGame(TreeGame([[[3, 1], [3, 5, 7]]]))
        self.assertEqual(alphabeta_decision(game, "", 3, no_evaluation), (3, 0))
        self.assertEqual(game.generated, 6)
        game = CountingGame(TreeGame([[3, 5], [3, 1, 0]]))
        self.assertEqual(alphabeta_decision(game, "", 2, no_evaluation), (3, 0))
        self.assertEqual(game.generated, 5)

    def test_counts_on_deeper_trees(self) -> None:
        # alpha-beta as specified (children generated one at a time, pruning as in the lecture,
        # ordering only where depth >= 2) generates exactly these numbers of states
        expected = {(7, 4): (62, 59), (7, 6): (184, 193), (8, 4): (46, 51), (8, 6): (234, 133),
                    (9, 4): (70, 51), (9, 6): (340, 172)}
        for (seed, depth), counts in expected.items():
            game = TreeGame(random_tree(random.Random(seed), 6, (2, 4)))
            guess = tree_evaluation(game)
            for ordered, count in zip((False, True), counts):
                counting = CountingGame(game)
                alphabeta_decision(counting, "", depth, guess.__getitem__, ordered=ordered)
                self.assertEqual(counting.generated, count, f"tree {seed}, depth {depth}, ordered={ordered}")

    def test_counts_on_2048(self) -> None:
        state = State(board("64 32 16 4 / 16 8 2 . / 8 2 . . / . . . 2"), True)
        for ordered, count in ((False, 484), (True, 473)):
            counting = CountingGame(Adversarial2048(2048))
            self.assertEqual(alphabeta_decision(counting, state, 4, empty_cells_evaluation, ordered=ordered), (0.375, "right"))
            self.assertEqual(counting.generated, count, f"ordered={ordered}")

    def test_window(self) -> None:
        game = TreeGame(LECTURE_TREE)
        self.assertEqual(alphabeta(game, "", 2, no_evaluation, -math.inf, math.inf), 3)
        self.assertLessEqual(alphabeta(game, "1", 1, no_evaluation, 3, math.inf), 3)   # fails low

    def test_nim(self) -> None:
        for sticks in range(1, 12):
            value, _ = alphabeta_decision(Nim(), (sticks, True), 20, no_evaluation)
            self.assertEqual(value, -1 if sticks % 4 == 0 else 1, f"{sticks} sticks")

    def test_same_as_minimax_on_random_trees(self) -> None:
        rng = random.Random(1)
        for i in range(200):
            tree = random_tree(rng, rng.randint(1, 5))
            if not isinstance(tree, list):
                continue
            game = TreeGame(tree)
            guess = tree_evaluation(game)
            for depth in (1, 2, 3, 5):
                counting_minimax, counting_alpha_beta = CountingGame(game), CountingGame(game)
                expected = minimax_decision(counting_minimax, "", depth, guess.__getitem__)
                self.assertEqual(alphabeta_decision(counting_alpha_beta, "", depth, guess.__getitem__), expected,
                                 f"tree {i}, depth {depth}")
                self.assertLessEqual(counting_alpha_beta.generated, counting_minimax.generated)
                value, action = alphabeta_decision(game, "", depth, guess.__getitem__, ordered=True)
                self.assertEqual(value, expected[0], f"tree {i}, depth {depth}, ordered")
                self.assertEqual(minimax(game, game.result("", action), depth - 1, guess.__getitem__), value,
                                 f"tree {i}, depth {depth}, ordered: the action does not achieve the value")

    def test_on_2048(self) -> None:
        game = Adversarial2048(target=64)
        b = board("8 2 . / 4 . . / 2 . 16")
        for state in (State(b, True), State(place(b, (1, 1, 2)), False)):
            for evaluate in (empty_cells_evaluation, my_evaluation):
                for depth in (1, 2, 3):
                    expected = minimax_decision(game, state, depth, evaluate)
                    self.assertEqual(alphabeta_decision(game, state, depth, evaluate), expected)
                    self.assertEqual(alphabeta_decision(game, state, depth, evaluate, ordered=True)[0], expected[0])


class TestOrdering(unittest.TestCase):
    def test_ordered_children(self) -> None:
        game = TreeGame(LECTURE_TREE)
        guess = {"0": 5.0, "1": 9.0, "2": 5.0, "0.0": 3.0, "0.1": 12.0, "0.2": 8.0}
        self.assertEqual(ordered_children(game, "", guess.__getitem__), [(1, "1"), (0, "0"), (2, "2")])
        # MIN to move: increasing; the leaves are worth their utility
        self.assertEqual(ordered_children(game, "0", no_evaluation), [(0, "0.0"), (2, "0.2"), (1, "0.1")])

    def test_good_ordering_prunes_more(self) -> None:
        game = TreeGame([[5, 6, 7], [1, 9, 9], [8, 9, 9]])   # the best action is the last one
        exact = {"0": 5.0, "1": 1.0, "2": 8.0}
        plain, ordered = CountingGame(game), CountingGame(game)
        self.assertEqual(alphabeta_decision(plain, "", 2, exact.__getitem__), (8, 2))
        self.assertEqual(alphabeta_decision(ordered, "", 2, exact.__getitem__, ordered=True), (8, 2))
        self.assertEqual(plain.generated, 10)
        self.assertEqual(ordered.generated, 8)


class TestEvaluation(unittest.TestCase):
    def test_given(self) -> None:
        self.assertEqual(empty_cells_evaluation(State(board("2 . / . 4"), True)), 0.5)

    def test_yours_in_range(self) -> None:
        rng = random.Random(2)
        for rows, cols in ((2, 2), (2, 3), (3, 3), (4, 4), (5, 5), (3, 5)):
            for _ in range(200):
                full = rng.random() < 0.3
                b = tuple(tuple(0 if not full and rng.random() < 0.4 else 2 ** rng.randint(1, 17) for _ in range(cols))
                          for _ in range(rows))
                if all(tile == 0 for row in b for tile in row):
                    continue
                for player_to_move in (True, False):
                    value = my_evaluation(State(b, player_to_move))
                    self.assertIsInstance(value, (int, float))
                    self.assertTrue(-1 < value < 1, f"{value} for {b}")
        self.assertTrue(-1 < my_evaluation(State(place(empty_board(4, 4), (0, 0, 2)), True)) < 1)


if __name__ == "__main__":
    unittest.main()
