"""Tests of part A: the rules of adversarial 2048."""
import unittest

from problems.game2048 import (DIRECTIONS, Adversarial2048, State, board, computer_moves, empty_cells, player_moves,
                               slide, slide_row)


class TestSlideRow(unittest.TestCase):
    def test_examples(self) -> None:
        self.assertEqual(slide_row((2, 0, 2, 4)), ((4, 4, 0, 0), 4))
        self.assertEqual(slide_row((2, 2, 2, 2)), ((4, 4, 0, 0), 8))
        self.assertEqual(slide_row((4, 4, 8, 0)), ((8, 8, 0, 0), 8))

    def test_nothing_to_merge(self) -> None:
        self.assertEqual(slide_row((0, 0, 0, 0)), ((0, 0, 0, 0), 0))
        self.assertEqual(slide_row((2, 4, 8, 16)), ((2, 4, 8, 16), 0))
        self.assertEqual(slide_row((0, 0, 0, 2)), ((2, 0, 0, 0), 0))
        self.assertEqual(slide_row((2, 0, 4, 0)), ((2, 4, 0, 0), 0))

    def test_merges(self) -> None:
        self.assertEqual(slide_row((8, 0, 0, 8)), ((16, 0, 0, 0), 16))
        self.assertEqual(slide_row((2, 2, 4, 4)), ((4, 8, 0, 0), 12))
        self.assertEqual(slide_row((2, 2, 2, 0)), ((4, 2, 0, 0), 4))     # the first two merge
        self.assertEqual(slide_row((4, 2, 2, 0)), ((4, 4, 0, 0), 4))     # no merge with the new 4

    def test_other_lengths(self) -> None:
        self.assertEqual(slide_row((2, 2)), ((4, 0), 4))
        self.assertEqual(slide_row((0, 2, 2)), ((4, 0, 0), 4))
        self.assertEqual(slide_row((2, 2, 0, 2, 2)), ((4, 4, 0, 0, 0), 8))
        self.assertEqual(slide_row((2,)), ((2,), 0))


class TestSlide(unittest.TestCase):
    B = board("2 . 2 4 / 2 2 . . / . . . . / 4 . . 4")

    def test_left_and_right(self) -> None:
        self.assertEqual(slide(self.B, "left"), (board("4 4 . . / 4 . . . / . . . . / 8 . . ."), 16))
        self.assertEqual(slide(self.B, "right"), (board(". . 4 4 / . . . 4 / . . . . / . . . 8"), 16))

    def test_up_and_down(self) -> None:
        self.assertEqual(slide(self.B, "up"), (board("4 2 2 8 / 4 . . . / . . . . / . . . ."), 12))
        self.assertEqual(slide(self.B, "down"), (board(". . . . / . . . . / 4 . . . / 4 2 2 8"), 12))

    def test_rectangular_boards(self) -> None:
        b = board("2 2 . / 2 . 4")
        self.assertEqual(slide(b, "left"), (board("4 . . / 2 4 ."), 4))
        self.assertEqual(slide(b, "right"), (board(". . 4 / . 2 4"), 4))
        self.assertEqual(slide(b, "up"), (board("4 2 4 / . . ."), 4))
        self.assertEqual(slide(b, "down"), (board(". . . / 4 2 4"), 4))
        tall = board("2 / 2 / 4")
        self.assertEqual(slide(tall, "up"), (board("4 / 4 / ."), 4))
        self.assertEqual(slide(tall, "down"), (board(". / 4 / 4"), 4))
        self.assertEqual(slide(tall, "left"), (tall, 0))

    def test_returns_tuples(self) -> None:
        new, _ = slide(self.B, "up")
        self.assertIsInstance(new, tuple)
        self.assertTrue(all(isinstance(row, tuple) for row in new))
        hash(new)   # boards must be hashable


class TestMoves(unittest.TestCase):
    def test_player_moves(self) -> None:
        self.assertEqual(player_moves(board("2 . / . .")), ["down", "right"])
        self.assertEqual(player_moves(board("2 4 / 4 2")), [])
        self.assertEqual(player_moves(board("2 2 / 4 8")), ["left", "right"])
        self.assertEqual(player_moves(board("2 4 / 2 8")), ["up", "down"])
        self.assertEqual(player_moves(board(". 2 / 4 8")), ["up", "left"])
        self.assertEqual(sorted(player_moves(board(". 2 . / . . 4"))), sorted(DIRECTIONS))

    def test_computer_moves(self) -> None:
        self.assertEqual(computer_moves(board("2 . / 4 .")), [(0, 1, 2), (0, 1, 4), (1, 1, 2), (1, 1, 4)])
        self.assertEqual(computer_moves(board("2 4 / 4 2")), [])
        b = board(". . . / 2 . 8")
        self.assertEqual(len(computer_moves(b)), 2 * len(empty_cells(b)))


class TestGame(unittest.TestCase):
    game = Adversarial2048(target=16)

    def test_max_to_move(self) -> None:
        self.assertTrue(self.game.max_to_move(State(board("2 . / . 2"), True)))
        self.assertFalse(self.game.max_to_move(State(board("2 . / . 2"), False)))

    def test_actions(self) -> None:
        b = board("2 . / . 4")
        self.assertEqual(self.game.actions(State(b, True)), player_moves(b))
        self.assertEqual(self.game.actions(State(b, False)), computer_moves(b))

    def test_result(self) -> None:
        b = board("2 . / 2 4")
        self.assertEqual(self.game.result(State(b, True), "up"), State(board("4 4 / . ."), False))
        self.assertEqual(self.game.result(State(b, False), (0, 1, 4)), State(board("2 4 / 2 4"), True))

    def test_terminal_and_utility(self) -> None:
        won = State(board("16 . / 2 ."), False)
        self.assertTrue(self.game.is_terminal(won))
        self.assertEqual(self.game.utility(won), 1)
        lost = State(board("2 4 / 4 2"), True)
        self.assertTrue(self.game.is_terminal(lost))
        self.assertEqual(self.game.utility(lost), -1)
        self.assertFalse(self.game.is_terminal(State(board("2 4 / 4 ."), False)))
        self.assertFalse(self.game.is_terminal(State(board("8 8 / 4 2"), True)))
        self.assertFalse(self.game.is_terminal(State(board("8 . / . ."), True)))

    def test_target(self) -> None:
        self.assertTrue(Adversarial2048(target=8).is_terminal(State(board("8 . / . ."), True)))
        self.assertFalse(Adversarial2048(target=2048).is_terminal(State(board("1024 . / . ."), True)))


if __name__ == "__main__":
    unittest.main()
