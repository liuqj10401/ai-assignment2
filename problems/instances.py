"""Given: the instances of your team, generated from your team number.

Every team has its own positions to search, its own start boards to solve, and its own
computer to plan and learn against, so every team has its own results.
"""
from itertools import combinations

from problems.game2048 import Board, board, empty_board, place

# mid-game positions of 2048 on a 4x4 board, with the player to move
POSITIONS = [
    "128 2 . . / 64 . . . / 16 16 . . / 4 2 4 2",
    "16 4 2 . / 16 32 2 . / 128 4 . . / 128 2 2 .",
    "128 8 2 . / 8 . . . / 16 . 2 . / 32 . . .",
    "64 8 4 4 / 16 4 . . / 2 . . . / . 4 . .",
    "64 32 16 4 / 16 8 2 . / 8 2 . . / . . . 2",
    ". . . 2 / . 2 2 8 / . . . 8 / 4 8 32 128",
    "128 32 16 8 / 64 16 8 4 / 16 4 . . / 4 . . 2",
    "64 32 16 8 / 32 2 . . / 8 . . 2 / . . . .",
    "128 64 8 2 / . 2 2 4 / . . . 8 / . . 2 4",
    "4 . . . / 2 2 . . / 4 16 . . / 256 8 . 4",
    "4 . . . / 8 2 . . / 16 8 . 2 / 64 4 . .",
    "8 . 2 . / 16 2 . . / 64 16 4 . / 128 32 16 4",
    "4 16 64 128 / . 8 8 32 / 2 . 4 8 / . . 2 4",
    "4 8 16 64 / . . 8 32 / 2 . 2 8 / . . . .",
    ". . . 2 / 2 . . . / 16 4 . . / 128 16 4 .",
    "128 64 32 16 / 2 32 8 2 / 16 8 8 . / 2 4 . .",
    "64 4 . . / 128 8 . . / 64 . . . / 32 2 . 2",
    "8 2 2 . / 16 4 . . / 64 32 2 . / 128 64 8 4",
    "2 . . 2 / . 4 8 4 / . . 16 16 / 8 32 64 128",
    "64 32 16 . / 2 16 4 . / 8 2 . . / . . . 2",
    "64 16 8 4 / 32 8 4 2 / 16 4 . . / 8 . . 2",
    "2 8 16 256 / . . 4 16 / . 2 2 4 / . . . .",
    "64 8 2 2 / 16 2 . . / 4 . . 2 / . . . .",
    "256 4 4 4 / 16 32 . . / 8 2 . . / . . . .",
    "32 16 16 . / 16 2 . . / 8 2 . . / . . . 2",
    ". . . . / 2 . 4 4 / . 4 16 8 / 8 32 64 128",
    "4 2 . . / 8 4 2 . / 16 8 8 . / 64 32 16 8",
    "4 8 32 128 / 4 16 8 32 / . 8 . 2 / 2 . . .",
    "2 . 2 . / . 8 4 4 / 32 16 8 4 / 128 64 32 8",
    ". . . . / 4 8 . 2 / 64 16 . 2 / 128 32 32 16",
    "128 32 8 4 / 64 8 4 . / 16 4 2 . / 8 . 2 .",
    "128 64 8 . / 16 16 2 . / 2 2 . . / . . . .",
    "128 16 8 2 / 32 8 2 2 / 8 . . . / 4 . . .",
    "8 128 64 32 / 32 8 4 2 / 8 2 2 . / . . . .",
    "128 16 8 2 / . 16 4 2 / . . . 8 / . 2 . .",
    "64 32 16 8 / 32 16 8 2 / 16 4 . . / 4 . . 2",
    "64 32 8 4 / 32 16 2 4 / 16 8 . . / 8 4 2 .",
    "64 . . 2 / 16 . . . / 8 8 4 . / 4 4 2 2",
    "128 2 . . / 64 . . . / 32 4 4 . / 2 32 16 .",
    "64 32 16 8 / 32 16 4 2 / 16 4 . . / . . 2 .",
    "64 16 64 4 / 2 2 4 16 / . . 2 4 / 2 . . .",
    "16 64 8 . / 32 8 2 2 / 64 4 2 . / 128 . . .",
    ". . . 4 / 8 2 . . / 16 8 . 2 / 128 64 16 4",
    "128 32 8 . / 64 8 2 . / 16 4 . 2 / 8 2 . .",
    "64 32 8 4 / 8 8 2 . / . . . . / . . . 2",
    "64 8 4 2 / 16 4 4 . / . . . . / 2 . . .",
    ". . . . / 2 2 . . / 16 4 . 2 / 128 64 32 4",
    "64 16 4 4 / 32 4 . 2 / 8 . . . / 4 . . .",
]


def search_positions(team: int) -> list[Board]:
    """The four positions your team searches in part B."""
    return [board(POSITIONS[(4 * team + i) % len(POSITIONS)]) for i in range(4)]


def nastiness(team: int) -> float:
    """How nasty your team's computer is: the probability p of nasty_placements, between 0.25
    and 0.7."""
    return 0.25 + 0.05 * (team % 10)


def solve_start(team: int, rows: int, cols: int) -> Board:
    """The board your team solves in part C: two 2s, in cells that depend on your team."""
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    pairs = list(combinations(cells, 2))
    (r1, c1), (r2, c2) = pairs[(7 * team) % len(pairs)]
    return place(place(empty_board(rows, cols), (r1, c1, 2)), (r2, c2, 2))


def seed(team: int) -> int:
    """The seed of the random generators of your team's experiments."""
    return 1000 * team + 7
