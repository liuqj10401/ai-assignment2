"""Evaluation functions for adversarial 2048: estimates of how good a state is for the player,
used where the search stops before the end of the game (part B).

The utility of a terminal state is 1 (the player won) or -1 (it lost). An evaluation must be
strictly between -1 and 1, so that the search always prefers a real win to any estimate, and any
estimate to a real loss.
"""
import math

from problems.game2048 import State, empty_cells


def empty_cells_evaluation(state: State) -> float:
    """Given: the fraction of the cells that are empty. More room means more freedom to move,
    and fewer ways to lose. Always in [0, 1)."""
    b = state.board
    return len(empty_cells(b)) / (len(b) * len(b[0]))


def my_evaluation(state: State) -> float:
    """Your evaluation function: an estimate of how good state is for the player, strictly
    between -1 and 1. Use what you know about the game (experienced 2048 players keep their
    largest tile in a corner and their rows and columns ordered, for example), and make it fast:
    the search calls it at every leaf."""
    # TODO: design it, write it, and explain it in the report. It must work for
    #       boards of any size, and its value must stay strictly between -1 and 1. math.tanh(x)
    #       is strictly between -1 and 1, but rounds to exactly 1.0 (or -1.0) when x is larger
    #       than about 19 (or smaller than -19): scale x first.
    b = state.board
    rows, cols = len(b), len(b[0])

    empty = len(empty_cells(b)) / (rows * cols)

    weighted = sum(b[r][c] * (0.5 ** (r * cols + c)) for r in range(rows) for c in range(cols))
    total = sum(b[r][c] for r in range(rows) for c in range(cols))
    corner = weighted / total if total else 0.0

    ordered = 0
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols and b[r][c] >= b[r][c + 1]:
                ordered += 1
            if r + 1 < rows and b[r][c] >= b[r + 1][c]:
                ordered += 1

    pairs = rows * (cols - 1) + (rows - 1) * cols
    mono = ordered / pairs if pairs else 0.0

    score = 1.5 * empty + 2.0 * corner + 0.5 * mono - 2.0
    return math.tanh(score)
