"""Given: 2048 against a known random computer, as a Markov decision process (parts C and D).

When the computer places its tiles at random, with known probabilities (its model), the player
is no longer facing an opponent but an uncertain environment: an MDP. The player is the agent,
and the computer is part of the environment.

- The states are the boards on which the player is to move.
- The actions are the player's legal moves.
- After a move, the computer places a tile according to its model: the possible next boards
  are the outcomes of the move, with their probabilities.
- The reward is 1 for the move that makes a tile of the target value: the episode ends, and the
  player has won. Every other move earns 0. The episode also ends when the player cannot move:
  it has lost.

With gamma = 1, the value of a state is therefore the probability that the player wins from it.
"""
import random
from collections import deque

from core.mdp import MDP
from problems.agents import ComputerModel, start_distribution
from problems.game2048 import Board, max_tile, place, player_moves, slide

ORDERS = ("forward", "backward")


class Game2048MDP(MDP[Board, str]):
    """2048 on a board of the given size, until a tile of the target value, against a random
    computer with the given model (for example nasty_model(0.4)). The game starts as in the
    original game (see start_distribution).

    The whole model is built when the MDP is created, by exploring all the boards that can be
    reached from the start boards. states() lists them in one of two orders:
    - "forward": in the order the exploration found them (breadth-first, from the start);
    - "backward": by decreasing sum of the tiles. Every move of the computer adds a 2 or a 4
      to the board, so the outcomes of a move always come before the board it is made on."""

    def __init__(self, rows: int, cols: int, target: int, computer: ComputerModel,
                 order: str = "forward") -> None:
        self.rows, self.cols, self.target = rows, cols, target
        self.start = start_distribution(rows, cols)
        self.model: dict[Board, dict[str, list[tuple[float, Board, float]]]] = {}
        found: list[Board] = []
        queue = deque(b for _, b in self.start)
        seen = set(queue)
        while queue:
            b = queue.popleft()
            found.append(b)
            self.model[b] = {}
            if max_tile(b) >= target:
                continue
            for move in player_moves(b):
                after, _ = slide(b, move)
                if max_tile(after) >= target:
                    outcomes = [(1.0, after, 1.0)]
                else:
                    outcomes = [(p, place(after, placement), 0.0) for p, placement in computer(after)]
                self.model[b][move] = outcomes
                for _, next_board, _ in outcomes:
                    if next_board not in seen:
                        seen.add(next_board)
                        queue.append(next_board)
        self.found = found
        self.order: list[Board] = []
        self.set_order(order)

    def set_order(self, order: str) -> None:
        """Change the order of states() (the model stays the same)."""
        assert order in ORDERS, f"order must be one of {ORDERS}"
        if order == "forward":
            self.order = list(self.found)
        else:   # sorted is stable: boards with the same sum keep the forward order
            self.order = sorted(self.found, key=lambda b: -sum(map(sum, b)))

    def states(self) -> list[Board]:
        return self.order

    def is_terminal(self, state: Board) -> bool:
        return not self.model[state]

    def actions(self, state: Board) -> list[str]:
        return list(self.model[state])

    def transitions(self, state: Board, action: str) -> list[tuple[float, Board, float]]:
        return self.model[state][action]

    def reset(self) -> Board:
        return random.choices([b for _, b in self.start], weights=[p for p, _ in self.start])[0]

    def start_value(self, values: dict[Board, float]) -> float:
        """The expected value of a new game, given the values of the states: with gamma = 1 and
        the optimal values, the probability that the player wins."""
        return sum(p * values[b] for p, b in self.start)
