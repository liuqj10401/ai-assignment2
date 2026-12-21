"""Given: players and computers for adversarial 2048, and a function to play a game.

A player chooses a move on a board; a computer chooses where to place the new tile. Some
computers are random, with a known probability for each placement (their model): planning and
learning (parts C and D) play against them.
"""
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

from algorithms.adversarial import alphabeta_decision
from core.game import Evaluation
from problems.game2048 import (Adversarial2048, Board, Placement, State, empty_board, empty_cells, max_tile,
                               place, player_moves, show, slide)

Player = Callable[[Board], str]                                   # chooses a move
Computer = Callable[[Board], Placement]                           # chooses a placement
ComputerModel = Callable[[Board], list[tuple[float, Placement]]]  # the probability of each placement
Search = Callable[..., tuple[float, object]]                      # minimax_decision or alphabeta_decision


# ------------------------------------------------------------------ random computers

def random_placements(b: Board) -> list[tuple[float, Placement]]:
    """The computer of the original game: it places a 2 (probability 0.9) or a 4 (probability
    0.1) in an empty cell chosen uniformly at random. Each placement with its probability."""
    cells = empty_cells(b)
    return [(share / len(cells), (r, c, tile)) for r, c in cells for tile, share in ((2, 0.9), (4, 0.1))]


def nasty_placements(b: Board, p: float) -> list[tuple[float, Placement]]:
    """A computer that is nasty with probability p: then it chooses the placement that leaves the
    player the fewest legal moves (if several do, one of them uniformly at random). Otherwise, it
    places a tile like the computer of the original game. Each placement with its probability."""
    probability: dict[Placement, float] = {}
    for share, placement in random_placements(b):
        probability[placement] = (1 - p) * share
    if p > 0:
        options = [(len(player_moves(place(b, pl))), pl) for _, pl in random_placements(b)]
        fewest = min(n for n, _ in options)
        nastiest = [pl for n, pl in options if n == fewest]
        for pl in nastiest:
            probability[pl] += p / len(nastiest)
    return [(prob, pl) for pl, prob in probability.items() if prob > 0]


def nasty_model(p: float) -> ComputerModel:
    """The model of the computer that is nasty with probability p."""
    return lambda b: nasty_placements(b, p)


def computer_from_model(model: ComputerModel, rng: random.Random) -> Computer:
    """A computer that draws its placements at random, with the probabilities of model."""
    def choose(b: Board) -> Placement:
        outcomes = model(b)
        return rng.choices([pl for _, pl in outcomes], weights=[prob for prob, _ in outcomes])[0]
    return choose


def random_computer(rng: random.Random) -> Computer:
    return computer_from_model(random_placements, rng)


def nasty_computer(p: float, rng: random.Random) -> Computer:
    return computer_from_model(nasty_model(p), rng)


# ------------------------------------------------------------------ start boards

def start_distribution(rows: int, cols: int) -> list[tuple[float, Board]]:
    """The boards a game starts with, as in the original game: two tiles placed at random like
    the computer of the original game. Each board with its probability."""
    probability: dict[Board, float] = {}
    for p1, first in random_placements(empty_board(rows, cols)):
        b = place(empty_board(rows, cols), first)
        for p2, second in random_placements(b):
            start = place(b, second)
            probability[start] = probability.get(start, 0.0) + p1 * p2
    return [(p, b) for b, p in probability.items()]


def random_start(rows: int, cols: int, rng: random.Random) -> Board:
    starts = start_distribution(rows, cols)
    return rng.choices([b for _, b in starts], weights=[p for p, _ in starts])[0]


# ------------------------------------------------------------------ players and computers that search

def search_player(game: Adversarial2048, depth: int, evaluate: Evaluation[State],
                  search: Search = alphabeta_decision) -> Player:
    """A player that chooses its moves by searching depth moves ahead (by default with
    alpha-beta), with the given evaluation."""
    def choose(b: Board) -> str:
        _, move = search(game, State(b, True), depth, evaluate)
        assert isinstance(move, str)
        return move
    return choose


def search_computer(game: Adversarial2048, depth: int, evaluate: Evaluation[State],
                    search: Search = alphabeta_decision) -> Computer:
    """A computer that chooses its placements by searching depth moves ahead: it plays MIN, so
    it chooses the placement that is worst for the player according to the search."""
    def choose(b: Board) -> Placement:
        _, placement = search(game, State(b, False), depth, evaluate)
        assert isinstance(placement, tuple)
        return placement
    return choose


def random_player(rng: random.Random) -> Player:
    return lambda b: rng.choice(player_moves(b))


# ------------------------------------------------------------------ playing a game

@dataclass
class Record:
    """How a game went: the largest tile made, the score (the sum of the merges), the number of
    moves of the player, and whether it won (made a tile of the target value)."""
    largest: int
    score: int
    moves: int
    won: bool


def play(player: Player, computer: Computer, start: Board, target: int, max_moves: Optional[int] = None,
         watch: Optional[Callable[[str], None]] = None) -> Record:
    """Play a game from start, the player first, until the player makes a tile of the target
    value or cannot move (or after max_moves moves of the player). watch, if given, receives a
    description of every move."""
    b, score, moves = start, 0, 0
    while max_tile(b) < target and player_moves(b) and (max_moves is None or moves < max_moves):
        move = player(b)
        assert move in player_moves(b), f"illegal move {move!r}"
        b, points = slide(b, move)
        score, moves = score + points, moves + 1
        if watch:
            watch(f"move {moves}: {move}, score {score}\n{show(b)}")
        if max_tile(b) >= target:
            break
        r, c, tile = computer(b)
        b = place(b, (r, c, tile))
        if watch:
            watch(f"the computer places a {tile} in row {r}, column {c}\n{show(b)}")
    return Record(max_tile(b), score, moves, max_tile(b) >= target)
