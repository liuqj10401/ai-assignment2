"""Small games and MDPs with known answers, used by the tests."""
import random
from typing import Union

from core.game import A, CountingGame, Game, S
from core.mdp import MDP

Tree = Union[float, list["Tree"]]   # a leaf (its utility), or the list of the children


class TreeGame(Game[str, int]):
    """A game given by its tree, as in the lecture: the players alternate, MAX first, and the
    leaves are the terminal states. The states are paths in the tree, as strings: "" is the
    root, "1" its second child, "1.0" the first child of that one... The actions are the
    indices of the children."""

    def __init__(self, tree: Tree) -> None:
        self.tree = tree

    def node(self, state: str) -> Tree:
        node = self.tree
        for i in (int(k) for k in state.split(".") if k):
            assert isinstance(node, list)
            node = node[i]
        return node

    def max_to_move(self, state: str) -> bool:
        return (state.count(".") + (1 if state else 0)) % 2 == 0   # an even depth

    def actions(self, state: str) -> list[int]:
        node = self.node(state)
        return list(range(len(node))) if isinstance(node, list) else []

    def result(self, state: str, action: int) -> str:
        return f"{state}.{action}" if state else str(action)

    def is_terminal(self, state: str) -> bool:
        return not isinstance(self.node(state), list)

    def utility(self, state: str) -> float:
        node = self.node(state)
        assert not isinstance(node, list)
        return node


class LimitedGame(CountingGame[S, A]):
    """Counts the states generated, and fails the test if there are more than limit (instead of
    running for hours)."""

    def __init__(self, game: Game[S, A], limit: int) -> None:
        super().__init__(game)
        self.limit = limit

    def result(self, state: S, action: A) -> S:
        if self.generated >= self.limit:
            raise AssertionError(f"more than {self.limit:,} states generated: too many")
        return super().result(state, action)


# the game of the lecture (and of the textbook): its value is 3, with the first action
LECTURE_TREE: Tree = [[3, 12, 8], [2, 4, 6], [14, 5, 2]]


def random_tree(rng: random.Random, depth: int, branching: tuple[int, int] = (1, 4)) -> Tree:
    """A random tree of the given depth, with integer leaves (many ties)."""
    if depth == 0:
        return float(rng.randint(-5, 5))
    return [random_tree(rng, depth - 1, branching) for _ in range(rng.randint(*branching))]


def tree_evaluation(game: TreeGame) -> "dict[str, float]":
    """An evaluation of every state of a tree game: the average of the leaves below it (a
    reasonable estimate, that is never exact for a node with different leaves)."""
    values: dict[str, float] = {}

    def visit(state: str) -> list[float]:
        node = game.node(state)
        leaves = [float(node)] if not isinstance(node, list) else \
            [leaf for a in game.actions(state) for leaf in visit(game.result(state, a))]
        values[state] = sum(leaves) / len(leaves)
        return leaves

    visit("")
    return values


class Nim(Game[tuple[int, bool], int]):
    """A pile of sticks; each player in turn takes 1, 2 or 3 sticks, and the player who takes the
    last stick wins. A state is (sticks left, MAX to move). The player to move loses (with
    perfect play) exactly when the number of sticks is a multiple of 4."""

    def max_to_move(self, state: tuple[int, bool]) -> bool:
        return state[1]

    def actions(self, state: tuple[int, bool]) -> list[int]:
        return [k for k in (1, 2, 3) if k <= state[0]]

    def result(self, state: tuple[int, bool], action: int) -> tuple[int, bool]:
        return state[0] - action, not state[1]

    def is_terminal(self, state: tuple[int, bool]) -> bool:
        return state[0] == 0

    def utility(self, state: tuple[int, bool]) -> float:
        return -1.0 if state[1] else 1.0    # the player to move has no stick to take: it lost


class Chain(MDP[int, str]):
    """States 0, 1, ..., n; n is terminal. In every other state, "go" moves to the next state
    (reward 0, or 1 when it reaches n), and "stop" ends the episode (in n, reward 0.5). With
    gamma = 1, V*(s) = 1 for every s < n: always go. order: "forward" lists the states 0, 1, ...,
    n, "backward" lists them n, ..., 1, 0."""

    def __init__(self, n: int, order: str = "forward") -> None:
        self.n, self.order = n, order

    def states(self) -> list[int]:
        forward = list(range(self.n + 1))
        return forward if self.order == "forward" else forward[::-1]

    def is_terminal(self, state: int) -> bool:
        return state == self.n

    def actions(self, state: int) -> list[str]:
        return ["go", "stop"]

    def transitions(self, state: int, action: str) -> list[tuple[float, int, float]]:
        if action == "stop":
            return [(1.0, self.n, 0.5)]
        return [(1.0, state + 1, 1.0 if state + 1 == self.n else 0.0)]

    def reset(self) -> int:
        return 0


class Gamble(MDP[str, str]):
    """One decision: "safe" wins 1 with probability 1; "risky" wins 3 with probability 0.5, and
    loses 1 with probability 0.5; "wait" stays (reward 0, and the decision is made again).
    With gamma = 0.9: Q*(start, safe) = 1, Q*(start, risky) = 1, Q*(start, wait) = 0.9."""

    def states(self) -> list[str]:
        return ["start", "end"]

    def is_terminal(self, state: str) -> bool:
        return state == "end"

    def actions(self, state: str) -> list[str]:
        return ["wait", "safe", "risky"]

    def transitions(self, state: str, action: str) -> list[tuple[float, str, float]]:
        if action == "safe":
            return [(1.0, "end", 1.0)]
        if action == "risky":
            return [(0.5, "end", 3.0), (0.5, "end", -1.0)]
        return [(1.0, "start", 0.0)]

    def reset(self) -> str:
        return "start"
