"""Two-player, zero-sum games of perfect information, as in the lecture on adversarial search."""
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

S = TypeVar("S", bound=Hashable)   # the type of the states (hashable, so that they can be remembered)
A = TypeVar("A")                   # the type of the actions

Evaluation = Callable[[S], float]  # an estimate of the value of a state, for MAX


class Game(ABC, Generic[S, A]):
    """A deterministic game between two players, MAX and MIN, who take turns. The utility of a
    terminal state is what MAX gets; MIN gets its opposite (zero-sum), so MAX tries to maximize
    it and MIN to minimize it.

    Subclasses MUST implement the five abstract methods."""

    @abstractmethod
    def max_to_move(self, state: S) -> bool:
        """True if it is MAX's turn in state, False if it is MIN's (in a state that is not
        terminal)."""

    @abstractmethod
    def actions(self, state: S) -> list[A]:
        """The legal actions of the player to move, always in the same order."""

    @abstractmethod
    def result(self, state: S, action: A) -> S:
        """The state after the player to move takes action."""

    @abstractmethod
    def is_terminal(self, state: S) -> bool:
        """True if the game is over in state."""

    @abstractmethod
    def utility(self, state: S) -> float:
        """The value of a terminal state, for MAX."""


class CountingGame(Game[S, A]):
    """Wraps a game, and counts the states it generates (the calls to result). The experiments
    use it to compare the work done by the algorithms."""

    def __init__(self, game: Game[S, A]) -> None:
        self.game = game
        self.generated = 0

    def max_to_move(self, state: S) -> bool:
        return self.game.max_to_move(state)

    def actions(self, state: S) -> list[A]:
        return self.game.actions(state)

    def result(self, state: S, action: A) -> S:
        self.generated += 1
        return self.game.result(state, action)

    def is_terminal(self, state: S) -> bool:
        return self.game.is_terminal(state)

    def utility(self, state: S) -> float:
        return self.game.utility(state)
