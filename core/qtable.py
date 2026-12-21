"""The table of Q-values, for Q-learning (part D)."""
import random
from typing import Generic

from core.environment import A, S


class QTable(Generic[S, A]):
    """The table of Q-values Q(s, a). A value never set is `initial` (0 by default)."""

    def __init__(self, initial: float = 0.0) -> None:
        self.values: dict[tuple[S, A], float] = {}
        self.initial = initial

    def get(self, state: S, action: A) -> float:
        return self.values.get((state, action), self.initial)

    def set(self, state: S, action: A, value: float) -> None:
        self.values[(state, action)] = value

    def best_value(self, state: S, actions: list[A]) -> float:
        """max over the actions of Q(state, a): the value of state if we act greedily."""
        return max(self.get(state, a) for a in actions)

    def best_action(self, state: S, actions: list[A]) -> A:
        """An action with the highest Q-value (ties broken at random): the greedy action."""
        best = self.best_value(state, actions)
        return random.choice([a for a in actions if self.get(state, a) == best])

    def states(self) -> list[S]:
        """The states with at least one Q-value set: the states learning has visited."""
        return list(dict.fromkeys(s for s, _ in self.values))
