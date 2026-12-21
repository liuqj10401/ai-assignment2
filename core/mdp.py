"""A Markov decision process: an environment whose model is known.

Planning (part C) uses the model: the states, and the possible outcomes of every action, with
their probabilities and rewards. A learning agent (part D) does not: as with any Environment,
it only uses reset, actions and step, and step only shows it one outcome at a time.
"""
import random
from abc import abstractmethod

from core.environment import A, Environment, S


class MDP(Environment[S, A]):
    """A Markov decision process. Subclasses MUST implement states, is_terminal and transitions,
    as well as reset and actions. step is written once, here: it draws one outcome of the model."""

    @abstractmethod
    def states(self) -> list[S]:
        """All the states, in a fixed order."""

    @abstractmethod
    def is_terminal(self, state: S) -> bool:
        """True if an episode ends in state: nothing happens after it."""

    @abstractmethod
    def transitions(self, state: S, action: A) -> list[tuple[float, S, float]]:
        """The model of action in state: its possible outcomes, as triples
        (probability, next state, reward). The probabilities add up to 1."""

    def step(self, state: S, action: A) -> tuple[S, float, bool]:
        """One outcome of action in state, drawn at random with the model's probabilities."""
        outcomes = self.transitions(state, action)
        _, next_state, reward = random.choices(outcomes, weights=[p for p, _, _ in outcomes])[0]
        return next_state, reward, self.is_terminal(next_state)
