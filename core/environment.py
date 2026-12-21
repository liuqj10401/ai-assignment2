"""What a reinforcement learning agent knows about its world: nothing but this interface.
It can start an episode, see the legal actions, and try an action to see what happens."""
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

S = TypeVar("S")   # the type of the states
A = TypeVar("A")   # the type of the actions


class Environment(ABC, Generic[S, A]):
    """An environment for reinforcement learning. Subclasses MUST implement the three methods."""

    @abstractmethod
    def reset(self) -> S:
        """Start a new episode, and return its first state."""

    @abstractmethod
    def actions(self, state: S) -> list[A]:
        """The actions the agent can take in state."""

    @abstractmethod
    def step(self, state: S, action: A) -> tuple[S, float, bool]:
        """Take action in state. Returns the next state, the reward received, and True if the
        episode is over. The result may be random: the same action can lead to different states."""
