"""Planning (part C): computing exact values, when everything is known.

- solve computes the exact minimax value of a game, as a recursive search to the end of the
  game. The same state is reached along many paths; a table remembers the value of every state
  already solved, so that each is solved only once (memoization).
- For an MDP, value iteration computes the optimal values V*, and policy evaluation the values
  of a given policy, by dynamic programming with the Bellman equations of the lecture:

    Q(s, a) = sum over the outcomes (p, s', r) of a in s of  p * (r + gamma * V(s'))
    V*(s)   = max over the actions a of Q*(s, a)     and V(s) = 0 if s is terminal

  Both work IN PLACE: they keep a single table of values, and each update uses the values in
  the table at that moment, including those already updated in the same sweep. (Unlike the lab,
  where each sweep computed a new table from the previous one.) Updating in place also
  converges, and the order of the states can make it much faster: see the experiments.
"""
from core.game import A, Game, S
from core.mdp import MDP


def solve(game: Game[S, A], state: S, table: dict[S, float]) -> float:
    """The exact minimax value of state: the utility the players get if both play perfectly to
    the end of the game (no depth limit, no evaluation). The game must be finite.

    table holds the values of the states already solved: if state is in it, return its value;
    otherwise compute it (recursively, as minimax) and store it in the table before returning
    it."""
    # TODO: minimax with memoization.
    raise NotImplementedError("solve")   # remove this line when you are done


def q_value(mdp: MDP[S, A], values: dict[S, float], state: S, action: A, gamma: float) -> float:
    """Q(state, action) according to values: the sum, over the outcomes (p, s', r) of action in
    state, of p * (r + gamma * V(s')), where V(s') is values[s'], or 0 if s' is terminal."""
    # TODO: one loop, or one sum.
    raise NotImplementedError("q_value")   # remove this line when you are done


def value_iteration(mdp: MDP[S, A], gamma: float = 1.0, tolerance: float = 1e-9,
                    max_sweeps: int = 100_000) -> tuple[dict[S, float], int]:
    """V*, by value iteration in place. Start with V(s) = 0 for every state. In each sweep, go
    through the states in the order of mdp.states(), and set the value of every state that is
    not terminal to the largest q_value of its actions (terminal states stay at 0). Stop after
    a sweep in which no value changed by more than tolerance, or after max_sweeps sweeps.
    Returns the values and the number of sweeps made."""
    # TODO: a single table of values, updated in place.
    raise NotImplementedError("value_iteration")   # remove this line when you are done


def greedy_policy(mdp: MDP[S, A], values: dict[S, float], gamma: float = 1.0) -> dict[S, A]:
    """The policy that is greedy with respect to values: for every state that is not terminal,
    the action with the largest q_value (if several, the first in the order of mdp.actions)."""
    # TODO: max with a key.
    raise NotImplementedError("greedy_policy")   # remove this line when you are done


def evaluate_policy(mdp: MDP[S, A], policy: dict[S, A], gamma: float = 1.0, tolerance: float = 1e-9,
                    max_sweeps: int = 100_000) -> tuple[dict[S, float], int]:
    """The values of policy (which gives an action for every state that is not terminal): for
    every state, the expected total reward from it when following the policy. By iterative policy
    evaluation, in place: like value_iteration, but each state takes the q_value of the action
    of the policy instead of the largest one. Returns the values and the number of sweeps."""
    # TODO: like value_iteration.
    raise NotImplementedError("evaluate_policy")   # remove this line when you are done
