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

# solve assumes an adversary who tries to prevent the player from winning.
# The other four functions use a computer with known tile placement probabilities.
# On the computer's turn, solve takes the minimum; q_value takes a probability-weighted sum.


# What is this state worth if both sides play optimally?
# Inputs: game supplies the rules; state is the position to solve (the board and whose turn it
# is in adversarial 2048); table maps solved states to their values. Pass {} on the first call.
def solve(game: Game[S, A], state: S, table: dict[S, float]) -> float:
    """the end of the game (no depth limit, no evaluation). The game must be finite.

    table holds the values of the states already solved: if state is in it, return its value;
    otherwise compute it (recursively, as minimax) and store it in the table before returning
    it."""
    if state in table:
        return table[state]  # Return the cached value immediately if present.
    if game.is_terminal(state):
        table[state] = game.utility(state)  # Use the game's utility for a terminal state.
    else:
        values = []
        for action in game.actions(state):
            child = game.result(state, action)
            # Recursively find the value after this move if both sides play optimally from here.
            values.append(solve(game, child, table))
        if game.max_to_move(state):
            table[state] = max(values)
        else:
            table[state] = min(values)
    return table[state]
# Output: the state's minimax value. In this assignment, +1 means the player can force a win,
# and -1 means a perfect opponent can prevent it. Newly solved states, including terminal
# states, are stored in the supplied table.
# Tie rule: no action is selected, so tied actions give the same maximum or minimum value.
# For a nonterminal state outside the table, solve evaluates every child and takes the maximum
# for MAX or the minimum for MIN. It has no depth limit and does not prune on +1 or -1.

# What is the expected value of taking this action?
# Inputs: an MDP with a known probability model, the current state values, a state, a legal
# action in that state, and the discount factor gamma, which must be passed explicitly.
def q_value(mdp: MDP[S, A], values: dict[S, float], state: S, action: A, gamma: float) -> float:
    """Q(state, action) according to values: the sum, over the outcomes (p, s', r) of action in
    state, of p * (r + gamma * V(s')), where V(s') is values[s'], or 0 if s' is terminal."""
    total = 0.0
    # Include every possible outcome. Terminal successors have no future value, but their
    # immediate rewards still count.
    for probability, next_state, reward in mdp.transitions(state, action):
        future = 0.0
        if not mdp.is_terminal(next_state):
            future = values[next_state]  # Look up V(s') only for nonterminal successors.
        total += probability * (reward + gamma * future)
    return total
# Output: a single number. For each (probability, next state, reward) from transitions(),
# add the immediate reward to gamma times the future value, then weight by the probability.

# What is each state worth if the best action can be taken at every step?
# Score all legal actions in the current state and store max(scores) in values[state].
# Inputs: the MDP, discount factor, tolerance, and maximum number of sweeps.
def value_iteration(mdp: MDP[S, A], gamma: float = 1.0, tolerance: float = 1e-9,
                    max_sweeps: int = 100_000) -> tuple[dict[S, float], int]:
    """V*, by value iteration in place. Start with V(s) = 0 for every state. In each sweep, go
    through the states in the order of mdp.states(), and set the value of every state that is
    not terminal to the largest q_value of its actions (terminal states stay at 0). Stop after
    a sweep in which no value changed by more than tolerance, or after max_sweeps sweeps.
    Returns the values and the number of sweeps made."""
    values = {}
    for state in mdp.states():
        values[state] = 0.0

    sweeps = 0
    while sweeps < max_sweeps:
        change = 0.0
        # Sweep in mdp.states() order and update the same dictionary so that later states can
        # use values updated earlier in this sweep.
        for state in mdp.states():
            if mdp.is_terminal(state):
                continue
            old = values[state]
            scores = []
            for action in mdp.actions(state):
                scores.append(q_value(mdp, values, state, action, gamma))
            values[state] = max(scores)
            change = max(change, abs(values[state] - old))
        sweeps += 1
        if change <= tolerance:
            break
    return values, sweeps
# Output: (values, sweeps), the value of every state and the number of sweeps completed.
# All values start at 0, and terminal states stay at 0.
# Tie rule: only the highest Q-value is stored, so a tie does not affect the result.

# Which action should be chosen in each state according to the given value table?
# Inputs: the MDP, the state value table, and the discount factor.
def greedy_policy(mdp: MDP[S, A], values: dict[S, float], gamma: float = 1.0) -> dict[S, A]:
    """The policy that is greedy with respect to values: for every state that is not terminal,
    the action with the largest q_value (if several, the first in the order of mdp.actions)."""
    policy = {}
    for state in mdp.states():  # Return after a single pass through the states.
        if mdp.is_terminal(state):
            continue
        best = float("-inf")
        # Compare all legal actions using the supplied values, which remain unchanged.
        for action in mdp.actions(state):
            score = q_value(mdp, values, state, action, gamma)
            if score > best:
                best = score
                policy[state] = action
    return policy
# Output: a {state: action} dictionary for nonterminal states, scored using q_value.
# Tie rule: the strict > comparison keeps the first highest-scoring action in mdp.actions(state).

# What is each state worth when the given policy is followed throughout?
# Inputs: the MDP, a fixed policy specifying one legal action per nonterminal state, the
# discount factor, tolerance, and maximum number of sweeps.
def evaluate_policy(mdp: MDP[S, A], policy: dict[S, A], gamma: float = 1.0, tolerance: float = 1e-9,
                    max_sweeps: int = 100_000) -> tuple[dict[S, float], int]:
    """The values of policy (which gives an action for every state that is not terminal): for
    every state, the expected total reward from it when following the policy. By iterative policy
    evaluation, in place: like value_iteration, but each state takes the q_value of the action
    of the policy instead of the largest one. Returns the values and the number of sweeps."""
    values = {}
    for state in mdp.states():
        values[state] = 0.0

    sweeps = 0
    # As in value_iteration, start from zero and update the values in place.
    while sweeps < max_sweeps:
        change = 0.0
        for state in mdp.states():
            if mdp.is_terminal(state):
                continue
            old = values[state]
            action = policy[state]
            values[state] = q_value(mdp, values, state, action, gamma)
            change = max(change, abs(values[state] - old))
        sweeps += 1
        # Stop when the maximum absolute change for the sweep is within the tolerance
        # or when the sweep limit is reached.
        if change <= tolerance:
            break
    return values, sweeps
# Output: (values, sweeps), the state values under the policy and the number of sweeps completed.
# In this 2048 MDP with gamma = 1, a nonterminal state's value is the probability of winning
# from that state under the policy.
# Tie rule: policy[state] already specifies the action, so only that action's Q-value is used.
