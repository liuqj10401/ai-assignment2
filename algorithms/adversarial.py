"""Adversarial search, limited to a depth, for any Game (part B).

The depth is the number of moves (of either player) the search looks ahead. Where it stops, a
terminal state is worth its utility, and any other state is worth its evaluation: see
leaf_value. The functions work for any game: they use only the methods of Game.
"""
import math
from collections.abc import Iterable
from typing import Optional

from core.game import A, Evaluation, Game, S


def leaf_value(game: Game[S, A], state: S, evaluate: Evaluation[S]) -> float:
    """Given: the value of a state where the search stops: its utility if it is terminal, its
    evaluation otherwise."""
    return game.utility(state) if game.is_terminal(state) else evaluate(state)


# ------------------------------------------------------------------ minimax

def minimax(game: Game[S, A], state: S, depth: int, evaluate: Evaluation[S]) -> float:
    """The minimax value of state, looking depth moves ahead: leaf_value if state is terminal
    or depth is 0; otherwise, the largest (MAX to move) or smallest (MIN to move) minimax value
    of the states after each action, looking depth - 1 moves ahead."""
    # TODO: recursively, as in the lecture, with a depth limit.
    if game.is_terminal(state) or depth == 0:
        return leaf_value(game, state, evaluate)

    if game.max_to_move(state):
        best = -float('inf')
        for a in game.actions(state):
            next_state = game.result(state, a)
            val = minimax(game, next_state, depth - 1, evaluate)
            if val > best:
                best = val
        return best
    else:
        best = float('inf')
        for a in game.actions(state):
            next_state = game.result(state, a)
            val = minimax(game, next_state, depth - 1, evaluate)
            if val < best:
                best = val
        return best

def minimax_decision(game: Game[S, A], state: S, depth: int, evaluate: Evaluation[S]) -> tuple[float, A]:
    """The decision of the player to move in state (not terminal), looking depth >= 1 moves
    ahead: its minimax value, and an action that achieves it. If several actions do, the first
    one in the order of game.actions."""
    # TODO: call minimax on the state after each action.
    best_action = None
    best_val = 0.0

    for a in game.actions(state):
        next_state = game.result(state, a)
        val = minimax(game, next_state, depth - 1, evaluate)

        if best_action is None:
            best_action = a
            best_val = val
        elif game.max_to_move(state):
            if val > best_val:
                best_val = val
                best_action = a
        else:
            if val < best_val:
                best_val = val
                best_action = a

    assert best_action is not None
    return best_val, best_action

# ------------------------------------------------------------------ alpha-beta

def ordered_children(game: Game[S, A], state: S, evaluate: Evaluation[S]) -> list[tuple[A, S]]:
    """The actions of the player to move in state, each with the state it leads to, best first
    for that player according to leaf_value: by decreasing value if MAX is to move, by
    increasing value if MIN is. Actions of equal value stay in the order of game.actions."""
    # TODO: generate all the children, and sort them (sorted is stable).
    children = [(action, game.result(state, action)) for action in game.actions(state)]
    children.sort(key=lambda item: leaf_value(game, item[1], evaluate), reverse=game.max_to_move(state))
    return children


def alphabeta(game: Game[S, A], state: S, depth: int, evaluate: Evaluation[S],
              alpha: float, beta: float, ordered: bool = False) -> float:
    """The minimax value of state, looking depth moves ahead, with alpha-beta pruning: alpha is
    the best value MAX is already sure to get on the path to state, and beta the best value for
    MIN. As in the lecture, MAX stops searching the remaining actions as soon as it finds a
    value >= beta, and MIN as soon as it finds a value <= alpha; the value returned is then not
    exact, but it does not change the decision above.

    Without ordering, generate the children one at a time, in the order of game.actions, so that
    pruning saves generating the remaining ones. With ordering, search them in the order of
    ordered_children, but only where depth >= 2: where depth is 1 the children are leaves, and
    sorting them would cost evaluating them all, which is what pruning saves."""
    # TODO: like minimax, with alpha and beta.
    if game.is_terminal(state) or depth == 0:
        return leaf_value(game, state, evaluate)

    if ordered and depth >= 2:
        next_states = (s for _, s in ordered_children(game, state, evaluate))
    else:
        next_states = (game.result(state, a) for a in game.actions(state))

    if game.max_to_move(state):
        value = -math.inf
        for next_state in next_states:
            value = max(value, alphabeta(game, next_state, depth - 1, evaluate, alpha, beta, ordered))
            if value >= beta:
                return value
            alpha = max(alpha, value)
        return value
    else:
        value = math.inf
        for next_state in next_states:
            value = min(value, alphabeta(game, next_state, depth - 1, evaluate, alpha, beta, ordered))
            if value <= alpha:
                return value
            beta = min(beta, value)
        return value

def alphabeta_decision(game: Game[S, A], state: S, depth: int, evaluate: Evaluation[S],
                       ordered: bool = False) -> tuple[float, A]:
    """The decision of the player to move in state (not terminal), looking depth >= 1 moves
    ahead, with alpha-beta pruning: the same value as minimax_decision and, without ordering,
    the same action. With ordering (and depth >= 2), the actions are searched in the order of
    ordered_children, and of equal values, the first one searched is chosen."""
    # TODO: like minimax_decision, keeping alpha (or beta) up to date at
    #       the root.
    if ordered and depth >= 2:
        children: Iterable[tuple[A, S]] = ordered_children(game, state, evaluate)
    else:
        children = ((a, game.result(state, a)) for a in game.actions(state))

    alpha, beta = -math.inf, math.inf
    best_action: Optional[A] = None

    if game.max_to_move(state):
        best_val = -math.inf
        for action, next_state in children:
            val = alphabeta(game, next_state, depth - 1, evaluate, alpha, beta, ordered)
            if best_action is None or val > best_val:
                best_val = val
                best_action = action
            alpha = max(alpha, best_val)
    else:
        best_val = math.inf
        for action, next_state in children:
            val = alphabeta(game, next_state, depth - 1, evaluate, alpha, beta, ordered)
            if best_action is None or val < best_val:
                best_val = val
                best_action = action
            beta = min(beta, best_val)

    assert best_action is not None
    return best_val, best_action
