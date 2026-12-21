"""Run the experiments of the assignment on your team's instances, and print the tables for
your report:

    python experiments.py --team 7                   all the experiments (a few minutes)
    python experiments.py --team 7 --part games      only one part: search, games, solve, planning, learning

The results depend on your team number, and on random choices: the generators are seeded with
your team number, so running the same code again gives the same results.
"""
import argparse
import math
import random
import sys
import time
from collections.abc import Callable
from typing import Any, Optional

from algorithms.adversarial import alphabeta, alphabeta_decision, minimax, minimax_decision
from algorithms.planning import evaluate_policy, solve, value_iteration
from algorithms.qlearning import learned_policy, q_learning
from core.game import CountingGame, Evaluation, Game
from core.qtable import QTable
from problems.agents import (Computer, Player, nasty_computer, nasty_model, play, random_computer, random_start,
                             search_computer, search_player)
from problems.evaluation import empty_cells_evaluation, my_evaluation
from problems.game2048 import Action, Adversarial2048, Board, State, show
from problems.instances import nastiness, search_positions, seed, solve_start
from problems.mdp2048 import Game2048MDP

EVALUATIONS: list[tuple[str, Evaluation[State]]] = [("empty cells", empty_cells_evaluation), ("yours", my_evaluation)]


class OutOfBudget(Exception):
    pass


class BudgetGame(CountingGame[State, Action]):
    """Counts the states generated, and stops the search after budget of them."""

    def __init__(self, game: Game[State, Action], budget: int) -> None:
        super().__init__(game)
        self.budget = budget

    def result(self, state: State, action: Action) -> State:
        if self.generated >= self.budget:
            raise OutOfBudget()
        return super().result(state, action)


def side_by_side(boards: list[Board], titles: list[str]) -> str:
    blocks = [[title] + show(b).split("\n") for b, title in zip(boards, titles)]
    width = max(len(line) for block in blocks for line in block) + 4
    return "\n".join("".join(f"{block[i]:<{width}}" for block in blocks) for i in range(len(blocks[0])))


def timed(f: Callable[[], Any]) -> tuple[Any, float]:
    start = time.time()
    result = f()
    return result, time.time() - start


# ------------------------------------------------------------------ part B: search

SEARCH_BUDGET = 1_000_000
MINIMAX_DEPTHS, ALPHA_BETA_DEPTHS = 5, 6


def search_part(team: int) -> None:
    print("== Part B: minimax and alpha-beta on your team's positions (4x4, to 2048) ==\n")
    positions = search_positions(team)
    print(side_by_side(positions, [f"position {i + 1}" for i in range(len(positions))]))
    print("\nStates generated (in total, for the four positions), and time. 'Agree': the three searches"
          "\nreturn the same values, and minimax and alpha-beta the same moves.")
    game = Adversarial2048(2048)
    for name, evaluate in EVALUATIONS:
        print(f"\nevaluation: {name}")
        print(f"{'depth':>5}  {'minimax':>18}  {'alpha-beta':>18}  {'ordered':>18}  agree")
        for depth in range(1, ALPHA_BETA_DEPTHS + 1):
            cells: list[str] = []
            decisions: list[Optional[list[tuple[float, Action]]]] = []
            for search in ("minimax", "alpha-beta", "ordered"):
                if search == "minimax" and depth > MINIMAX_DEPTHS:
                    cells.append(f"{'-':>18}")
                    decisions.append(None)
                    continue
                total, seconds = 0, 0.0
                found: list[tuple[float, Action]] = []
                try:
                    for b in positions:
                        counting = BudgetGame(game, SEARCH_BUDGET - total)
                        if search == "minimax":
                            decision, t = timed(lambda: minimax_decision(counting, State(b, True), depth, evaluate))
                        else:
                            decision, t = timed(lambda: alphabeta_decision(counting, State(b, True), depth, evaluate,
                                                                   ordered=search == "ordered"))
                        total, seconds = total + counting.generated, seconds + t
                        found.append(decision)
                    cells.append(f"{total:>10,} {seconds:6.2f}s")
                    decisions.append(found)
                except OutOfBudget:
                    cells.append(f"{'> ' + format(SEARCH_BUDGET, ','):>18}")
                    decisions.append(None)
            done = [d for d in decisions if d is not None]
            same_values = all([v for v, _ in d] == [v for v, _ in done[0]] for d in done)
            same_moves = decisions[0] is None or decisions[1] is None or decisions[0] == decisions[1]
            print(f"{depth:>5}  {'  '.join(cells)}  {'yes' if same_values and same_moves else 'NO'}", flush=True)


# ------------------------------------------------------------------ part B: games

GAME_DEPTHS = (1, 2, 3)


def games_part(team: int, games: int) -> None:
    p = nastiness(team)
    print("== Part B: games on 4x4 boards, to 2048 ==\n")
    print(f"Each line: {games} games, from the same {games} start boards. The largest tile of each game"
          "\n(from the best game to the worst), and the averages of the score and of the number of moves.")
    game = Adversarial2048(2048)
    computers: list[tuple[str, Callable[[random.Random], Computer]]] = [
        ("random", random_computer),
        (f"nasty, p = {p:.2f}", lambda rng: nasty_computer(p, rng)),
        ("alpha-beta 2, yours", lambda rng: search_computer(game, 2, my_evaluation)),
    ]
    print(f"\n{'player':<26}{'computer':<22}{'largest tiles':<52}{'score':>7}{'moves':>7}{'time':>8}")
    for name, evaluate in EVALUATIONS:
        for depth in GAME_DEPTHS:
            player: Player = search_player(game, depth, evaluate)
            for computer_name, make_computer in computers:
                start = time.time()
                records = []
                for g in range(games):
                    rng = random.Random(seed(team) + g)
                    records.append(play(player, make_computer(rng), random_start(4, 4, rng), 2048))
                tiles = " ".join(str(r.largest) for r in sorted(records, key=lambda r: -r.largest))
                score = sum(r.score for r in records) / games
                moves = sum(r.moves for r in records) / games
                print(f"{'alpha-beta ' + str(depth) + ', ' + name:<26}{computer_name:<22}{tiles:<52}"
                      f"{score:>7.0f}{moves:>7.0f}{time.time() - start:>7.1f}s", flush=True)


# ------------------------------------------------------------------ part C: solving

SOLVE_BUDGET = 200_000
SOLVED = ((2, 2, (8, 16, 32)), (2, 3, (8, 16, 32, 64)))


def solve_part(team: int) -> None:
    print("== Part C: solving small boards exactly ==\n")
    starts = {(rows, cols): solve_start(team, rows, cols) for rows, cols, _ in SOLVED}
    print(side_by_side(list(starts.values()), [f"{rows}x{cols}" for rows, cols in starts]))
    print("\nThe value of the start board (the player to move) with perfect play, for each target. Solve:"
          "\nthe states in the table, and the states generated. Minimax and alpha-beta without a depth"
          f"\nlimit (and without a table): the states generated, up to {SOLVE_BUDGET:,}.\n")
    print(f"{'board':<6}{'target':>7}{'value':>7}{'table':>10}{'generated':>11}{'time':>8}   "
          f"{'minimax':>18}   {'alpha-beta':>18}")
    forced: dict[str, int] = {}
    for rows, cols, targets in SOLVED:
        start = State(starts[(rows, cols)], True)
        for target in targets:
            game = Adversarial2048(target)
            counting = CountingGame(game)
            table: dict[State, float] = {}
            value, seconds = timed(lambda: solve(counting, start, table))
            if value > 0:
                forced[f"{rows}x{cols}"] = target
            line = (f"{str(rows) + 'x' + str(cols):<6}{target:>7}{value:>+7.0f}{len(table):>10,}{counting.generated:>11,}"
                    f"{seconds:>7.2f}s")
            for search in ("minimax", "alpha-beta"):
                budget = BudgetGame(game, SOLVE_BUDGET)
                try:
                    if search == "minimax":
                        v, t = timed(lambda: minimax(budget, start, 1000, empty_cells_evaluation))
                    else:
                        v, t = timed(lambda: alphabeta(budget, start, 1000, empty_cells_evaluation,
                                                              -math.inf, math.inf))
                    line += f"   {budget.generated:>10,} {t:6.2f}s"
                    if v != value:
                        line += " (a different value!)"
                except OutOfBudget:
                    line += f"   {'> ' + format(SOLVE_BUDGET, ','):>18}"
            print(line, flush=True)
    print("\nThe largest tile the player can force: " +
          "; ".join(f"{board}: {forced.get(board, 'none of these')}" for board in ("2x2", "2x3")))


# ------------------------------------------------------------------ part C: planning

def planning_part(team: int) -> None:
    p = nastiness(team)
    print(f"== Part C: planning against your team's computer (nasty with probability p = {p:.2f}) ==\n")
    print("Value iteration, with the states in two orders. The win probability is the expected value"
          "\nof the start boards, with the optimal policy.\n")
    print(f"{'board':<6}{'target':>7}{'states':>9}  {'order':<10}{'sweeps':>7}{'time':>9}{'win':>9}")
    for rows, cols, target in ((2, 2, 16), (2, 3, 64)):
        mdp = Game2048MDP(rows, cols, target, nasty_model(p))
        for order in ("forward", "backward"):
            mdp.set_order(order)
            (values, sweeps), seconds = timed(lambda: value_iteration(mdp))
            print(f"{str(rows) + 'x' + str(cols):<6}{target:>7}{len(mdp.states()):>9,}  {order:<10}{sweeps:>7}"
                  f"{seconds:>8.2f}s{mdp.start_value(values):>9.4f}", flush=True)

    print("\nThe optimal win probability against computers more or less nasty (2x3, to 64):\n")
    line1, line2 = f"{'p':>6}", f"{'win':>6}"
    for q in sorted({0.0, 0.25, 0.5, 0.75, 1.0, p}):
        mdp = Game2048MDP(2, 3, 64, nasty_model(q), "backward")
        values, _ = value_iteration(mdp)
        line1 += f"{q:>9.2f}" + ("*" if q == p else " ")
        line2 += f"{mdp.start_value(values):>9.4f} "
    print(f"{line1}   (* yours)\n{line2}", flush=True)

    print("\nPolicies against your team's computer (2x3, to 64): their exact win probabilities.\n")
    mdp = Game2048MDP(2, 3, 64, nasty_model(p), "backward")
    optimal, _ = value_iteration(mdp)
    playing = [s for s in mdp.states() if not mdp.is_terminal(s)]

    def policy_of(player: Player) -> Callable[[], dict[Board, str]]:
        return lambda: {s: player(s) for s in playing}

    policies = [("first legal move (up, down, left, right)", policy_of(lambda b: mdp.actions(b)[0]))]
    game = Adversarial2048(64)
    for name, evaluate in EVALUATIONS:
        for depth in (1, 2):
            policies.append((f"alpha-beta {depth}, {name}", policy_of(search_player(game, depth, evaluate))))
    print(f"{'optimal (value iteration)':<45}{mdp.start_value(optimal):>8.4f}")
    for name, make_policy in policies:
        (values, _), seconds = timed(lambda: evaluate_policy(mdp, make_policy()))
        print(f"{name:<45}{mdp.start_value(values):>8.4f}  ({seconds:.1f}s)", flush=True)

    print("\nA computer that is always nasty (p = 1), on 2x3 to 32:")
    mdp = Game2048MDP(2, 3, 32, nasty_model(1.0), "backward")
    values, _ = value_iteration(mdp)
    print(f"the optimal policy wins with probability {mdp.start_value(values):.4f}")


# ------------------------------------------------------------------ part D: Q-learning

LEARNING = ((2, 2, 16, 20_000), (2, 3, 64, 200_000))
CHECKPOINTS, ALPHA, EPSILON = 10, 0.2, 0.1


def learning_part(team: int) -> None:
    p = nastiness(team)
    print(f"== Part D: Q-learning against your team's computer (p = {p:.2f}) ==\n")
    print(f"alpha = {ALPHA}, epsilon = {EPSILON}, gamma = 1. After every {100 // CHECKPOINTS}% of the episodes:"
          "\n- greedy: the exact win probability of the greedy policy of the Q-table (by policy evaluation);"
          "\n- while learning: the fraction of the episodes won while learning, since the previous line;"
          "\n- visited: the number of states in the Q-table.")
    for rows, cols, target, episodes in LEARNING:
        mdp = Game2048MDP(rows, cols, target, nasty_model(p), "backward")
        optimal, _ = value_iteration(mdp)
        playing = sum(1 for s in mdp.states() if not mdp.is_terminal(s))
        for initial in (0.0, 1.0):
            print(f"\n{rows}x{cols} to {target}, initial Q-values {initial:.0f} (the optimal policy wins with "
                  f"probability {mdp.start_value(optimal):.4f}; {playing:,} states are not terminal)\n")
            print(f"{'episodes':>10}{'greedy':>10}{'while learning':>16}{'visited':>10}")
            random.seed(seed(team))
            q: QTable[Board, str] = QTable(initial=initial)
            start = time.time()
            for checkpoint in range(1, CHECKPOINTS + 1):
                history: list[float] = []
                q_learning(mdp, episodes // CHECKPOINTS, ALPHA, 1.0, EPSILON, q=q, history=history)
                values, _ = evaluate_policy(mdp, learned_policy(mdp, q))
                print(f"{checkpoint * episodes // CHECKPOINTS:>10,}{mdp.start_value(values):>10.4f}"
                      f"{sum(history) / len(history):>16.3f}{len(q.states()):>10,}", flush=True)
            print(f"({time.time() - start:.0f}s)")


# ------------------------------------------------------------------ main

PARTS = {"search": search_part, "solve": solve_part, "planning": planning_part, "learning": learning_part}


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run the experiments of assignment 2.")
    parser.add_argument("--team", type=int, required=True, help="your team number")
    parser.add_argument("--part", choices=["search", "games", "solve", "planning", "learning"],
                        help="run only this part")
    parser.add_argument("--games", type=int, default=10, help="the number of games per line of the games part")
    args = parser.parse_args(argv)
    sys.setrecursionlimit(10_000)
    for name in ("search", "games", "solve", "planning", "learning"):
        if args.part in (None, name):
            try:
                if name == "games":
                    games_part(args.team, args.games)
                else:
                    PARTS[name](args.team)
            except NotImplementedError as e:
                print(f"\nnot implemented yet: {e}")
            print()


if __name__ == "__main__":
    main()
