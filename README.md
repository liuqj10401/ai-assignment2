# Introduction to Artificial Intelligence · Assignment 2

**Adversarial search, planning and Q-learning: adversarial 2048**

| | |
|---|---|
| **Teams** | 3 to 5 students |
| **Submission** | Friday, December 25, 2026, 23:59, on Moodle |
| **Weight** | graded, and defended in person by every member of the team |
| **Covers** | lectures 5 to 7: adversarial search (minimax, alpha-beta, evaluation functions), Markov decision processes and planning (value iteration, policy evaluation), Q-learning |
| **Workload** | about two weeks of part-time work for a team |

In this assignment you program the rules of a game, the algorithms of the last lectures, and
an evaluation function of your own; and you compare them with experiments on instances that
only your team has. The same game is played three ways: against an opponent (adversarial
search), against a random computer whose probabilities you know (planning), and against one
you do not know (Q-learning).

## The game

[2048](https://en.wikipedia.org/wiki/2048_(video_game)) is played on a grid of 4 × 4 cells
(here, of any size). Each cell is empty or holds a tile: a power of 2. The **player** moves up,
down, left or right: all the tiles slide as far as they can in that direction, and two tiles of
the same value that meet merge into one, of twice the value. A tile made by a merge does not
merge again in the same move. A move is legal only if it changes the board, and each merge
earns the value of the new tile as points (the score).

```
2 . 2 4               4 4 . .
2 2 . .     left      4 . . .
. . . .    ----->     . . . .         score: 4 + 4 + 8 = 16
4 . . 4               8 . . .
```

After each move, the **computer** places a new tile, a 2 or a 4, in an empty cell. The player
wins when it makes a tile of the target value (2048 in the original game), and loses when it
cannot move.

In the original game, the computer places its tiles at random. In **adversarial 2048**, the
computer chooses the cell and the tile, as an opponent: the game becomes a two-player,
zero-sum game of perfect information, like those of the lecture. The player is MAX, the
computer is MIN, and a terminal state is worth 1 (the player won) or −1 (it lost).

## Getting started

You need Python 3.10 or later, with no other libraries.

```
python -m unittest                      run the tests (in this folder)
python -m unittest tests.test_game      only the tests of part A (B: tests.test_adversarial,
                                        C: tests.test_planning, D: tests.test_qlearning)
python experiments.py --team 7          run the experiments for team 7, for your report
python play.py                          play the game in the terminal (once part A works)
python play.py --watch                  watch your alpha-beta player (once part B works)
```

Your **team number** is given on Moodle. Your experiments run on instances generated from it,
so every team has its own positions, start boards and computer.

| Folder or file | What it contains | What you do |
|---|---|---|
| `core/` | the abstract classes: `Game`, as in the games lab (with `CountingGame`, which counts the states a search generates), and `Environment`, `MDP` and `QTable`, as in the reinforcement learning labs | read it; do not change it |
| `problems/game2048.py` | the boards, and adversarial 2048 as a `Game` | part A |
| `algorithms/adversarial.py` | minimax and alpha-beta | part B |
| `problems/evaluation.py` | evaluation functions: one given, one yours | part B |
| `algorithms/planning.py` | solving a game exactly; value iteration and policy evaluation | part C |
| `algorithms/qlearning.py` | Q-learning | part D |
| `problems/agents.py` | players and computers, and a function to play a game | read it |
| `problems/mdp2048.py` | 2048 against a random computer, as an MDP | read it |
| `problems/instances.py`, `experiments.py`, `play.py`, `tests/` | your team's instances, the experiments, the game in the terminal, the tests | run them; do not change them |
| `REPORT.md` | the report | fill it in |

Every place where you must write code says `TODO` and raises `NotImplementedError` until you
remove that line. Keep the names and signatures of the functions and methods: the tests and the
experiments use them. You may add helper functions, methods and tests. Use type hints, as in the
labs.

## Part A: the game (15 points)

A board is a tuple of rows, each a tuple of integers, 0 for an empty cell; `board("2 . 4 / . . 2")`
builds one from text, and `show(b)` turns one into text. Boards are immutable and hashable, so they can be
remembered in sets and dictionaries.

**A1. Moves** (`problems/game2048.py`). Write `slide_row`, which slides one row to the left and
merges its tiles; then `slide`, which moves a whole board in any direction with `slide_row`
(the columns of a board are the rows of its transpose); then `player_moves` and
`computer_moves`, the legal moves of each side.

**A2. The game.** Complete `Adversarial2048`, a `Game` whose states are a board and the side to
move: `actions`, `result`, `is_terminal` and `utility`.

**A3. Two proofs**, in the report: (a) after any legal move of the player, the board has an
empty cell, so the computer can always move; (b) every game ends, whatever the players do
(hint: what happens to the sum of the tiles?).

## Part B: adversarial search (35 points)

The algorithms of `algorithms/adversarial.py` work for any `Game`, not only 2048: the tests
also use small games with known answers. They search to a limited depth: the number of moves,
of either side, they look ahead. Where they stop, a terminal state is worth its utility, and
any other state is worth its *evaluation*: an estimate of its value, between −1 and 1.

**B1. Minimax.** Write `minimax`, recursively, and `minimax_decision`, which returns the value
and the best action of the player to move.

**B2. Alpha-beta.** Write `alphabeta` and `alphabeta_decision`: the same values and decisions as
minimax, with pruning, as in the lecture and the games lab.

**B3. Ordering.** The more promising children are searched first, the more alpha-beta prunes.
Write `ordered_children`, and use it in `alphabeta` and `alphabeta_decision` when `ordered` is
true, as their documentation says.

**B4. Your evaluation function** (`problems/evaluation.py`). The given `empty_cells_evaluation`
only counts the empty cells. Design and write `my_evaluation`, a better one: it must stay
strictly between −1 and 1, and be fast. In the report, explain it, and compare it with the
given one in your experiments.

## Part C: planning (20 points)

**C1. Solving the game** (`algorithms/planning.py`). On small boards, the whole game can be
searched to the end. Write `solve`: minimax without a depth limit, which remembers in a table
the value of every state it has solved, and never solves a state twice (memoization). The
experiments use it to find the largest tile the player can make on 2 × 2 and 2 × 3 boards
against a perfect computer.

If the computer places its tiles at random, with known probabilities (as `nasty_placements`, in
`problems/agents.py`), it is not an opponent anymore, but an uncertain environment: the game is
an MDP, where the reward is 1 for the move that makes the target tile and 0 otherwise.
`problems/mdp2048.py` builds it. With γ = 1, the value of a state is the probability of winning
from it.

**C2. Value iteration.** Write `q_value`, and `value_iteration`, which updates the values *in
place*: a single table, where each update uses the newest values, including those computed
earlier in the same sweep. Unlike the lab, the order of the states then matters.

**C3. Policies.** Write `greedy_policy`, the policy that is greedy with respect to some values,
and `evaluate_policy`, which computes the exact values of a policy (iterative policy
evaluation, in place). The experiments use them to compare policies exactly: the optimal one,
the alpha-beta players, and the ones Q-learning learns.

## Part D: Q-learning (10 points)

In `algorithms/qlearning.py`, write `epsilon_greedy` and `q_learning`, as in the lab: the
signatures are the same, and the Q-table can now start from any value (`QTable(initial=1.0)`).
The learner does not know the model of the computer: it only uses `reset`,
`actions` and `step`. The experiments learn against your team's computer, and measure the exact
win probability of the greedy policy of the Q-table as it learns.

## The report (20 points)

Fill in `REPORT.md`: your team, the tables printed by `python experiments.py --team N` for your
team number, your proofs, and your answers to these questions.

1. **Alpha-beta.** Compare the states generated by minimax and by alpha-beta on your positions.
   How do the savings change with the depth? Why do both return the same values, and the same
   moves?
2. **Ordering.** Did ordering the children reduce the number of states generated? With which
   evaluation, and at which depths? Explain, considering what ordering costs, and what the
   empty-cells evaluation says about the computer's placements.
3. **Evaluation and depth.** Describe your evaluation function, and why you designed it so.
   How do the evaluation and the depth change the games? Is the search worth its time?
4. **Opponents.** Which computer was the hardest, and why? A minimax player assumes that the
   computer always makes its best move: is that a good assumption against the random computer?
   Against the alpha-beta computer?
5. **Solving.** What is the largest tile the player can force on 2 × 2 and 2 × 3 boards? Why does
   `solve` need so many fewer states than minimax and alpha-beta without a depth limit? Could the
   4 × 4 game be solved this way?
6. **Value iteration.** Why does the order of the states matter so much when the values are
   updated in place? Prove that in the backward order, the first sweep already computes the
   exact optimal values (so value iteration stops after the second). How many sweeps would the
   version of the lab, which computes a new table in each sweep, need? How does the win
   probability depend on how nasty the computer is?
7. **Planning against search.** Against your team's computer, the alpha-beta players win much
   less often than the optimal policy. Why? Against which computer would they be the better
   choice? On 2 × 3 boards, a perfect computer prevents the player from making 32 (C1); yet the
   optimal policy against the always-nasty computer (p = 1) makes 32 with probability 0.9988.
   How is that possible?
8. **Q-learning.** Compare the learning with initial Q-values 0 and 1, on both boards. Why does
   Q-learning with initial values 0 never learn to win on 2 × 3 to 64, and why do initial
   values of 1 help? Why is the fraction of episodes won while learning lower than the win
   probability of the greedy policy? How many states did learning visit, of how many?

The tests check part of your work; passing them is necessary, not sufficient. The grade also
considers the correctness of the code beyond the tests, its clarity, your proofs, and the
analysis in your report. We will run your code with your team number: the numbers in your
report must be the ones it produces.

## Submission

One member of the team uploads a single file, `team-N.zip` (N being your team number), on
Moodle before **Friday, December 25, 2026, 23:59**. It contains this whole folder, with your
code and your completed `REPORT.md`. Late submissions are not accepted, unless agreed in
advance.

## The defense

After the submission, every team meets the lecturer for an in-person defense of about 20
minutes. **Every member** must be able to explain any part of the submission, not only their
own, to run it, to answer questions on the algorithms behind it, and to explain how to change
the code, without AI tools. The grade of each member depends on the defense: a member who cannot
explain the team's work receives a lower grade than the team, possibly zero. The schedule of the
defenses will be announced on Moodle.

## Use of AI tools

The purpose of the assignment is that you learn the algorithms by implementing them. You may
use AI assistants the way you would use a textbook or a teaching assistant: to understand a
concept, an error message or a Python feature. You may not submit code, proofs or answers that
you could not have written and explained yourselves. In the report, declare which tools you
used and for what. Remember that the defense checks exactly this.

Teams may discuss ideas, but each team writes its own code and report.
