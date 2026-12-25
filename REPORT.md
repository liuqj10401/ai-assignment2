# Assignment 2: report

## Team

**Team number:** 3

| Name | Student ID | Main contributions |
|---|---|---|
| Qijian Liu | 999014632 | Implemented Part A, the minimax-related parts of Part B, and Part D; reviewed and revised the report. |
| Hansong Qi | 999014491 | Implemented the remaining parts of Part B, including `my_evaluation`; ran the experiments and wrote the report, and cleaned up the code before submission. |
| Hanshen Chen | 999015811 | Completed Part C. |

## Part A: the game

In `slide_row`, we filter out zeros, scan left to right merging adjacent equal tiles once each while adding their new value to the score, and pad the end with zeros. In `slide`, left calls `slide_row` directly on each row, right reverses each row before and after sliding, and up and down transpose the board first and transpose back. Keeping boards as tuples of tuples makes them immutable and hashable for dictionaries and sets. All 15 tests in `tests.test_game` pass.

### Proofs

**A3 (a).** After any legal move of the player, the board has an empty cell.

Let $b$ be the board before a legal player move. If $b$ already has an empty cell, it still has at least one after the move because sliding without merges keeps the tile count unchanged and each merge turns two tiles into one. If $b$ is completely full, tiles cannot shift into empty spaces. Since the move is legal it must change the board, so at least one pair of adjacent equal tiles has to merge, leaving an empty cell. In both cases the computer has an empty cell to place a tile.

**A3 (b).** Every game ends, whatever the players do.

Let $S(b)$ be the sum of all tiles on board $b$. A player move only shifts tiles or merges two tiles of value $x$ into $2x$, so $S(b)$ does not change on the player's turn. If the player has not reached the target $T$, then by A3 (a) there is an empty cell and the computer adds a 2 or a 4, increasing $S(b)$ by at least 2 on every full round. Before the player wins, every cell on an $R \times C$ board holds less than $T$, so $S(b) \le R \cdot C \cdot (T - 1)$. Since $S(b)$ grows by at least 2 each round and has a finite upper bound, the game must end in finitely many turns.

## Part B: adversarial search

Our `alphabeta` mirrors `minimax` recursively while passing `alpha` and `beta`. MAX stops once `value >= beta` and updates `alpha`, while MIN stops once `value <= alpha` and updates `beta`. In `alphabeta_decision`, we update `alpha` or `beta` at the root and only change `best_action` on a strict improvement so ties keep the first action.

Without ordering, a generator expression creates children lazily so pruned branches are never built. When `ordered` is true and `depth >= 2`, `ordered_children` generates all children and sorts them by `leaf_value` using Python's stable sort, descending for MAX and ascending for MIN. Ordering is skipped at `depth == 1` because those children are already leaves. All 17 tests in `tests.test_adversarial` pass.

**Your evaluation function.** Define it, and explain your choices.

For an $R \times C$ board $b$ (0-indexed from the top-left), `my_evaluation` combines three features in $[0, 1]$:

- `empty`: the number of empty cells divided by $RC$.
- `corner`: a position-weighted tile average using row-major weights $w_{r,c} = 0.5^{rC + c}$,
  $$\text{corner}(b) = \frac{\sum_{r,c} b_{r,c}\, w_{r,c}}{\sum_{r,c} b_{r,c}}$$
  (or $0$ if the board has no tiles).
- `mono`: the fraction of the $R(C - 1) + (R - 1)C$ horizontally and vertically adjacent pairs with $b_{r,c} \ge b_{r,c+1}$ or $b_{r,c} \ge b_{r+1,c}$ respectively (or $0$ if there are no adjacent pairs).

We combine them as
$$\text{my\_evaluation}(b) = \tanh(1.5\,\text{empty} + 2.0\,\text{corner} + 0.5\,\text{mono} - 2.0).$$

Keeping large tiles in the top-left corner and along the first row is the strongest 2048 heuristic, so `corner` gets the highest weight ($2.0$). Dividing by the tile sum keeps it scale-invariant and works on any $R \times C$ board. Empty cells come second ($1.5$) because running out of space loses the game and blocks merges. `mono` gets weight $0.5$ because it treats all adjacent pairs equally regardless of tile value (including zeros), so it nudges rows and columns into order without dominating the score.

Since each feature is in $[0, 1]$, subtracting $2.0$ puts the input to $\tanh$ in $[-2, 2]$. This keeps $\tanh$ responsive and guarantees $|\text{my\_evaluation}(b)| \le \tanh(2) \approx 0.964 < 1$, well away from floating-point rounding to $\pm 1$. Computing all three features takes $O(RC)$ time per leaf.

### Experiments

Paste here the tables printed by `python experiments.py --team N --part search`.

```
== Part B: minimax and alpha-beta on your team's positions (4x4, to 2048) ==

position 1         position 2         position 3         position 4         
  4  16  64 128     4  8 16 64          .   .   .   2    128  64  32  16    
  .   8   8  32     .  .  8 32          2   .   .   .      2  32   8   2    
  2   .   4   8     2  .  2  8         16   4   .   .     16   8   8   .    
  .   .   2   4     .  .  .  .        128  16   4   .      2   4   .   .    

States generated (in total, for the four positions), and time. 'Agree': the three searches
return the same values, and minimax and alpha-beta the same moves.

evaluation: empty cells
depth             minimax          alpha-beta             ordered  agree
    1          16   0.00s          16   0.00s          16   0.00s  yes
    2         216   0.01s         100   0.00s          80   0.00s  yes
    3         913   0.02s         316   0.01s         378   0.01s  yes
    4      10,241   0.40s       2,199   0.08s       1,798   0.06s  yes
    5      43,263   0.70s       5,418   0.11s       5,756   0.15s  yes
    6                   -      35,851   1.34s      33,097   1.14s  yes

evaluation: yours
depth             minimax          alpha-beta             ordered  agree
    1          16   0.00s          16   0.00s          16   0.00s  yes
    2         216   0.01s         115   0.01s          95   0.00s  yes
    3         913   0.02s         431   0.01s         437   0.01s  yes
    4      10,241   0.46s       2,900   0.13s       2,219   0.10s  yes
    5      43,263   0.96s       7,441   0.18s       9,644   0.34s  yes
    6                   -      55,577   2.60s      61,664   2.79s  yes
```

Paste here the table printed by `python experiments.py --team N --part games`.

```
== Part B: games on 4x4 boards, to 2048 ==

Each line: 10 games, from the same 10 start boards. The largest tile of each game
(from the best game to the worst), and the averages of the score and of the number of moves.

player                    computer              largest tiles                                         score  moves    time
alpha-beta 1, empty cells random                512 256 256 256 256 256 128 128 128 128                2858    243    0.3s
alpha-beta 1, empty cells nasty, p = 0.40       512 256 256 256 128 128 128 128 64 64                  2162    178    0.6s
alpha-beta 1, empty cells alpha-beta 2, yours   256 128 128 64 64 64 64 64 64 64                        747     71    0.7s
alpha-beta 2, empty cells random                1024 512 512 256 256 256 256 256 256 256               5815    419    2.9s
alpha-beta 2, empty cells nasty, p = 0.40       1024 512 256 256 256 256 256 256 128 128               3704    258    2.4s
alpha-beta 2, empty cells alpha-beta 2, yours   256 128 128 64 64 64 64 64 64 64                        818     75    1.3s
alpha-beta 3, empty cells random                1024 512 512 512 512 512 512 512 512 512               7469    503    6.6s
alpha-beta 3, empty cells nasty, p = 0.40       512 512 512 256 256 256 256 256 256 256                3750    256    4.0s
alpha-beta 3, empty cells alpha-beta 2, yours   512 256 256 256 256 256 256 256 128 128                2522    159    3.6s
alpha-beta 1, yours       random                512 512 512 512 256 256 256 256 256 256                4514    345    0.5s
alpha-beta 1, yours       nasty, p = 0.40       512 512 512 512 512 256 256 256 128 128                3929    271    1.0s
alpha-beta 1, yours       alpha-beta 2, yours   64 64 64 64 64 64 64 64 16 16                           451     52    0.5s
alpha-beta 2, yours       random                1024 1024 512 512 512 512 512 256 256 256              7941    535    5.2s
alpha-beta 2, yours       nasty, p = 0.40       512 512 512 512 512 256 256 256 256 128                4451    301    3.6s
alpha-beta 2, yours       alpha-beta 2, yours   128 64 64 64 64 64 64 64 64 64                          764     76    1.3s
alpha-beta 3, yours       random                2048 2048 1024 1024 1024 1024 512 512 512 512         12037    690   13.1s
alpha-beta 3, yours       nasty, p = 0.40       1024 512 512 512 512 512 512 256 256 128               5670    357    7.3s
alpha-beta 3, yours       alpha-beta 2, yours   256 256 256 256 256 256 256 256 256 256                2319    145    3.6s
```

### Questions 1 to 4

#### 1. Alpha-beta

At depth 1, both minimax and alpha-beta generate 16 states since nothing can be pruned in one ply. As depth increases, alpha-beta cuts away much more of the tree. By depth 5, states drop from 43,263 down to 5,418 with `empty cells` and 7,441 with `my_evaluation`, saving over 80%. `my_evaluation` prunes slightly less because continuous scores tie less often than empty cell counts.

Both return the same value because alpha-beta only stops after hitting a bound that an ancestor will never choose anyway, so pruned branches cannot affect the root. Without ordering, both also check actions in the same order. Even if a tied action at the root gets pruned on `value <= alpha` and returns less than or equal to $\alpha$, the root only switches on a strict `>` improvement, so the earlier action is kept. Any strictly better action is never pruned, so both pick the same move too.

#### 2. Ordering

Ordering is skipped at depth 1. With `empty cells`, it saved states at even depths 2, 4, and 6 (for example, from 2,199 down to 1,798 at depth 4), but generated more states at odd depths 3 and 5. With `my_evaluation`, it helped at depths 2 and 4, and hurt at depths 3, 5, and 6 (where depth 6 rose from 55,577 to 61,664).

Ordering has to generate and score all children up front, while unordered alpha-beta generates them lazily and skips pruned ones. Player (MAX) nodes have at most 4 moves so sorting them is cheap, while computer (MIN) nodes have two placements per empty cell. At depth 2, ordering only runs at the MAX root, so it pays off. At odd depths 3 and 5, the layer with remaining depth 2 (the widest layer where ordering runs) is a MIN layer, so ordering forces generating every computer placement there. At depth 6, however, the layer with remaining depth 2 is MAX, not MIN. For `empty_cells_evaluation`, all non-terminal computer placements at a MIN node leave the same number of empty cells, so they tie and sorting does nothing while still generating them all. For `my_evaluation`, the 1-ply score at MIN layers is not accurate enough to recover the extra generation cost; this explains the regressions at depths 5 and 6, where depth 6 still pays for ordering at higher MIN layers (remaining depths 3 and 5) even though its layer with remaining depth 2 is MAX.

#### 3. Evaluation and depth

Our `my_evaluation` is defined above and rewards corner placement, empty cells, and monotonicity. Against `random` and `nasty`, it beats `empty cells` at every depth. At depth 3 against `random`, it averages 12,037 points and reaches 2048 twice, compared to 7,469 and max 1024 for `empty cells`. Against `alpha-beta 2, yours`, `my_evaluation` actually has a slightly lower average score at all three depths, 451 vs 747, 764 vs 818, and 2,319 vs 2,522, likely because that opponent uses the same evaluation to disrupt its corner setup, though at depth 3 `my_evaluation` reaches 256 in all 10 games.

Deeper search improves both evaluators, especially jumping from depth 2 to 3 against `alpha-beta 2, yours`, where the player first sees its own reply after the computer moves. Up to depth 3 the extra time is well worth it, since 10 full games of depth 3 against `random` took only 13.1 seconds and made 2048 reachable. Past depth 3, computer branching makes search much slower, as seen at depths 5 and 6 in the search table.

#### 4. Opponents

The hardest computer was `alpha-beta 2, yours`: it held depth-3 search players to average scores of 2,319–2,522, compared with 3,750–5,670 against `nasty` and 7,469–12,037 against `random`. `random` places tiles at random, and `nasty` uses a one-step legal-move count but is adversarial only 40% of the time; by contrast, `alpha-beta 2, yours` searches two plies ahead every turn and actively tries to hurt the player's position.

Against `random`, assuming that the computer always makes its best move for itself (the worst placement for the player) is too pessimistic: minimax may reject otherwise good moves because it overweights a rare bad tile spawn. Using expected values over the random outcomes is more appropriate, although minimax can still help avoid obvious blunders. Against `alpha-beta 2, yours`, the minimax assumption is much more reasonable, because this opponent uses adversarial search and really is trying to minimize the player's evaluation (and terminal utility).

## Part C: planning

Paste here the tables printed by `python experiments.py --team N --part solve` and
`--part planning`.

```
== Part C: solving small boards exactly ==

2x2      2x3      
. 2      . 2 .    
2 .      2 . .    

The value of the start board (the player to move) with perfect play, for each target. Solve:
the states in the table, and the states generated. Minimax and alpha-beta without a depth
limit (and without a table): the states generated, up to 200,000.

board  target  value     table  generated    time              minimax           alpha-beta
2x2         8     +1       119        252   0.00s        7,292   0.07s          592   0.01s
2x2        16     -1       339        732   0.01s            > 200,000        8,084   0.11s
2x2        32     -1       695      1,428   0.01s            > 200,000       14,552   0.22s
2x3         8     +1     1,093      3,064   0.02s            > 200,000       17,206   0.27s
2x3        16     +1     5,933     16,384   0.15s            > 200,000            > 200,000
2x3        32     -1    19,553     51,334   0.47s            > 200,000            > 200,000
2x3        64     -1    46,345    115,608   1.06s            > 200,000            > 200,000

The largest tile the player can force: 2x2: 8; 2x3: 16

== Part C: planning against your team's computer (nasty with probability p = 0.40) ==

Value iteration, with the states in two orders. The win probability is the expected value
of the start boards, with the optimal policy.

board  target   states  order      sweeps     time      win
2x2        16      254  forward        10    0.01s   0.8418
2x2        16      254  backward        2    0.00s   0.8418
2x3        64   29,322  forward        42    4.25s   0.7224
2x3        64   29,322  backward        2    0.22s   0.7224

The optimal win probability against computers more or less nasty (2x3, to 64):

     p     0.00      0.25      0.40*     0.50      0.75      1.00    (* yours)
   win   0.9393    0.8036    0.7224    0.6715    0.5706    0.4862 

Policies against your team's computer (2x3, to 64): their exact win probabilities.

optimal (value iteration)                      0.7224
first legal move (up, down, left, right)       0.0003  (0.1s)
alpha-beta 1, empty cells                      0.0008  (0.8s)
alpha-beta 2, empty cells                      0.0975  (4.3s)
alpha-beta 1, yours                            0.0008  (1.1s)
alpha-beta 2, yours                            0.1456  (5.2s)

A computer that is always nasty (p = 1), on 2x3 to 32:
the optimal policy wins with probability 0.9988
```

### Questions 5 to 7

#### 5. Solving

On our team's start boards, the largest tile the player can force against a perfect computer is 8 on 2x2 and 16 on 2x3.

`solve` generates far fewer states than depth-unlimited minimax and alpha-beta because 2048 has many transpositions where different move sequences reach the same board. Plain minimax and alpha-beta search a tree and re-solve repeated boards over and over, quickly passing the 200,000 limit. Memoizing solved states in a table means each reachable state is solved once, so even 2x3 to 64 only needs 46,345 table entries and takes 1.06 seconds.

The 4x4 game to 2048 cannot be solved this way. On 16 cells with tiles up to 1024 before winning, the number of reachable boards is way too large to fit in memory or search in reasonable time.

#### 6. Value iteration

With in-place updates, each state immediately reads values updated earlier in the same sweep. In `forward` order, which visits states breadth-first from the start, earlier boards are updated before their successors, so values only travel backward slowly. In `backward` order, successors are updated first, so exact values propagate back to the start in one sweep, cutting sweeps from 10 to 2 on 2x2 to 16 and from 42 to 2 on 2x3 to 64.

In `Game2048MDP`, `backward` sorts states by decreasing tile sum. A player move keeps the tile sum unchanged. If it reaches the target tile, the next state is terminal with reward 1 and future value 0. Otherwise the computer adds a 2 or a 4, giving either a losing terminal state with value 0 or a non-terminal successor $s'$ with a strictly larger tile sum than $s$. Thus every non-terminal successor $s'$ comes before $s$ in backward order. By induction along this order, sweep 1 sets $V(s) = V^*(s)$ for every state. Terminal states stay at 0, and the first non-terminal state has the largest tile sum so all its successors are terminal. For any non-terminal state $s$, every non-terminal successor $s'$ already holds $V^*(s')$ by the induction hypothesis and terminal successors contribute 0 future value, so `q_value` gives $Q^*(s, a)$ and taking the maximum gives $V^*(s)$ by the Bellman optimality equation. Sweep 2 then changes nothing, so value iteration stops after 2 sweeps.

In `q_iteration` from the RL lab, each sweep builds a new table using only values from the previous table, so state order does not matter at all. After $k$ sweeps the table only sees rewards up to $k$ moves ahead, meaning values move backward by one player move per sweep. To converge, it therefore needs one sweep for each move in the longest winning path that affects the values, plus one extra sweep to check that nothing changed. That takes roughly as many sweeps as or slightly more than our forward order, around 10 on 2x2 to 16 and around 45 on 2x3 to 64, regardless of whether the states are ordered forward or backward.

As `p` increases from 0.00 to 1.00 on 2x3 to 64, the optimal win probability drops steadily from 0.9393 down to 0.7224 at our team's 0.40 and 0.4862 at 1.00.

#### 7. Planning against search

Against our team's computer with `p = 0.40` on 2x3 to 64, the optimal policy wins with probability 0.7224, while alpha-beta only reaches 0.0008 at depth 1 and 0.0975 or 0.1456 at depth 2. Depths 1 and 2 are too shallow to plan the merge sequences needed for 64 on a 2x3 board, the heuristics do not measure exact win probabilities, and alpha-beta plans for a worst-case opponent instead of using the real `p = 0.40` transition probabilities.

Alpha-beta is the better choice against a true adversarial computer like `search_computer` or a perfect opponent, and it is also the only practical choice on 4x4 boards where building an MDP is impossible.

Even though a perfect computer blocks 32 on 2x3 in C1, the optimal policy against `p = 1` wins 2x3 to 32 with probability 0.9988 because `nasty_placements` only looks one step ahead. It picks a placement that leaves the fewest legal moves on the next turn and breaks ties at random. When many placements tie for the same number of legal moves, `nasty` picks randomly among them instead of blocking the specific merge the player needs, whereas a perfect opponent looks all the way to the end of the game.

## Part D: Q-learning

Paste here the tables printed by `python experiments.py --team N --part learning`.

```
== Part D: Q-learning against your team's computer (p = 0.40) ==

alpha = 0.2, epsilon = 0.1, gamma = 1. After every 10% of the episodes:
- greedy: the exact win probability of the greedy policy of the Q-table (by policy evaluation);
- while learning: the fraction of the episodes won while learning, since the previous line;
- visited: the number of states in the Q-table.

2x2 to 16, initial Q-values 0 (the optimal policy wins with probability 0.8418; 196 states are not terminal)

  episodes    greedy  while learning   visited
     2,000    0.8040           0.610       171
     4,000    0.8165           0.715       176
     6,000    0.8302           0.690       180
     8,000    0.8296           0.723       181
    10,000    0.8301           0.713       181
    12,000    0.8299           0.686       182
    14,000    0.8418           0.717       182
    16,000    0.8418           0.717       182
    18,000    0.8418           0.718       183
    20,000    0.8418           0.721       183
(1s)

2x2 to 16, initial Q-values 1 (the optimal policy wins with probability 0.8418; 196 states are not terminal)

  episodes    greedy  while learning   visited
     2,000    0.8207           0.660       180
     4,000    0.8365           0.729       190
     6,000    0.8370           0.726       192
     8,000    0.8362           0.718       192
    10,000    0.8339           0.704       195
    12,000    0.8288           0.715       195
    14,000    0.8392           0.740       195
    16,000    0.8391           0.721       195
    18,000    0.8366           0.701       195
    20,000    0.8417           0.730       195
(1s)

2x3 to 64, initial Q-values 0 (the optimal policy wins with probability 0.7224; 24,282 states are not terminal)

  episodes    greedy  while learning   visited
    20,000    0.0003           0.000     8,505
    40,000    0.0003           0.000     9,811
    60,000    0.0003           0.000    10,666
    80,000    0.0003           0.000    11,243
   100,000    0.0003           0.000    11,612
   120,000    0.0003           0.000    11,937
   140,000    0.0003           0.000    12,229
   160,000    0.0003           0.000    12,464
   180,000    0.0003           0.000    12,677
   200,000    0.0003           0.000    12,868
(18s)

2x3 to 64, initial Q-values 1 (the optimal policy wins with probability 0.7224; 24,282 states are not terminal)

  episodes    greedy  while learning   visited
    20,000    0.1898           0.035    13,998
    40,000    0.2945           0.129    16,014
    60,000    0.3671           0.166    17,002
    80,000    0.4332           0.207    17,623
   100,000    0.5179           0.238    18,057
   120,000    0.5632           0.270    18,387
   140,000    0.5760           0.283    18,632
   160,000    0.6126           0.304    18,804
   180,000    0.6263           0.305    18,936
   200,000    0.6369           0.313    19,077
(32s)
```

### Question 8

On 2x2 to 16 both initializations learn near-optimal play within 20,000 episodes. Initial Q-values of 0 end with greedy win probability 0.8418 and initial Q-values of 1 end at 0.8417, close to the optimal value 0.8418. On 2x3 to 64 initial Q-values of 0 never learn to win. The greedy win probability stays at 0.0003 and the win fraction while learning stays at 0.000 across all 200,000 episodes. With initial Q-values of 1 the greedy win probability climbs steadily from 0.1898 at 20,000 episodes to 0.6369 at 200,000 episodes, against the optimal value 0.7224.

On 2x2 to 16 games are short, so even random moves quickly reach winning states and propagate positive Q-values back. On 2x3 to 64 only making 64 gives reward 1 and every other move gives 0, and winning needs a much longer sequence of merges. Starting from 0, losing episodes just update 0 toward 0. While all Q-values are 0, `QTable.best_action` breaks ties randomly, so during training the agent wanders and almost never reaches 64. The exact greedy evaluation uses `learned_policy`, which breaks ties by picking the first legal action, so the reported greedy value 0.0003 is the same as the win probability of the first legal move.

Initial Q-values of 1 act as optimistic initialization. Early non-terminal moves stay at Q-value 1 because their target is reward 0 plus gamma times max Q, which is 1. When a move leads to a losing terminal state its target is 0, so its Q-value drops to 1 minus alpha, which is 0.8 with alpha = 0.2. Once a tried action falls below 1, greedy selection switches to untried actions still at 1, which forces wide exploration until winning paths to 64 are found.

At 200,000 episodes on 2x3 to 64 the win fraction while learning is 0.313 while the greedy win probability is 0.6369. It stays lower for two reasons. During training the agent uses epsilon-greedy with epsilon = 0.1, so a random move 10% of the time over dozens of turns can ruin a winning board, while the greedy policy makes no random moves. Also the win fraction while learning is averaged over the whole preceding block of episodes while the Q-table was still improving, whereas the greedy value is evaluated at the end of that block.

On 2x2 to 16 learning visited 183 of the 196 non-terminal states with initial Q-values of 0 and 195 with initial Q-values of 1. On 2x3 to 64 it visited 12,868 of the 24,282 states with initial 0 and 19,077 with initial 1. Optimistic initialization therefore explores many more states.

## Use of AI tools

We used AI assistants as a learning aid and for checking our work. We used them to review and better understand the concepts and algorithms from the lecture slides, to help locate and debug errors in our code, to check the grammar and wording of this report, and to learn Python syntax and features used in the implementation.
