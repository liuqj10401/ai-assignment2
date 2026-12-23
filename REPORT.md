# Assignment 2: report

## Team

**Team number:**

| Name | Student ID | Main contributions |
|---|---|---|
| | | |
| | | |
| | | |

## Part A: the game

Briefly describe how your `slide_row` and `slide` work, and any design decisions you made. Do
all the tests of part A pass?

### Proofs

**A3 (a).** After any legal move of the player, the board has an empty cell.

**A3 (b).** Every game ends, whatever the players do.

## Part B: adversarial search

Briefly describe your implementation of alpha-beta and of the ordering. Do all the tests of
part B pass?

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

```

Paste here the table printed by `python experiments.py --team N --part games`.

```

```

### Questions 1 to 4

## Part C: planning

Paste here the tables printed by `python experiments.py --team N --part solve` and
`--part planning`.

```

```

### Questions 5 to 7

## Part D: Q-learning

Paste here the tables printed by `python experiments.py --team N --part learning`.

```

```

### Question 8

## Use of AI tools

Which AI tools did you use, and for what? If you did not use any, say so.
