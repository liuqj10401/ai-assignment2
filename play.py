"""Play adversarial 2048 in the terminal, or watch your search play (once part A works, and
part B for the search):

    python play.py                         you play on a 4x4 board, against a nasty computer
    python play.py --computer random       ... against the random computer of the original game
    python play.py --computer search       ... against alpha-beta (depth 2, your evaluation)
    python play.py --watch                 watch alpha-beta (depth 3, your evaluation) play
    python play.py --watch --depth 1 --evaluation empty
    python play.py --size 3                on a 3x3 board

To move, type w, a, s or d (up, left, down, right) and press Enter; q to stop.
"""
import argparse
import random
import sys
import time

from problems.agents import Computer, Player, nasty_computer, play, random_computer, random_start, search_computer, \
    search_player
from problems.evaluation import empty_cells_evaluation, my_evaluation
from problems.game2048 import Adversarial2048, Board, player_moves, show

KEYS = {"w": "up", "a": "left", "s": "down", "d": "right"}


def human(b: Board) -> str:
    legal = player_moves(b)
    while True:
        key = input(f"your move ({', '.join(k for k, d in KEYS.items() if d in legal)}; q to stop): ").strip().lower()
        if key == "q":
            sys.exit(0)
        if KEYS.get(key) in legal:
            return KEYS[key]
        print("not a legal move")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play adversarial 2048.")
    parser.add_argument("--size", type=int, default=4, help="the size of the board (default 4)")
    parser.add_argument("--target", type=int, default=2048, help="the tile to make (default 2048)")
    parser.add_argument("--computer", choices=["random", "nasty", "search"], default="nasty")
    parser.add_argument("--p", type=float, default=0.5, help="how nasty the nasty computer is (default 0.5)")
    parser.add_argument("--watch", action="store_true", help="watch alpha-beta play instead of playing")
    parser.add_argument("--depth", type=int, default=3, help="the depth of the search of the player you watch")
    parser.add_argument("--evaluation", choices=["empty", "yours"], default="yours")
    parser.add_argument("--delay", type=float, default=0.3, help="seconds between moves, when watching")
    parser.add_argument("--seed", type=int, help="the seed of the random choices")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    game = Adversarial2048(args.target)
    evaluate = my_evaluation if args.evaluation == "yours" else empty_cells_evaluation
    computer: Computer = {"random": lambda: random_computer(rng), "nasty": lambda: nasty_computer(args.p, rng),
                          "search": lambda: search_computer(game, 2, my_evaluation)}[args.computer]()
    player: Player = search_player(game, args.depth, evaluate) if args.watch else human

    def watch(text: str) -> None:
        print(f"\n{text}")
        if args.watch:
            time.sleep(args.delay)

    start = random_start(args.size, args.size, rng)
    print(f"start\n{show(start)}")
    try:
        record = play(player, computer, start, args.target, watch=watch)
    except NotImplementedError as e:
        sys.exit(f"\nnot implemented yet: {e}")
    print(f"\n{'won' if record.won else 'lost'}: largest tile {record.largest}, score {record.score}, "
          f"{record.moves} moves")


if __name__ == "__main__":
    main()
