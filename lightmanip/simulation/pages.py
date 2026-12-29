"""The pages in your browser: the relay of all robots, and each robot on its own. Buttons lead from one to the other."""

import os

from .. import robots
from .show import Show
from .site import KEY, Visited, options, serve
from .studio import Studio
from .trials import trials


def relay(argv):
    """Two arms, a humanoid and a dog pass a bar on, in the browser. Start them there, or choose a robot of your own.

    With --trials they do it one time after another without the browser, and you learn how often that works.
    """
    parser = options("relay", relay.__doc__)
    parser.add_argument("--seed", type=int, default=0, help="where the bar lies")
    parser.add_argument(
        "--trials", type=int, metavar="N", help="do it N times without a page, in the layouts from --seed on"
    )
    parser.add_argument("--out", default="runs/relay.json", help="where the results of the trials go")
    args = parser.parse_args(argv)
    if args.trials:
        if KEY not in os.environ:
            parser.error(f"set {KEY} first")
        return trials(range(args.seed, args.seed + args.trials), args.out)
    show(args, "", args.seed)


def studio(argv):
    """One simulated robot and a few tasks for it, in the browser."""
    parser = options("studio", studio.__doc__)
    parser.add_argument("--robot", choices=robots.names(), default="yam", help="the one to begin with (default: yam)")
    args = parser.parse_args(argv)
    show(args, f"/studio/?robot={args.robot}")


def show(args, place, seed=0):
    serve(Visited(Show, seed), args, place, studio=Visited(Studio))
