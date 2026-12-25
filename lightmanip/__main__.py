"""LightManip-0 on simulated and real robots. Without a command it shows the relay.

relay     watch two arms, a humanoid and a dog pass a bar on, or pick one of them on the page
studio    begin with one simulated robot, and start the model on a task
simulate  run one task in the browser, and write a video and a result file
real      run an instruction on a real robot
"""

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "relay": ("simulation.pages", "relay"),
    "studio": ("simulation.pages", "studio"),
    "simulate": ("simulation.run", "main"),
    "real": ("real.run", "main"),
}


def main():
    formatter = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(prog="lightmanip", description=__doc__, formatter_class=formatter)
    parser.add_argument(
        "command", choices=COMMANDS, nargs="?", default="relay", help="add -h after it to see its options"
    )
    module, function = COMMANDS[parser.parse_args(sys.argv[1:2]).command]
    try:
        run = getattr(import_module(f"lightmanip.{module}"), function)
    except ModuleNotFoundError as problem:
        parser.error(f"{problem}. Each real robot has its own packages: uv run --extra yam lightmanip real")
    run(sys.argv[2:])


if __name__ == "__main__":
    main()
