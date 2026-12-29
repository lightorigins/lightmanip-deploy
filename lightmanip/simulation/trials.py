"""Lets the robots pass the bar on one time after another without a page, each time in another layout, and counts."""

import collections
import json
import statistics
from pathlib import Path

from .relay import Relay


def trial(seed):
    """One relay, as a result that can be written into a file."""
    replies = []

    def hear(message):
        if message["kind"] == "reply":
            replies.append(message["ms"])

    relay = Relay(seed, tell=hear)
    try:
        began = relay.world.time
        passed = relay.run()
        return {
            "seed": seed,
            "passed": passed,
            "at_once": passed and all(worked for _, _, worked in relay.tries),
            "seconds": round(relay.world.time - began),
            "requests": relay.requests,
            "reply_ms": round(statistics.median(replies)) if replies else None,
            "tries": relay.tries,
            "bar": relay.where(),
            "error": relay.problem,
        }
    finally:
        relay.world.close()


def trials(seeds, out):
    """Writes the results after every relay, so that nothing is lost when it is stopped."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        results.append(result := trial(seed))
        passed, at_once = (sum(run[key] for run in results) for key in ("passed", "at_once"))
        out.write_text(json.dumps({"passed": passed, "at_once": at_once, "runs": results}, indent=2) + "\n")
        end = "passed on, at once" if result["at_once"] else "passed on" if result["passed"] else "NOT passed on"
        print(f"layout {seed}: {end}, after {result['seconds']} s and {result['requests']} requests", flush=True)
        if result["error"]:
            raise SystemExit(f"The API did not answer as it should, so the trials end here: {result['error']}")
    print(f"\n{passed} of {len(results)} times passed on to the last robot, {at_once} times without a second try")
    moves = collections.defaultdict(list)
    for result in results:
        for taker, giver, worked in result["tries"]:
            moves[f"{taker} from {giver or 'the bench'}"].append(worked)
    for move, worked in moves.items():
        print(f"{sum(worked):4} of {len(worked):3}  {move}")
