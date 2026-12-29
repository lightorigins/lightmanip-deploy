"""One run of the model on a simulated robot. The studio and the command line both go through here."""

import statistics
import time
from http.client import HTTPException

from .. import client


def explain(problem):
    """What went wrong, in words that help."""
    text = str(problem) or repr(problem)
    if "HTTP 401" in text or "HTTP 403" in text:
        return f"the API at {client.address().hostname} does not accept this key ({text})"
    if "HTTP 429" in text:
        return f"the API allows no more requests now. Another program may be using this key ({text})"
    if isinstance(problem, OSError):
        return f"the API cannot be reached ({text})"
    return text


def root_cause(problem):
    """What went wrong first, if releasing the session failed too."""
    return problem.__context__ if problem.__context__ and not problem.__cause__ else problem


def timing(values):
    if not values:
        return None
    return {"median": round(statistics.median(values), 2), "max": round(max(values), 2)}


def play(station, instruction, max_steps, time_scale, heard=lambda reply, steps, milliseconds: None):
    """Lets the model work until it is done, and returns how that went. heard gets every reply."""
    began, stop, error, round_trips, observations, steps = station.data.time, False, None, [], [], 0
    try:
        session = client.Session(station.views, station.arm_order)
        ask = session.step

        def step(*observation):
            nonlocal steps
            steps += 1
            sent = time.monotonic()
            reply = ask(*observation)
            now = time.monotonic()
            round_trips.append(1000 * (now - sent))
            observations.append(1000 * (now - station.observed_at))
            heard(reply, steps, round_trips[-1])
            return reply

        session.step = step
        stop = client.run(station, [instruction], max_steps, session, time_scale)["stop"]
        time.sleep(0.5)
    except (OSError, HTTPException, RuntimeError, ValueError, SystemExit) as problem:
        error = explain(root_cause(problem))
    return {
        "success": station.succeeded(),
        "stop": stop,
        "steps": steps,
        "seconds": round(station.data.time - began, 1),
        "round_trip_ms": timing(round_trips),
        "observation_to_reply_ms": timing(observations),
        "error": error,
    }
