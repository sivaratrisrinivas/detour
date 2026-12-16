"""Code evaluators for Detour routes (one rule each, pass/fail plus a reason).

Each check reads a judged route and the reference numbers stored with the trip.
They are deliberately plain code, not an LLM judge: every rule here can be
checked exactly from the pixels.

Reference numbers per trip (from the dataset):
  share_any    main-road share of the plain shortest route
  share_best   main-road share of the best route for the asked preference
               (the weighted shortest path, which is also the baseline)
"""
from __future__ import annotations

CHOICE_GAP = 0.10     # a preference matters on a trip if its best route moves
                      # the main-road share by at least 10 points
FOLLOW_FRACTION = 0.5 # following = getting at least half of that possible move
TOO_LONG = 1.5        # a valid route more than 1.5x the shortest is "too long"


def is_choice_trip(pref: str, share_any: float, share_best: float) -> bool:
    """Does the asked preference change the best route on this trip at all?"""
    if pref == "quiet":
        return share_any - share_best >= CHOICE_GAP
    if pref == "main":
        return share_best - share_any >= CHOICE_GAP
    return False


def check_valid(verdict) -> tuple[bool, str]:
    return verdict.valid, verdict.reason


def check_followed(pref: str, valid: bool, share: float, share_any: float,
                   share_best: float) -> tuple[bool | None, str]:
    """None when the preference can't change anything on this trip."""
    if not is_choice_trip(pref, share_any, share_best):
        return None, "no_choice"
    if not valid:
        return False, "invalid_route"
    if pref == "quiet":
        target = share_any - FOLLOW_FRACTION * (share_any - share_best)
        ok = share <= target + 1e-9
    else:
        target = share_any + FOLLOW_FRACTION * (share_best - share_any)
        ok = share >= target - 1e-9
    ok = bool(ok)   # numpy floats make numpy bools, and `np.False_ is False` is False
    return ok, "followed" if ok else f"main_share {share:.2f} vs target {target:.2f}"


def check_length(valid: bool, ratio: float) -> tuple[bool | None, str]:
    if not valid:
        return None, "invalid_route"
    ok = ratio <= TOO_LONG + 1e-9
    return ok, "ok" if ok else f"ratio {ratio:.2f}"


def failure_kind(verdict, followed: bool | None, ratio: float) -> str:
    """One label per trip, first matching rule wins."""
    if not verdict.valid:
        return verdict.reason            # off_street, endpoint_missing, broken
    if followed is not None and not followed:
        return "ignored_request"
    if ratio > TOO_LONG + 1e-9:
        return "too_long"
    return "ok"
