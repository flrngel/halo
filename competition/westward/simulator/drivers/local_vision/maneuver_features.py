"""Portable features shared between Halo training and the Mac driver."""
import math

import numpy as np

WEIGHTS = "maneuver-head.safetensors"
SCHEMA = "westward.d1-maneuver-head.v1"
RESTART = ("yield", "creep")


def representation(hidden, state):
    """Combine the image-conditioned D1 representation with continuous onboard measurements."""
    proximity = [0.0, 0.0]
    for actor in state["nearbyRoadUsers"]:
        kind = actor["kind"]
        if kind == "surface":
            continue
        vulnerable = kind in ("pedestrian", "bicycle", "rider (bicycle or motorcycle)")
        x, z = actor["rightForwardM"]
        score = math.exp(-0.5 * ((x / 3) ** 2 + (z / 6) ** 2))
        proximity[vulnerable] = max(proximity[vulnerable], score)
    # Different length scales for the unit answer embedding, speed, vehicle
    # proximity, vulnerable-user proximity and the observed crossing.
    vector = np.asarray(hidden, dtype=np.float64)
    return np.r_[vector / (np.linalg.norm(vector) * 0.065),
                 state["vehicle"]["speedMph"] / 5, 1.5 * proximity[0], 5 * proximity[1],
                 2 * float(state["road"]["visibleCrosswalk"])]


def restart_representation(hidden, state):
    """Compare the swept strip separately from the appearance of a clipped side view."""
    road = state["road"]
    strip = road["forwardStripSurface"][0]
    proposal = state["feasiblePaths"]["creep"]
    stop = road["plannedStopLineAheadM"]
    gap = state["temporal"]["frontGapM"]
    # A longer visual length scale transfers short, clear restart examples
    # across changes of background. Keep traffic and crossing cues local.
    x = representation(hidden, state)
    x[:-4] *= 0.065 / 0.18
    return np.r_[x, 3 * strip["occludedFraction"], 2 * (1 - strip["livePavementFraction"]),
                 2 * (1 - strip["evidenceWeight"]), proposal["inThreeSecondsM"][1] / 3,
                 3 * max(0, 1 - gap / 10) if gap is not None else 0,
                 3 * max(0, 1 - stop / 15) if stop is not None else 0,
                 3 * float(road["signalForOurApproach"] in ("amber", "red"))]


def activations(x, centers):
    return np.exp(-0.5 * np.sum((centers - x) ** 2, axis=1))
