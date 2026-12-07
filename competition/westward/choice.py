"""Reconstruct the tied D1 code logits, then apply the learned logit residual if present."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent / "simulator" / "drivers" / "local_vision"))
from maneuver_features import (  # noqa: E402
    RESTART,
    SCHEMA,
    WEIGHTS,
    activations,
    representation,
    restart_representation,
)

MODEL = "LiquidAI/d1-2B-MLX-4bit"
REVISION = "afeb4a3141bf4040cbc312d0ccc14eac719024c5"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def features(folder):
    with safe_open(folder / "features.safetensors", framework="np") as f:
        meta = f.metadata()
        if (meta["model"], meta["revision"]) != (MODEL, REVISION):
            raise ValueError("Wrong backbone")
        slots = f.get_tensor("slots")
        for x, hidden in zip(records(folder / "inputs.jsonl"), slots, strict=True):
            table = f.get_tensor("table." + x["table"])
            # FP16 final projection in the pinned D1 runtime. Compute in double
            # to avoid a platform-dependent half-precision accumulation order.
            logits = (table.astype(np.float64) @ hidden.astype(np.float64)).astype(np.float16)
            values = logits[x["forms"]].max(-1).astype(np.float64) / x["temperature"]
            exp = [math.exp(s - max(values)) for s in values]
            prior = np.array([e / sum(exp) for e in exp])
            yield tuple(x["actions"]), hidden, x["state"], prior, x["pixels"]


def load_adapter(path):
    with safe_open(path / WEIGHTS, framework="np") as f:
        meta = f.metadata()
        if (meta["model"], meta["revision"], meta["schema"]) != (MODEL, REVISION, SCHEMA):
            raise ValueError("Incompatible adapter")
        heads = {
            tuple(n): (f.get_tensor(f"centers.{i}"), f.get_tensor(f"weights.{i}"))
            for i, n in enumerate(json.loads(meta["choices"]))
        }
        heads["restart"] = f.get_tensor("restart.centers"), f.get_tensor("restart.weights")
    return heads


def predict(heads, names, hidden, state, prior):
    if names not in heads:
        return prior
    specialist = (
        names == RESTART
        and state["road"]["occludedSides"]
        and state["road"]["forwardStripSurface"]
        and abs(state["vehicle"]["speedMph"]) < 1.5
    )
    encode = restart_representation if specialist else representation
    centers, weights = heads["restart" if specialist else names]
    delta = activations(encode(hidden, state), centers) @ weights
    p = prior * np.exp(delta - delta.max())
    return p / p.sum()
