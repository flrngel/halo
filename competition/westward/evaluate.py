"""Score a frozen D1 readout or its Halo residual on an entire split, with fresh inference per arm."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from choice import MODEL, WEIGHTS, features, load_adapter, predict, records, sha

DATA = "flrngel/westward-d1-r850-decisions"
HEAD = "flrngel/westward-d1-halo-r850"


def resolve(value, split=None):
    root = Path(value)
    if not root.is_dir():
        from huggingface_hub import snapshot_download  # noqa: PLC0415 - offline scoring needs no Hub client

        root = Path(
            snapshot_download(
                value,
                repo_type="dataset" if split else "model",
                token=False,
                allow_patterns=[f"features/{split}/*" if split else WEIGHTS],
            )
        )
    return root / "features" / split if split else root


def score(model, folder, seed):
    adapter = {} if model in ("base", MODEL) else load_adapter(resolve(model))
    inputs = list(features(folder))
    order = np.random.default_rng(seed).permutation(len(inputs))
    predictions = {}
    for i in order:
        names, hidden, state, p, pixels = inputs[i]
        posterior = predict(adapter, names, hidden, state, p)
        if not np.isfinite(posterior).all():
            raise ValueError("Non-finite prediction")
        predictions[int(i)] = (pixels, names[posterior.argmax()])
    # Open the references only after all choices have been made.
    labels = records(folder / "targets.jsonl")
    if not labels or len(labels) != len(predictions) or len({v[0] for v in predictions.values()}) != len(labels):
        raise ValueError("Empty, incomplete or duplicated evaluation split")
    mistakes = [i for i, row in enumerate(labels) if predictions[i][1] != row["label"]]
    n = len(labels)
    return {
        "seed": int(seed),
        "correct": n - len(mistakes),
        "total": n,
        "accuracy": (n - len(mistakes)) / n,
        "errors": mistakes,
        "predictionSHA256": hashlib.sha256(json.dumps(list(predictions.values())).encode()).hexdigest(),
    }


def evaluate(data, model, seed, split, paired):
    folder = resolve(data, split)
    if not paired:
        return score(model, folder, seed)
    if model in ("base", MODEL):
        raise ValueError("--paired requires an adapter")
    points = []
    for repeat in range(3):
        actual = seed + repeat
        points.append({"base": score(MODEL, folder, actual), "adapter": score(model, folder, actual)})
    return {
        "split": split,
        "baseModel": MODEL,
        "checkpoint": sha(resolve(model) / WEIGHTS),
        "data": {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()},
        "points": points,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.getenv("D1_DATA", DATA))
    parser.add_argument("--model", default=os.getenv("MODEL", HEAD))
    parser.add_argument("--seed", type=int, default=int(os.getenv("SEED", "8421")))
    parser.add_argument("--split", choices=["test", "validation", "train"], default="test")
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    sys.stdout.write(
        json.dumps(evaluate(args.data, args.model, args.seed, args.split, args.paired), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
