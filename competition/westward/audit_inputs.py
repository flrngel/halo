"""Verify split isolation, image identities, feature provenance and the original D1 decoder."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors import safe_open

from choice import features, records, sha


def audit(data, features_dir):
    counts, errors, images, footprints, seeds = {}, [], {}, {}, {}
    for split in ("train", "validation", "test"):
        root, folder = data / split, features_dir / split
        with safe_open(folder / "features.safetensors", framework="np") as f:
            m = f.metadata()
            if m["source"] != sha(root / "rows.jsonl") or m["split"] != split:
                raise ValueError("Source split or content hash mismatch")
        seeds[split] = sorted({r["seed"] for r in records(root / "evidence.jsonl")})
        fingerprints, thumbnails = set(), []
        for row, (names, _, state, p, pixels), target in zip(
            records(root / "rows.jsonl"), features(folder), records(folder / "targets.jsonl"), strict=True
        ):
            with Image.open(root / row["image"]) as source:
                rgb = source.convert("RGB")
                fp = hashlib.sha256(rgb.tobytes()).hexdigest()
                thumbnails.append(np.asarray(rgb.resize((32, 18)), dtype=np.float32))
            if (
                fp in fingerprints
                or pixels != fp
                or row["pixels"] != fp
                or state != row["state"]
                or target != dict(label=row["label"], target=[row["targetDistribution"][n] for n in names])
            ):
                raise ValueError("Duplicate, misaligned input or wrong target")
            fingerprints.add(fp)
            errors.append(float(np.max(abs(p - [row["teacherDistribution"][n] for n in names]))))
        counts[split] = len(fingerprints)
        images[split], footprints[split] = fingerprints, np.stack(thumbnails)
    if (
        max(errors) > 1e-6
        or set(seeds["train"]) & set(seeds["test"])
        or any(images[a] & images[b] for a, b in combinations(images, 2))
    ):
        raise ValueError("Decoder drift, duplicate pixels, or overlap of train and test seeds")
    nearest = min(
        float(np.mean(abs(footprints["train"] - x), axis=(1, 2, 3)).min()) for x in footprints["test"]
    )
    print(
        json.dumps(
            dict(
                rows=counts,
                seeds=seeds,
                duplicatePixels=0,
                maxProbabilityError=max(errors),
                minTrainTestThumbnailRGBMeanAbsoluteError255=nearest,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("features", type=Path)
    args = parser.parse_args()
    audit(args.data, args.features)
