"""Qualify an exported Halo head against R850 before pairing it with the local driving modules."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from choice import WEIGHTS, features, load_adapter, predict, sha
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

INTERVAL = "through-interval.safetensors"
ORIGINAL = "7aecb0ee5434c0c5f3887beb8556f543d8d09f8ff7dac0d37ea3d5373dc6678c"


def identity(path, exclude=None):
    digest = hashlib.sha256()
    for item in sorted(path.glob("*.safetensors")):
        if item.name != exclude:
            digest.update(bytes.fromhex(sha(item)))
    return digest.hexdigest()


def compare(original, trained, data):
    local, new = map(load_adapter, (original, trained))
    if local.keys() != new.keys():
        raise ValueError("Different decision menus")
    for key, (center, weight) in local.items():
        other, adapted = new[key]
        if not np.array_equal(center, other) or weight.shape != adapted.shape:
            raise ValueError("Different centers or action counts")
        np.testing.assert_allclose(weight, adapted, atol=0.001, rtol=0)
    result = {}
    for split in ("train", "validation", "test"):
        errors = []
        for row in features(data / "features" / split):
            a, b = [predict(h, *row[:4]) for h in (local, new)]
            if a.argmax() != b.argmax() or not np.isfinite(b).all():
                raise ValueError(f"Changed decision on {split}")
            errors.append(float(np.abs(a - b).max()))
        if max(errors) > 1e-4:
            raise ValueError(f"Probability drift on {split}")
        result[split] = {"choicesMatched": len(errors), "maxProbabilityError": max(errors)}
    return result


def attach(item, out, old_base, new_base):
    with safe_open(item, framework="numpy") as src:
        metadata = src.metadata()
    if metadata["base"] != old_base:
        raise ValueError(f"Unverified reference for {item.name}")
    metadata["base"] = new_base
    arrays = load_file(item)
    save_file(arrays, out / item.name, metadata=metadata)
    loaded = load_file(out / item.name)
    for name, values in arrays.items():
        np.testing.assert_array_equal(values, loaded[name])


def assemble(original, trained, data, output):
    if identity(original) != ORIGINAL or output.exists():
        raise ValueError("Expected the audited local R850 and an unused destination")
    receipt = json.loads((trained / "training.json").read_text())
    head = sha(trained / WEIGHTS)
    if (
        receipt["sha256"] != head
        or receipt["reloadMatches"] != 121
        or receipt["trainer"] != "halo.trainers.reward.classification"
        or not receipt["backboneFrozen"]
    ):
        raise ValueError("Incomplete Halo receipt")
    check = compare(original, trained, data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "driver"
        stage.mkdir()
        shutil.copyfile(trained / WEIGHTS, stage / WEIGHTS)
        for item in sorted(original.glob("*.safetensors")):
            if item.name not in (WEIGHTS, INTERVAL):
                attach(item, stage, sha(original / WEIGHTS), head)
        attach(original / INTERVAL, stage, identity(original, INTERVAL), identity(stage))
        record = {
            "original": ORIGINAL,
            "export": identity(stage),
            "haloHead": head,
            "choices": check,
            "unchangedAuxiliaryTensors": True,
            "auxiliaryModules": len(list(stage.glob("*.safetensors"))) - 1,
        }
        (stage / "assembly.json").write_text(json.dumps(record, indent=2) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "trained", "data", "output"):
        p.add_argument(key, type=Path)
    assemble(**vars(p.parse_args()))
