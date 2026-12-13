"""Build the public frozen D1 feature splits on the same Apple runtime used to drive."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_vlm import load
from mlx_vlm.models.d1_lfm3_vl.prompt import readout_table
from safetensors.numpy import save_file
from supervision import supervision

ROOT = Path(__file__).resolve().parent / "simulator"
sys.path[:0] = [str(ROOT), str(ROOT / "training/d1")]
from drivers.local_vision.memory_pressure import require_headroom  # noqa: E402
from local_fit import MODEL, REVISION, capture, infer, rows  # noqa: E402


def extract(data, output, split):
    require_headroom()
    mx.set_memory_limit(4 * 1024**3)
    mx.set_cache_limit(96 * 1024**2)
    source = snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.safetensors", "*.json", "*.jinja"])
    model = load(source)[0]
    prefix = json.loads((data / "manifest.json").read_text())["splits"][split]["originalRows"]
    records = rows(data, split)
    slots, tables, features, inputs, labels = [], {}, {}, [], []
    with capture(model.engine) as observed:
        for i, row in enumerate(records):
            if i % 10 == 0:
                require_headroom()
            answer = infer(model, data / split, row)
            if answer["choice"] != row["teacher"]:
                raise ValueError(f"Backbone decision changed at sample {i}")
            slots.append(observed["hidden"])
            (question,) = model.engine.named(row["query"]).values()
            tokens, forms, _ = readout_table(model.engine.tokenizer, question)
            temperature = model.engine.calibration.temperature(question) if model.engine.calibration else 1.0
            if tokens not in tables:
                tables[tokens] = str(len(tables))
                values = model.language_model.model.embed_tokens(mx.array(tokens))
                features["table." + tables[tokens]] = np.asarray(values, np.float16)
            names = list(question.criteria)
            inputs.append(
                {
                    "pixels": row["pixels"],
                    "state": row["state"],
                    "actions": names,
                    "table": tables[tokens],
                    "forms": forms.tolist(),
                    "temperature": temperature,
                }
            )
            labels.append(supervision(row, names, split, i, prefix))
    features["slots"] = np.stack(slots).astype(np.float16)
    output.mkdir(parents=True, exist_ok=False)
    meta = {
        "model": MODEL,
        "revision": REVISION,
        "split": split,
        "source": hashlib.sha256((data / split / "rows.jsonl").read_bytes()).hexdigest(),
    }
    save_file(features, output / "features.safetensors", metadata=meta)
    for name, contents in (("inputs", inputs), ("targets", labels)):
        (output / f"{name}.jsonl").write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in contents))
    sys.stdout.write(f"{split} {len(inputs)} {meta['source']}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("split", choices=["train", "validation", "test"])
    args = parser.parse_args()
    extract(args.dataset, args.output, args.split)
