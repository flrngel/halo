"""One short GPU allocation, one Halo fit, then fresh paired measurements of the exported model."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HERE = Path(__file__).resolve().parent
ROOT = Path("/opt/contest")
app = modal.App("westward-d1-r850-halo")
if modal.is_local():
    # No model or service secrets. Only the public trainer code, the recipe
    # and the small feature splits are needed on the GPU worker.
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .add_local_dir(HERE.parents[1] / "halo", str(ROOT / "halo"), ignore=["**/__pycache__/**"])
    )
    for name in (
        "recipe.yaml",
        "train.py",
        "choice.py",
        "evaluate.py",
        "package_eval.py",
        "simulator/drivers/local_vision/maneuver_features.py",
    ):
        image = image.add_local_file(HERE / name, str(ROOT / "competition/westward" / name))
    image = image.add_local_dir(Path(os.environ["D1_FEATURES"]), "/data/features", ignore=["**/.*"])
else:
    image = None


@app.function(image=image, gpu="H100", retries=0, timeout=180, max_containers=1, scaledown_window=2)
def run():
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        WANDB_DISABLED="true",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
    )
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        out = folder / "adapter"

        def invoke(*args):
            start = time.monotonic()
            result = subprocess.run(
                [sys.executable, *args], cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True, check=True
            )
            return result.stdout.strip().splitlines()[-1], time.monotonic() - start

        message, train_time = invoke("competition/westward/train.py", out, "--data", "/data")
        sys.stdout.write(message + "\n")
        sys.stdout.flush()
        receipt = json.loads(message)
        if "H100" not in receipt["device"] or receipt["reloadMatches"] != receipt["rows"]:
            raise ValueError("Unexpected hardware or reload regression")
        program = folder / "evaluate.pyz"
        digest, _ = invoke("competition/westward/package_eval.py", program)
        timing = {}
        for split in ("validation", "test"):
            measured, timing[split] = invoke(program, "--model", out, "--data", "/data", "--paired", "--split", split)
            report = json.loads(measured)
            if receipt["sha256"] != report["checkpoint"]:
                raise ValueError("Different adapter scored")
            (out / f"{split}.json").write_text(json.dumps(report, indent=2) + "\n")
        hardware = {
            "image": IMAGE,
            "device": receipt["device"],
            "trainingProcessSeconds": train_time,
            "scorerSHA256": digest,
            "evaluationProcessSeconds": timing,
        }
        (out / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n")
        return {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}


@app.local_entrypoint()
def main(output: str):
    folder = Path(output)
    if folder.exists():
        raise FileExistsError(folder)
    result = run.remote()
    folder.mkdir(parents=True)
    for name, content in result.items():
        (folder / name).write_bytes(content)
    sys.stdout.write((folder / "hardware.json").read_text())
