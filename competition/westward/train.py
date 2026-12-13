"""Fit a kernel residual to the frozen D1 answer slot with Halo ClassificationTrainer."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from choice import (
    MODEL,
    RESTART,
    REVISION,
    SCHEMA,
    WEIGHTS,
    activations,
    features,
    load_adapter,
    predict,
    records,
    representation,
    restart_representation,
    sha,
)
from datasets import Dataset
from safetensors.numpy import save_file
from scipy.optimize import _lbfgsb
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel, TrainerCallback, set_seed


class Menu(nn.Module):
    """One independent group of alternatives, with a shared full-batch kernel."""

    def __init__(self, data, indices, restart):
        super().__init__()
        encode = restart_representation if restart else representation
        centers = np.stack([encode(data[i][1], data[i][2]) for i in indices])
        kernel = np.stack([activations(x, centers) for x in centers])
        self.centers = centers.astype(np.float32)
        self.register_buffer("gram", torch.from_numpy(kernel))
        self.register_buffer("indices", torch.tensor(indices))
        self.register_buffer("prior", torch.from_numpy(np.log(np.stack([data[i][3] for i in indices]))))
        self.weight = nn.Parameter(torch.zeros_like(self.prior))

    def forward(self, targets):
        target = targets.index_select(0, self.indices)[:, : self.prior.size(1)]
        residual = self.gram @ self.weight
        ce = -(target * (self.prior + residual).log_softmax(-1)).sum()
        return ce + 0.02 * (self.weight * residual).sum()


class Adapter(PreTrainedModel):
    def __init__(self, data, targets):
        super().__init__(PretrainedConfig(num_labels=max(len(r[0]) for r in data)))
        groups = {}
        for i, ((names, _, _, _prior, _), y) in enumerate(zip(data, targets, strict=True)):
            if (
                len(y["target"]) != len(names)
                or min(y["target"]) < 0
                or abs(sum(y["target"]) - 1) > 1e-6
                or y["label"] != names[np.argmax(y["target"])]
            ):
                raise ValueError("Invalid soft target")
            groups.setdefault(names, []).append(i)
        self.names = [
            n for n, ids in groups.items() if any(n[np.argmax(data[i][3])] != targets[i]["label"] for i in ids)
        ]
        if RESTART not in self.names:
            raise ValueError("Expected training examples for the restart action")
        self.menus = nn.ModuleList(
            [Menu(data, groups[n], False) for n in self.names] + [Menu(data, groups[RESTART], True)]
        )
        self.count = len(data)

    def forward(self, input_ids, labels):
        order = input_ids.flatten().argsort()
        if len(order) != self.count:
            raise ValueError("The kernel requires one complete batch")
        targets = labels.index_select(0, order)
        return torch.stack([m(targets) for m in self.menus])

    def export(self, path):
        arrays = {}
        for i, block in enumerate(self.menus):
            suffix = f".{i}" if i < len(self.names) else ""
            prefix = "" if suffix else "restart."
            arrays[prefix + "centers" + suffix] = block.centers
            arrays[prefix + "weights" + suffix] = block.weight.detach().float().cpu().numpy()
        save_file(
            arrays,
            path / WEIGHTS,
            metadata={"schema": SCHEMA, "model": MODEL, "revision": REVISION, "choices": json.dumps(self.names)},
        )


class Search:
    """Reverse-communication L-BFGS-B. Each new gradient comes from a Halo training step."""

    def __init__(self, n, tight=False):
        self.tight = tight
        self.x = np.zeros(n)
        self.bounds = np.zeros(n), np.zeros(n), np.zeros(n, dtype=np.int32)
        history = 10
        self.work = np.zeros((2 * history + 5) * n + 11 * history**2 + 8 * history)
        self.task, self.line, self.flags, self.state, self.iwork = (
            np.zeros(k, dtype=np.int32) for k in (2, 2, 4, 44, 3 * n)
        )
        self.scratch = np.zeros(29)
        self.done = False
        self.evaluations = 0
        self.move(0.0, np.zeros(n))

    def move(self, loss, grad):
        while True:
            _lbfgsb.setulb(
                10,
                self.x,
                *self.bounds,
                loss,
                grad,
                1000.0 if self.tight else 1e7,
                1e-08 if self.tight else 1e-5,
                self.work,
                self.iwork,
                self.task,
                self.flags,
                self.state,
                self.scratch,
                20,
                self.line,
            )
            status = self.task[0]
            if status == 3:  # FG request
                return
            if status == 4:  # convergence
                self.done = True
                return
            if status != 1:  # new accepted iterate
                raise RuntimeError(f"L-BFGS-B failed {self.task.tolist()}")


class MenuOptimizer(torch.optim.Optimizer):
    def __init__(self, model):
        super().__init__([m.weight for m in model.menus], {"lr": 1.0})
        self.solvers = [
            Search(m.weight.numel(), names == ("yield", "proceed"))
            for m, names in zip(model.menus, [*model.names, None], strict=True)
        ]
        self.initial = self.losses = None

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("The trainer supplies each complete gradient")
        current = self.losses.cpu().tolist()
        if self.initial is None:
            self.initial = current
        for p, solver, value in zip(self.param_groups[0]["params"], self.solvers, current, strict=True):
            if solver.done:
                continue
            gradient = p.grad.detach().cpu().flatten().numpy().copy()
            if not math.isfinite(value) or not np.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite kernel update")
            solver.evaluations += 1
            solver.move(value, gradient)
            p.copy_(torch.from_numpy(solver.x).view_as(p))


def fit(folder, output, seed, cpu=False):
    # Keep CPU preflight independent of the Halo GPU image.
    from halo.configs.classification import ClassificationConfig  # noqa: PLC0415
    from halo.distributed.parallelism_config import ParallelismConfig  # noqa: PLC0415
    from halo.trainers.reward.classification import ClassificationTrainer  # noqa: PLC0415

    config_values = yaml.safe_load(Path(__file__).with_name("recipe.yaml").read_text())
    if seed is not None:
        config_values["seed"] = seed
    seed = config_values["seed"]
    set_seed(seed)
    start = time.monotonic()
    data = list(features(folder))
    targets = records(folder / "targets.jsonl")
    if folder.name != "train" or len(data) != 121 or len({x[-1] for x in data}) != len(data):
        raise ValueError("Provide the 121 unique training rows")
    output.mkdir(parents=True, exist_ok=False)
    model = Adapter(data, targets)
    model.to("cpu" if cpu else "cuda")
    optimizer = MenuOptimizer(model)

    class StopOnConvergence(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if all(s.done for s in optimizer.solvers):
                control.should_training_stop = True
            return control

    class SlotTrainer(ClassificationTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            losses = model(input_ids=inputs["input_ids"], labels=inputs["labels"])
            optimizer.losses = losses.detach()
            total = losses.sum()
            return (total, {"losses": losses}) if return_outputs else total

    def collate(batch):
        return {
            "input_ids": torch.tensor([r["input_ids"] for r in batch]),
            "labels": torch.tensor([r["labels"] for r in batch], dtype=torch.float64),
        }

    width = model.config.num_labels
    dataset = Dataset.from_list(
        [{"input_ids": [i], "labels": y["target"] + [0.0] * (width - len(y["target"]))} for i, y in enumerate(targets)]
    )
    config = ClassificationConfig(output_dir=str(output / "trainer"), use_cpu=cpu, **config_values)
    trainer = SlotTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        data_collator=collate,
        is_binary=False,
        parallelism_config=ParallelismConfig(),
        optimizers=(optimizer, None),
        callbacks=[StopOnConvergence()],
    )
    trainer.model_accepts_loss_kwargs = False
    result = trainer.train()
    after = optimizer.losses.cpu().tolist()
    if not (
        math.isfinite(result.training_loss)
        and all(s.done for s in optimizer.solvers)
        and all(a < b for a, b in zip(after, optimizer.initial, strict=True))
    ):
        raise RuntimeError("All independent losses must decrease and converge")
    model.export(output)
    adapter = load_adapter(output)
    reload_matches = sum(
        names[np.argmax(predict(adapter, names, h, state, p))] == y["label"]
        for (names, h, state, p, _), y in zip(data, targets, strict=True)
    )
    receipt = {
        "baseModel": MODEL,
        "revision": REVISION,
        "seed": seed,
        "backboneFrozen": True,
        "rows": len(data),
        "trainer": ClassificationTrainer.__module__,
        "optimizer": type(optimizer).__name__,
        "device": "cpu" if cpu else torch.cuda.get_device_name(),
        "steps": result.global_step,
        "evaluations": [s.evaluations for s in optimizer.solvers],
        "initial": optimizer.initial,
        "final": after,
        "trainableParameters": sum(p.numel() for p in model.parameters()),
        "reloadMatches": reload_matches,
        "trainingFiles": {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()},
        "sha256": sha(output / WEIGHTS),
        "seconds": time.monotonic() - start,
    }
    (output / "training.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps(receipt) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Local dataset root or Hugging Face dataset ID")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    from evaluate import DATA, resolve

    fit(resolve(args.data or DATA, "train"), args.output, args.seed, args.cpu)
