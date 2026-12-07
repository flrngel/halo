# Westward • Learning when to move again

Team lead: @flrngel. Post-training track `ft-hf`, partner `modal`. Public fork branch `codex/ft-hf-westward-v4`.

We trained a maneuver adapter for `LiquidAI/d1-2B-MLX-4bit` with Halo ClassificationTrainer on Modal H100. It adjusts the model's calibrated choice scores using a frozen camera-conditioned representation and onboard measurements. At a standstill with limited side visibility, a specialized readout weighs the visible road ahead. A shared planner and guard handle feasible paths and compulsory stops.

**Result** — Frozen D1 matched 25 of 28 reference choices. With the adapter it matched 27 of 28. Three paired passes over traffic seed 29443 reproduced that result. Two cautious departures improved. One junction approach remained incorrect. The scoring order changes on each pass. The examples are the same and had been inspected during development.

**Reproduce** — Run `run.command` from [submission.yaml](submission.yaml) in the Halo image. It verifies the small evaluation archive and scores both arms. For one arm set `MODEL` and `SEED` and run `finetune.eval_command`. The [recipe guide](westward/README.md) covers retraining, checks on the original images and separate full drives on Apple silicon.

**Reuse and limits** — Our simulator, local V4 prototype, V3 supervision and the frozen LiquidAI backbone predate the port. The Halo optimization, export and portable evaluator are new. Third-party perception and geodata are credited in the manifest and source notes. The single simulated commute is a development case. The project provides no evidence of real-world safety.

## Acknowledgment

Rules read and accepted by @flrngel, 2026-12-04.
