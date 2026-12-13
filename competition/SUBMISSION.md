# Westward · Teaching D1 when to leave a queue

Team lead: @flrngel. Track `ft-hf`, partner `modal`. Planned public fork branch `codex/ft-hf-westward-r850`.

We fit a maneuver adapter for `LiquidAI/d1-2B-MLX-4bit`. It uses camera-conditioned answer slots and onboard observations to distinguish a cautious restart from a necessary wait. Halo ClassificationTrainer learns the residual while D1 stays frozen. The underlying simulator, reviewed examples and local R850 driver predate this port.

The diagnostic compares both arms on the same previously inspected traffic cases. Scoring order varies while the examples remain fixed. The current private draft includes the CPU recipe check and image audit. The Modal measurement is pending. The reference drive is a separate local experiment.

Use `run.command` from [the manifest](submission.yaml) for paired scoring or `finetune.eval_command` with MODEL and SEED for a single arm. The [recipe](westward/README.md) includes training and feature extraction. Results apply only to this simulated setting.

## Acknowledgment

Rules read and accepted by @flrngel, 2026-12-04.
