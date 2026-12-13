# Westward · Teaching D1 when to leave a queue

Team lead: @flrngel

Track `ft-hf` · Partner `modal` · Public fork branch `flrngel/halo` → `codex/ft-hf-westward-r850`

[Full drive on GitHub](../README.md#westward) · [YouTube film](https://youtu.be/ELs-PaCkbrw) · [X clip](https://x.com/flrngel/status/2132230535623921693) · [Explore the camera decisions](https://huggingface.co/spaces/flrngel/westward) · [Model](https://huggingface.co/flrngel/westward-d1-halo-r850) · [Dataset](https://huggingface.co/datasets/flrngel/westward-d1-r850-decisions)

A car can wait too long when creeping forward would reveal the road. We added a maneuver adapter to `LiquidAI/d1-2B-MLX-4bit`. It adjusts the scores of available actions from the camera-conditioned D1 answer slot and onboard observations. Halo ClassificationTrainer optimized the adapter on a Modal H100. The D1 backbone stayed frozen. Mandatory yields still take precedence.

**The adapter matched 57 of 58 reviewed decisions, up from 55.** Both corrections were cautious restarts. The remaining error was an early yield on a junction approach. The [test](westward/results/test.json) used a separate traffic seed previously inspected during development. Each of three scoring orders produced the same result. [Validation](westward/results/validation.json) improved from 23 to 27 of 27. The Mac [reload drive](westward/results/local-reload.json) checked integration for 55 simulated seconds. The complete trip in the [writeup](https://huggingface.co/spaces/flrngel/westward) used the earlier local driver. These results establish neither a faster trip nor real-world safety.

Run from the checkout root in the pinned Halo image.

```sh
python competition/westward/evaluate.py --paired
```

The [manifest](submission.yaml) also pins a portable scorer that runs on the unmodified Halo base. The [recipe](westward/README.md) explains the frozen features, targets and evaluation. We reused our simulator, reviewed examples, local R850 decision design and driving modules. This submission adds the Halo training implementation, exported checkpoint and reproducible paired evaluation.

## Acknowledgment

Rules read and accepted by @flrngel, 2026-12-04.
