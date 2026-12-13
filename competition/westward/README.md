# Westward · When should D1 move again?

Team lead: @flrngel

A car waiting at a blind corner can crawl forward to see more. The same motion behind a stopped vehicle can remove the last safe stopping margin. We fit a small residual on the answer slot of `LiquidAI/d1-2B-MLX-4bit` to separate those cases. The simulator checks feasible paths before D1 chooses. A single available yield is mandatory. The model never sees evaluator geometry, traffic seeds or future outcomes.

## What is trained

The 4-bit D1 backbone is frozen at `afeb4a3141bf4040cbc312d0ccc14eac719024c5`. For each camera sheet and prompt, `extract.py` records the answer activation and the rows of D1's tied embeddings needed to reproduce its prior. The scorer recomputes the prior before adding the residual. Training adjusts 265 coefficients in six kernels from zero. The representation uses the D1 slot, speed, visual clearance and crossing cues. One kernel handles restarts where the forward strip is partially occluded. A full batch of 121 observations minimizes cross-entropy plus a kernel penalty of 0.02. Halo ClassificationTrainer supplies gradients to a separate L-BFGS-B solver per kernel. The CPU preflight uses the same objective and optimizer without Halo.

The first 72 training rows and the reviewed corrections retain their original target distributions. In the extension, 48 demonstrated choices that already agreed with D1 receive one-hot targets. No evaluation target is changed. This follows the context-100 recipe selected on 27 validation cases. Training seeds are 8421 and 17389. Validation holds out road sections. The 58 test examples use 29443 and have been inspected previously. This diagnostic measures agreement with curated choices on the same route. Repeating it in three orders does not produce three independent drives.

## Score or fit

Use the pinned Halo Hopper 1.3.0 image from the repository root. Set DATA to the root of the downloaded dataset and OUT to an unused directory outside the repository. The portable evaluator needs NumPy and safetensors. Without local paths it uses the public Hub names in `evaluate.py` once published.

```sh
W=competition/westward
PYTHONPATH=. python "$W/train.py" "$OUT" --data "$DATA"
python "$W/evaluate.py" --data "$DATA" --model LiquidAI/d1-2B-MLX-4bit --seed 8421
python "$W/evaluate.py" --data "$DATA" --model "$OUT" --seed 8421
python "$W/evaluate.py" --data "$DATA" --model "$OUT" --paired
```

The Modal entry point accepts an existing feature directory. It uses one H100 container with no retries. The frozen model stays local. The worker mounts the trainer source, readout and three splits. The optimizer reads only train. After convergence the worker reloads the saved head, checks the training predictions and scores both arms separately on validation and test.

```sh
D1_FEATURES="$DATA/features" modal run competition/westward/modal_job.py --output "$OUT"
```

The archive created by `package_eval.py` contains the same evaluator and the two modules it imports. The manifest verifies the archive digest at startup. For local scoring, set D1_SCORER to the archive path, D1_DATA to the dataset root and MODEL to the adapter directory. No training job is launched by the scoring command.

## Rebuild features

Use Python 3.12, mlx-vlm 0.8.1, NumPy, SciPy, Pillow and safetensors on Apple silicon. FRESH must be a new path. The image audit checks RGB digests across splits, model revision, targets, feature provenance, seeds and decoded probability agreement. A minimum thumbnail difference is included for review. It cannot rule out all visual similarity on a shared route.

```sh
for split in train validation test; do
  python "$W/extract.py" "$DATA/raw" "$FRESH/$split" "$split"
done
python "$W/audit_inputs.py" "$DATA/raw" "$FRESH"
```

## Separate driving demonstration

The [reference trip](results/local-r850.json) used the earlier local head and 13 learned driving modules. It reached Nike after 2,245.967 simulated seconds over 14,428.347 m. It missed the 1,800 s target. The recorder checked all 9,000 previous controls when continuing past the deadline. This was a development seed. The video illustrates the system and cannot establish a new Halo lap time. The offline range classifier tested later is excluded.

To test a newly trained head in the simulator, use `assemble_driver.py ORIGINAL OUT DATA DRIVER` with the audited local R850 checkpoint, the Halo training output, the full dataset and a new directory. It verifies the parent policy, identical centers, near-equal coefficients and posterior agreement on all 206 examples before exporting the unchanged controller arrays with new parent digests. It preserves the original weights. Qualification alone does not establish that a new closed-loop trajectory will match. For a new run, install the dependencies under [simulator](simulator/SOURCE.md), start Vite there, then from that directory use the recorder with absolute paths and an Apple silicon camera environment.

```sh
python scripts/nike-commute/record-session.py "$MOVIE" --url "$URL" --seed 61583 --episode-limit-seconds 3600 --complete-episode --decision-input-schema road --checkpoint "$DRIVER" --worker-python "$(command -v python)"
python training/d1/nike_goal.py "$MOVIE" "$DRIVER" "$REPORT"
```

The commute requires Chrome, FFmpeg, Node, the simulator camera packages and the pinned MLX backbone. A late arrival fails the time check. The head diagnostic is independent of those tools.
