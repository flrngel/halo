# Westward • D1 post-training with Halo

Westward tests one choice in simulated traffic. Once a car has stopped, can it depart when the camera shows a clear path without learning to move through pedestrians? The action set is restricted to paths proposed by a shared planner. A guard can still require a stop.

## What gets trained

A frozen [D1-2B MLX 4-bit](https://huggingface.co/LiquidAI/d1-2B-MLX-4bit) produces a camera-conditioned answer slot. `extract.py` saves that vector and only the rows of the tied token embedding needed for the multiple-choice readout. `choice.py` reprojects those rows, takes the strongest spelling per action and applies D1's calibration. Both the baseline and the adapter start with these probabilities. Predictions, labels and evaluation outcomes are absent from the input files.

For each action menu with a correction in training, we fit a matrix of coefficients W. K is a Gaussian similarity matrix over the normalized D1 representation and continuous camera and vehicle cues. The logits become `log(p_D1) + K W`. We minimize summed cross-entropy to soft targets plus `0.02 trace(Wᵀ K W)`. Menus with no correction retain the base policy. A second yield/creep fit gives more weight to strip visibility, nearby traffic and signals when side views are occluded and speed is below 1.5 mph. Its centers are computed from training inputs only.

`train.py` subclasses Halo's ClassificationTrainer. Its distributed dataset loader, training loop, gradient calculation, optimizer invocation and early-stop callback run one full batch per step. The custom optimizer feeds the per-menu gradients to SciPy's reverse-communication L-BFGS-B routine. Each search stops separately. The recipe requires the competition image with SciPy 1.17.1 and one process. The adapter stores 167 learned scalar coefficients and fixed feature centers. No initial adapter or checkpoint from an earlier fit is passed in.

## Reproduce on the Halo image

Run from the root of the competition checkout. Use a fresh output directory. `DATA` can also be the absolute path of a downloaded dataset containing `features/`. Download the model and data once for offline evaluation, or use the Hub identifiers after publication.

```bash
W=competition/westward
DATA=flrngel/westward-d1-decisions
OUT=$(mktemp -d)/adapter
PYTHONPATH=. python "$W/train.py" "$OUT" --data "$DATA"
python "$W/evaluate.py" --data "$DATA" --model "$OUT" --paired
python "$W/evaluate.py" --data "$DATA" --model LiquidAI/d1-2B-MLX-4bit --seed 8421
python "$W/evaluate.py" --data "$DATA" --model "$OUT" --seed 8421
```

`MODEL` and `SEED` set the defaults for the single-model scorer. `--paired` reloads each side independently in three orders. It includes every observation in each pass. The order changes, the examples do not. Predictions are completed before opening the reference labels. This measures exact maneuver agreement conditional on the frozen D1 activation. The small NumPy scorer runs on the host CPU in the GPU job. It measures neither accelerator throughput nor driving success.

`python competition/westward/package_eval.py /tmp/evaluate.pyz` bundles the three readable scoring sources with fixed ZIP timestamps. The manifest uses that digest-checked archive so even the original upstream checkout can run the same evaluator with no installation. Use `D1_SCORER`, `D1_DATA` and `MODEL` for offline paths to the archive, dataset root and adapter directory. The paired command evaluates both models on either checkout.

To run the same economical Modal job from an authenticated development machine with the Modal CLI, set `D1_FEATURES` to the absolute path of the dataset's `features` directory, then run `modal run competition/westward/modal_job.py --output /tmp/westward-new`. One H100, a single invocation and no retries. The model weights for the frozen backbone stay on the Mac.

## Rebuild the backbone features on Apple silicon

Use Python 3.12 and mlx-vlm 0.8.1. The first run needs the public model download. Set `DATA` to an absolute local dataset path. Rebuilding checks the image digest and the original choice for every row.

```bash
FRESH=$(mktemp -d)
for split in train validation test; do
  uv run --python 3.12 --with mlx-vlm==0.8.1 --with 'pillow>=11' python competition/westward/extract.py "$DATA/raw" "$FRESH/$split" "$split"
done
uv run --python 3.12 --with safetensors --with numpy --with pillow python competition/westward/audit_inputs.py "$DATA/raw" "$FRESH"
```

## Drive from Burnside Bridge

The full-drive experiment is separate and takes hours on the Mac. Use an Apple silicon Mac with Chrome, uv, Node 22.12 or newer, FFmpeg and ffprobe. The simulator snapshot and credits are in [simulator/SOURCE.md](simulator/SOURCE.md). Set `ADAPTER` to the directory containing the downloaded `maneuver-head.safetensors`. These commands generate two new recordings. They preserve the decision logs and every camera exposure, so allow several GB of free space.

```bash
cd competition/westward/simulator
npm ci
RUN=$(mktemp -d)
node scripts/nike-commute/record.mjs "$RUN/base/drive.mp4" --seed 61583
node scripts/nike-commute/record.mjs "$RUN/trained/drive.mp4" --seed 61583 --checkpoint "$ADAPTER"
python3 training/d1/compare_commute.py "$RUN/base/drive.mp4" "$RUN/trained/drive.mp4"
```

Compare camera hashes, model imagery, observations, questions and instrumentation through the first different action. The simulated traffic can react differently afterwards. Compare common-time progress as well as the final distance. Success requires the correct approach within 10 m of the Nike entrance. The entry speed can be nonzero. The harness stops a run after less than 2 m of progress over 90 s or after the episode time limit.

The car uses camera reconstruction, onboard readings, navigation and a planner. Steering and braking are automated by the shared controller. The operator view and recorded simulator contacts, actor identities, outcomes and route progress are evaluation channels. This system depends on simulated navigation and a curated city. It is a simulator research prototype with no real-world driving validation.

## Measured result

| Simulator 0.13.148, seed 61583 | Frozen D1 | Halo V4 |
| --- | ---: | ---: |
| Distance in the common 2,381 seconds | 9,352.425 m | 9,503.167 m |
| Distance at termination | 9,352.425 m | 14,427.712 m |
| Final event | Stalled | Reached Nike entrance |
| Control intervals | 11,905 | 17,074 |
| Guard holds | 3,259 | 4,432 |
| Contacts, people hit, red crossings, off-road seconds | All zero | All zero |

The first differing maneuver was at 56.6 s in observation 284, when stock D1 selected proceed and the adapter selected creep. In the baseline's final 90 seconds the guard required 445 of 450 decisions. The subsequent traffic states were not identical. The car with the adapter entered the destination radius at 14.2 mph after 3,414.783 simulated seconds. These are new runs from frame zero. The earlier local V4 drive is not counted here.

See the [comparison](results/comparison.json), [drive hashes, exposure counts and distance traces](results/drive-proof.json), [training receipt](results/training.json), [independent scoring passes](results/test.json), [feature audit](results/inputs.json) and [platform costs](results/app-cost.json). The drive recorder stores a SHA-256 over the concatenated binary shard digests. For this one-file adapter, hash the binary SHA-256 of the weights once more to obtain the recorded policy revision. The comparison checks every exposure against its recorded camera file and verifies the applied controls. It does not validate the truth of every reconstructed object.
