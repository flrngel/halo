# Westward

**Burnside Bridge → Nike HQ** · Full drive · 8.97 mi · 37:26 in simulation · 4:43 at 8×

https://github.com/user-attachments/assets/b04b7b24-fac5-4230-b585-32fa33f94528

[**Play the original MP4**](https://flrngel-westward.static.hf.space/drive.mp4) · [Drive log](competition/westward/results/local-r850.json) · [YouTube film](https://youtu.be/ELs-PaCkbrw) · [37-second clip on X](https://x.com/flrngel/status/2132230535623921693)

Our local D1 driver, R850, reached the Nike entrance in Beaverton with **zero contacts and zero red-light crossings**. The video runs continuously from the bridge to the Nike entrance, including every stop. Watch the estimated road beside the operator’s reference view.

[**Run the Westward simulator**](https://github.com/flrngel/westward#run-locally) · [What D1 chose on the drive](https://github.com/flrngel/westward/blob/main/docs/r850.md) · [R850 source snapshot](https://github.com/flrngel/westward/tree/r850)

## When should a stopped car move again?

After that drive, we trained a small decision head for LiquidAI D1 with Halo on a Modal H100. It corrected two of three mistakes in 58 reviewed traffic scenes. Both times, the car could have crept forward to see more. We tested the exported head in a [separate 55-second drive](competition/westward/results/local-reload.json).

[**Explore the decisions**](https://huggingface.co/spaces/flrngel/westward) · [Model](https://huggingface.co/flrngel/westward-d1-halo-r850) · [Dataset](https://huggingface.co/datasets/flrngel/westward-d1-r850-decisions) · [Training recipe](competition/westward/README.md)

<details>
<summary>Watch the Halo experiment and brake comparison on YouTube</summary>

[![Westward film. A camera view of traffic approaching the Portland sign on Burnside Bridge. Play the 5 minute 50 second video on YouTube.](competition/westward/media/portland.jpg)](https://youtu.be/ELs-PaCkbrw)

| In the 5:50 film | What to look for |
| --- | --- |
| [00:05 · Two restarts](https://youtu.be/ELs-PaCkbrw?t=5) | Two close calls between waiting and moving forward slowly. |
| [00:19 · The miss](https://youtu.be/ELs-PaCkbrw?t=19) | A junction where the adapter still chooses to wait. |
| [00:26 · Halo export](https://youtu.be/ELs-PaCkbrw?t=26) | The new checkpoint runs on a Mac. Watch the camera feeds, reconstructed road and D1 decisions. |
| [00:35 · Brake replay](https://youtu.be/ELs-PaCkbrw?t=35) | The same D1 checkpoint with two versions of the brake controller. |
| [01:00 · Full Portland drive](https://youtu.be/ELs-PaCkbrw?t=60) | All 14.43 km from Burnside Bridge to the Nike entrance at 8× with the earlier local driver. |

</details>

## What changed

The car reconstructs nearby traffic from its cameras. Its planner uses those observations, vehicle instruments and a preloaded navigation map to propose feasible maneuvers. D1 chooses among them. The operator sees a separate reference view on the right. The model never receives that view, future outcomes or simulator traffic coordinates.

We kept the 4-bit [D1 backbone](https://huggingface.co/LiquidAI/d1-2B-MLX-4bit) frozen. Halo’s ClassificationTrainer fit **265 coefficients** that adjust D1’s scores using the answer representation and driving cues. The driver must still yield whenever the planner offers no alternative.

| Reviewed decisions | Frozen D1 | With Halo head |
| --- | ---: | ---: |
| [Test · separate traffic seed](competition/westward/results/test.json) | 55/58 | **57/58** |
| [Validation · held-out road sections](competition/westward/results/validation.json) | 23/27 | **27/27** |

We trained on 121 cases. We had inspected the test scenes during development. Three scoring orders gave the same predictions. That checks repeatability on these scenes. We have no estimate of how well the improvement carries over to another city.

[Inspect the three disagreements](competition/westward/results/decisions.json) or try the [interactive camera viewer](https://flrngel-westward.static.hf.space/index.html#results).

## One car, two ways to brake

[![Replay at half speed. A passing car brakes near an intersection. The earlier controller makes contact and the revised one clears the junction.](competition/westward/media/braking.gif)](https://youtu.be/ELs-PaCkbrw?t=35)

Watch the gold car on the right. Both drivers chose to proceed. The revised controller saw it slow and applied the brake. The earlier controller made contact 1.2 seconds later. This replay isolates a controller change made before the Halo experiment.

## Two drives, two different questions

**Did the exported weights work on the Mac?** The new head reproduced all 206 saved decisions of the original local head. We paired it with the same 13 supporting modules and [drove for 55 simulated seconds](competition/westward/results/local-reload.json) on a different seed. The car traveled 345 m, stopped on W Burnside Street and had zero contacts.

**Could the earlier local system complete the route?** The [R850 reference trip](competition/westward/results/local-r850.json) reached the Nike entrance in 37:26 with zero contacts and zero red-light crossings. It missed the 30-minute goal by 7:26. The exported Halo model has no full-route time yet. These are simulator results only.

## Reproduce the comparison

From the repository root in the Halo Hopper 1.3.0 image, run the paired scorer. It downloads the public head and frozen features, reconstructs D1’s scores and evaluates both arms before reading the labels for each arm.

```sh
python competition/westward/evaluate.py --paired
```

The [training guide](competition/westward/README.md) covers feature extraction, the loss, custom optimizer, checkpoint assembly and local driving. The [training record](competition/westward/results/training.json) and [hardware timings](competition/westward/results/hardware.json) document one H100 job. Modal displayed $0.04 in usage.

## Competition and attribution

Team lead: [@flrngel](https://github.com/flrngel) · White Circle Halo Competition · Hugging Face post-training (`ft-hf`) · Modal

[Submission](competition/SUBMISSION.md) · [Manifest](competition/submission.yaml) · [Bundled simulator](competition/westward/simulator/SOURCE.md) · [White Circle’s competition guide](https://github.com/whitecircle/halo/tree/competition#submit)

This fork builds on [Halo 1.3.0](https://github.com/whitecircle/halo/tree/f872dce7b4711790923f7981f4140d48be60b4d3). See the [Halo license](LICENSE), [Apache 2.0 terms for separate code](APACHE-2.0.txt) and [model license](https://huggingface.co/flrngel/westward-d1-halo-r850/blob/main/LICENSE). Map © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), with USGS terrain and Oregon aerial imagery. See [data sources and attribution](competition/westward/simulator/public/data/SOURCES.md).
