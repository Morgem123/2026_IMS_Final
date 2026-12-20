# CVUSA experiment settings

## Recorded setup

| Item | Project record |
| --- | --- |
| Evaluation data | CVUSA, 8,884 ground–satellite pairs. The project slides call this the validation split. The upstream evaluator uses the **test** split key. |
| Model | ConGeo. The appearance experiment record identifies a ConvNeXt-Base backbone. |
| View experiment | Full panorama with north alignment, full panorama with a random heading, and random-heading 180° and 90° crops. |
| Appearance experiment | Full north-aligned ground panoramas, with the satellite gallery held fixed. |
| Metrics | Recall@1 for the view comparison. Recall@1, Recall@5, and Recall@10 where recorded for the appearance comparison. |
| Published view baselines | ConGeo ECCV 2024, Table 1 for random headings and restricted views, and Table 2 for north-aligned panoramas. |

## View-setting evaluation

Use the [upstream CVUSA evaluator](https://github.com/eceo-epfl/ConGeo/blob/main/ConGeo/eval_cvusa.py) as the starting point for a new evaluation:

1. Clone the official ConGeo repository and install the dependencies in its **ConGeo/requirements.txt**.
2. From the repository's **ConGeo/** subdirectory, configure **data_folder** and **checkpoint_start** in **eval_cvusa.py** with your CVUSA root and a compatible checkpoint.
3. Change **fov** for each row below and run **python eval_cvusa.py** once per condition. Save the complete output alongside the evaluator revision and the checkpoint hash.

| Ground view | Upstream fov |
| --- | ---: |
| North-aligned 360° panorama | 0.0 |
| Random-heading 360° panorama | 360.0 |
| Random-heading 180° crop | 180.0 |
| Random-heading 90° crop | 90.0 |

The mapping above describes the upstream evaluator. The original local command line, checkpoint hash, crop manifest, and random-heading seed have yet to be verified. The archived view summaries associate the same four scores with two different epoch labels, 56 and 60. Use the original weight file and its hash to resolve that discrepancy before reporting a checkpoint identity for the view runs.

For comparisons across FoV, keep the gallery, query IDs, weights, and preprocessing fixed. In a controlled rerun, reuse each sampled heading across widths so the ground crop changes while the look direction stays comparable.

For qualitative checks, use the [Top-5 visualization script](scripts/visualize_cvusa_top5.py) on the north-aligned split. Its CSV records selected examples. Use the upstream evaluator for aggregate Recall@K.

## Appearance evaluation

| Family | Mild | Moderate | Severe |
| --- | ---: | ---: | ---: |
| Low light, brightness multiplier | 0.6 | 0.3 | 0.1 |
| Synthetic rain | Mild preset | Moderate preset | Severe preset |

The rain record describes generated streaks, Gaussian blur, alpha blending, and a gray veil. It mentions a fixed random seed. Its numeric seed, streak settings, blur kernel, and blend and veil strengths are unavailable in the retained summary.

For a rerun, apply each perturbation to the same ground query IDs, preserve the original satellite gallery and relevance mapping, and save the transform parameters and ranked tile IDs. Establish a clean baseline before evaluating the modified images. The three severity levels are defined separately for brightness and rain. The results describe these simulations on CVUSA panoramas.

## Reading the result tables

- Recall@K measures the share of queries whose labeled match appears within the first K entries.
- **local_minus_published_pp** is local Recall@1 minus the corresponding published result.
- **recall_at_1_drop_pp** is the clean Recall@1 minus the perturbed result. **pp** means percentage points.
- Blank Recall@5 and Recall@10 cells for the clean appearance row mark unrecorded values in that source table. They do not represent zeros.
