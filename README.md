# Robustness Analysis of ConGeo under View Changes and Synthetic Image Corruptions

This Intelligent Manufacturing Systems course project evaluates cross-view geo-localization on CVUSA. Given a ground-level image, ConGeo ranks satellite images by how likely they are to show the same location.

## Project scope

- **View-setting reproduction.** Compare local CVUSA Recall@1 with the published ConGeo results for north-aligned panoramas and random headings at 360°, 180°, and 90°.
- **Appearance sensitivity.** Apply synthetic low light or rain to the ground queries and keep the satellite gallery fixed. Compare each condition with the clean baseline.
- **Future work.** Evaluate local reranking on VIGOR with overlapping aerial tiles. This repository records CVUSA experiments. VIGOR is the proposed follow-up.

## Key results

Recall@1 is the percentage of ground queries whose correct satellite match is ranked first. Under random headings, local Recall@1 fell from **92.5259% at 180°** to **54.9527% at 90°**. During the appearance tests, all mild and moderate conditions remained above **97%**. Under severe synthetic low light and rain, Recall@1 fell to **90.8712%** and **89.4192%**, respectively.

| File | Contents |
| --- | --- |
| [Experiment settings](EXPERIMENTS.md) | Recorded data and conditions, the upstream evaluation entry point, and details still needed for an exact rerun |
| [CVUSA view results](results/cvusa_view_results.csv) | Published and local Recall@1, with local-minus-published differences |
| [CVUSA appearance results](results/cvusa_corruption_results.csv) | Local Recall@1, Recall@5, Recall@10, and the Recall@1 drop from the clean baseline |
| [Top-5 visualization script](scripts/visualize_cvusa_top5.py) | Generates retrieval examples and a CSV summary from a CVUSA split and ConGeo checkpoint |

## Getting started

Use the [official ConGeo implementation](https://github.com/eceo-epfl/ConGeo) for the evaluator. The steps in [EXPERIMENTS.md](EXPERIMENTS.md) describe how to configure a new CVUSA view evaluation. The aggregate tables come from project records. The exact checkpoint and the original corruption script and numeric rain settings are needed to reproduce the archived scores exactly.

### Visualize retrievals

After installing the upstream dependencies, place the visualization script beside **eval_cvusa.py** in the upstream **ConGeo/** subdirectory. Run it there with the CVUSA data root and a compatible checkpoint from your own run:

```sh
python visualize_cvusa_top5.py --data-folder "/path/to/CVUSA/CVPR_subset" --checkpoint "/path/to/checkpoint.pth" --output-dir "./retrieval_examples"
```

Each panel shows a ground query, its labeled satellite image, and the five highest-ranked satellite candidates. The output directory also contains a **summary.csv** with query IDs, candidate ranks, and similarity scores. This script runs the north-aligned view and selects example successes and failures. It complements the upstream aggregate evaluator used for the multi-view scores.

## References

- L. Mi et al., “ConGeo: Robust Cross-View Geo-Localization Across Ground View Variations,” ECCV 2024. [Paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02187.pdf) · [Official code](https://github.com/eceo-epfl/ConGeo)
- S. Zhu, T. Yang, and C. Chen, “VIGOR: Cross-View Image Geo-Localization Beyond One-to-One Retrieval,” CVPR 2021. [Paper](https://openaccess.thecvf.com/content/CVPR2021/html/Zhu_VIGOR_Cross-View_Image_Geo-Localization_Beyond_One-to-One_Retrieval_CVPR_2021_paper.html)
