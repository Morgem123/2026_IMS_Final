"""Create CVUSA Top-5 retrieval visualizations without changing ConGeo sources.

Run this file beside eval_cvusa.py in the upstream ConGeo/ directory.
Provide the CVUSA data root and your checkpoint as command-line arguments.
"""

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torch.utils.data import DataLoader

from congeo.dataset.cvusa import CVUSADatasetEval
from congeo.model import TimmModel_ConGeo
from congeo.transforms import get_transforms_val
from congeo.trainer import predict


@dataclass
class Configuration:
    model: str = "convnext_base.fb_in22k_ft_in1k_384"
    img_size: int = 384
    batch_size: int = 8
    verbose: bool = True
    gpu_ids: tuple = (0,)
    normalize_features: bool = True
    data_folder: str = "./data/CVUSA/CVPR_subset"
    checkpoint_start: str = ""
    num_workers: int = 0 if os.name == "nt" else 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    fov: float = 0.0
    random_fov: bool = False


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize CVUSA Top-5 retrievals.")
    parser.add_argument("--data-folder", required=True, help="CVUSA dataset root.")
    parser.add_argument("--checkpoint", required=True, help="Path to your ConGeo model weights.")
    parser.add_argument("--output-dir", default="./retrieval_visualizations_cvusa")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=Configuration.num_workers)
    parser.add_argument("--examples-per-kind", type=int, default=3,
                        help="Number of Top-1 correct and incorrect examples to save.")
    parser.add_argument("--query-block-size", type=int, default=256,
                        help="Queries scored at once; lower this if CPU RAM is limited.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cuda", "cpu"))
    args = parser.parse_args()
    for option in ("batch_size", "examples_per_kind", "query_block_size"):
        if getattr(args, option) < 1:
            flag = option.replace("_", "-")
            parser.error(f"--{flag} must be at least 1")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    return args


def validate_inputs(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was selected, but CUDA is not available.")
    for name, value in (("data folder", args.data_folder), ("checkpoint", args.checkpoint)):
        if not Path(value).exists():
            raise FileNotFoundError(f"{name.capitalize()} not found: {value}")


def load_model(config):
    model = TimmModel_ConGeo(
        config.model, pretrained=True, img_size=config.img_size, random_fov=config.random_fov
    )
    state = torch.load(config.checkpoint_start, map_location="cpu")
    # Some training wrappers store the model state under this key.
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint: {config.checkpoint_start}")
    if missing:
        print(f"Missing keys ({len(missing)}): {missing[:5]}")
    if unexpected:
        print(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}")
    return model.to(config.device).eval(), model.get_config()


def make_datasets(config, data_config):
    # Match the default input geometry in the upstream CVUSA evaluator.
    image_size_sat = (config.img_size, config.img_size)
    ground_width = config.img_size * 2
    image_size_ground = (round((224 / 1232) * ground_width), ground_width)
    sat_tf, ground_tf = get_transforms_val(
        image_size_sat, image_size_ground,
        mean=data_config["mean"], std=data_config["std"], fov=config.fov,
    )
    reference = CVUSADatasetEval(config.data_folder, "test", "reference", sat_tf)
    query = CVUSADatasetEval(config.data_folder, "test", "query", ground_tf)
    return reference, query


def make_loader(dataset, config):
    return DataLoader(
        dataset, batch_size=config.batch_size, num_workers=config.num_workers,
        shuffle=False, pin_memory=(config.device == "cuda"),
    )


def paths_by_label(dataset, image_column):
    """Return ``{idx: image_path}`` from the dataset dataframe."""
    columns = set(dataset.df.columns)
    required = {"idx", image_column}
    if not required.issubset(columns):
        raise KeyError(f"dataset.df needs {required}; found {sorted(columns)}")
    root = Path(dataset.data_folder) if hasattr(dataset, "data_folder") else None
    result = {}
    for _, row in dataset.df.iterrows():
        raw = Path(str(row[image_column]))
        candidates = [raw]
        if root is not None:
            candidates += [root / raw, root / "test" / raw]
        path = next((candidate for candidate in candidates if candidate.exists()), candidates[-1])
        result[int(row["idx"])] = path
    return result


def fit_image(path, size):
    if not path.exists():
        raise FileNotFoundError(f"Image listed in dataset.df was not found: {path}")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return ImageOps.contain(image, size, Image.Resampling.LANCZOS)


def draw_panel(canvas, image, x, title, subtitle, panel_size, font):
    panel_w, panel_h = panel_size
    y = 47
    panel = Image.new("RGB", panel_size, "#f2f2f2")
    panel.paste(image, ((panel_w - image.width) // 2, (panel_h - image.height) // 2))
    canvas.paste(panel, (x, y))
    draw = ImageDraw.Draw(canvas)
    draw.text((x + 6, 5), title, fill="black", font=font)
    draw.text((x + 6, 25), subtitle, fill="#444444", font=font)


def save_figure(output_path, query_path, gt_path, ranked_paths, scores, query_label, gt_rank):
    panel_size = (260, 230)
    margin = 12
    font = ImageFont.load_default()
    canvas = Image.new("RGB", (margin + 7 * (panel_size[0] + margin), 290), "white")
    draw_panel(canvas, fit_image(query_path, panel_size), margin, "Ground query", f"idx={query_label}", panel_size, font)
    draw_panel(canvas, fit_image(gt_path, panel_size), margin + (panel_size[0] + margin),
               "Ground truth", f"rank={gt_rank}", panel_size, font)
    for rank, (path, score) in enumerate(zip(ranked_paths, scores), start=1):
        x = margin + (rank + 1) * (panel_size[0] + margin)
        draw_panel(canvas, fit_image(path, panel_size), x, f"Top {rank}", f"similarity={score:.4f}", panel_size, font)
    canvas.save(output_path)


def collect_examples(query_features, ref_features, query_labels, ref_labels, block_size, per_kind):
    if len(ref_features) < 5:
        raise ValueError("The satellite gallery needs at least five images for a top-five view.")
    ref_index = {int(label): position for position, label in enumerate(ref_labels.tolist())}
    successes, failures = [], []
    for start in range(0, len(query_features), block_size):
        stop = min(start + block_size, len(query_features))
        scores, positions = torch.topk(query_features[start:stop] @ ref_features.T, k=5, dim=1)
        for offset in range(stop - start):
            label = int(query_labels[start + offset])
            top_positions = positions[offset].tolist()
            gt_position = ref_index[label]
            gt_rank = (top_positions.index(gt_position) + 1) if gt_position in top_positions else ">5"
            record = (start + offset, label, top_positions, scores[offset].tolist(), gt_rank)
            destination = successes if top_positions[0] == gt_position else failures
            if len(destination) < per_kind:
                destination.append(record)
        if len(successes) >= per_kind and len(failures) >= per_kind:
            break
    return successes, failures


def main():
    args = parse_args()
    validate_inputs(args)
    config = Configuration(
        data_folder=args.data_folder, checkpoint_start=args.checkpoint,
        batch_size=args.batch_size, num_workers=args.num_workers, device=args.device,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, data_config = load_model(config)
    reference_dataset, query_dataset = make_datasets(config, data_config)
    print(f"Reference images: {len(reference_dataset)} | Query images: {len(query_dataset)}")
    ref_features, ref_labels = predict(config, model, make_loader(reference_dataset, config))
    query_features, query_labels = predict(config, model, make_loader(query_dataset, config))

    # Similarity is computed on CPU in small blocks, keeping a single GPU free after inference.
    ref_features, ref_labels = ref_features.float().cpu(), ref_labels.cpu()
    query_features, query_labels = query_features.float().cpu(), query_labels.cpu()
    sat_paths = paths_by_label(reference_dataset, "sat")
    ground_paths = paths_by_label(query_dataset, "ground")
    successes, failures = collect_examples(
        query_features, ref_features, query_labels, ref_labels,
        args.query_block_size, args.examples_per_kind,
    )

    rows = []
    for kind, examples in (("success", successes), ("failure", failures)):
        for ordinal, (query_pos, label, ranked_positions, scores, gt_rank) in enumerate(examples, 1):
            ranked_labels = [int(ref_labels[position]) for position in ranked_positions]
            filename = f"{kind}_{ordinal:02d}_idx_{label}.png"
            save_figure(
                output_dir / filename, ground_paths[label], sat_paths[label],
                [sat_paths[item] for item in ranked_labels], scores, label, gt_rank,
            )
            rows.append({"kind": kind, "file": filename, "query_position": query_pos,
                         "idx": label, "ground_truth_rank": gt_rank,
                         "top5_idx": ";".join(map(str, ranked_labels)),
                         "top5_similarity": ";".join(f"{score:.6f}" for score in scores)})
            print(f"Saved {output_dir / filename}")
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys() if rows else ["kind"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Done. Wrote {len(rows)} figures and summary.csv to {output_dir}")


if __name__ == "__main__":
    main()
