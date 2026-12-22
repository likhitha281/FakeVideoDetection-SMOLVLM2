#!/usr/bin/env python3

import json
import os
from collections import defaultdict
from pathlib import Path

import decord
import numpy as np
import torch
from PIL import Image
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path("/scratch/lgeddam1/gemma_captioning")

# Keep Hugging Face/Xet caches on writable scratch storage.
os.environ["HF_HOME"] = str(ROOT / "hf_cache")
os.environ["HF_HUB_CACHE"] = str(ROOT / "hf_cache/hub")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(ROOT / "hf_cache/hub")
os.environ["HF_XET_CACHE"] = str(ROOT / "hf_cache/xet")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

TRAIN_SCRIPT = (
    ROOT / "scripts/finetune_smolvlm2_mp4controlled_v3.py"
)

BEST_DIR = (
    ROOT / "checkpoints/"
    "smolvlm2_mp4controlled_v3_8frames/"
    "best_cls_acc"
)

VAL_ROOT = ROOT / "dataset/val"

OUT_DIR = (
    ROOT / "evaluation_v3/validation/8frames"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

PRED_PATH = OUT_DIR / "validation_predictions.jsonl"
METRICS_PATH = OUT_DIR / "validation_metrics.json"
SUBGROUP_PATH = OUT_DIR / "subgroup_metrics.json"

NUM_FRAMES = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.environ["SMOL_NUM_FRAMES"] = "8"
os.environ["SMOL_BATCH_SIZE"] = "2"
os.environ["SMOL_GRAD_ACCUM"] = "8"
os.environ["SMOL_OUTPUT_DIR"] = str(
    ROOT / "checkpoints/smolvlm2_mp4controlled_v3_8frames"
)

decord.bridge.set_bridge("torch")

# ------------------------------------------------------------
# Import exact V2 model definition/config.
# ------------------------------------------------------------

import importlib.util

spec = importlib.util.spec_from_file_location(
    "v2_training",
    str(TRAIN_SCRIPT),
)

training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)

MultiTaskSmolVLM = training.MultiTaskSmolVLM
CONFIG = training.CONFIG


QUESTION = (
    "Watch these video frames carefully. Is this video real or a deepfake? "
    "Determine whether the video is REAL or FAKE and describe the specific visual "
    "evidence that supports your decision."
)


def normalize_spatial(frame):
    target_short = int(
        CONFIG.get("v2_target_short_side", 384)
    )

    frame = frame.convert("RGB")

    w, h = frame.size
    short = min(w, h)

    if short <= 0:
        raise RuntimeError("Invalid frame dimensions")

    scale = target_short / float(short)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    return frame.resize(
        (new_w, new_h),
        Image.Resampling.BICUBIC,
    )


def load_frames(video_path):
    vr = decord.VideoReader(
        str(video_path),
        ctx=decord.cpu(0),
        num_threads=1,
    )

    total = len(vr)

    if total <= 0:
        raise RuntimeError(
            f"No readable frames: {video_path}"
        )

    indices = [
        round(i * (total - 1) / (NUM_FRAMES - 1))
        for i in range(NUM_FRAMES)
    ]

    batch = vr.get_batch(indices)

    frames = [
        normalize_spatial(
            Image.fromarray(frame.numpy())
        )
        for frame in batch
    ]

    return frames


def build_records():
    records = []

    for label in ("real", "fake"):
        folder = VAL_ROOT / label

        for path in sorted(folder.iterdir()):
            if (
                path.is_file()
                and path.suffix.lower()
                in {".mp4", ".flv", ".avi", ".mov", ".mkv"}
            ):
                records.append({
                    "filename": f"{label}/{path.name}",
                    "path": path,
                    "ground_truth": label,
                    "extension": path.suffix.lower(),
                })

    return records


def load_model():
    print("Loading V3 selected classifier...")
    print("Adapter:", BEST_DIR)

    model = MultiTaskSmolVLM(
        CONFIG["model_id"],
        CONFIG["head_lr_multiplier"],
        CONFIG["vision_lr_multiplier"],
    )

    # MultiTaskSmolVLM already creates a PEFT model because
    # CONFIG use_lora=True. Replace/load its adapter weights
    # from the validation-selected best_cls_acc artifact.
    #
    # Loading directly through PeftModel.from_pretrained on the
    # underlying pretrained model avoids accidentally using V1/V2
    # final adapter weights.
    base_underlying = model.base.get_base_model()

    model.base = PeftModel.from_pretrained(
        base_underlying,
        str(BEST_DIR),
        is_trainable=False,
    )

    head_obj = torch.load(
        BEST_DIR / "cls_head.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.cls_head.load_state_dict(
        head_obj["cls_head"],
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    print("Model loaded.")
    print("Device:", DEVICE)

    return model


@torch.no_grad()
def classify(model, frames):
    proc = model.processor

    content = [
        {"type": "image"}
        for _ in frames
    ]

    content.append({
        "type": "text",
        "text": QUESTION,
    })

    messages = [{
        "role": "user",
        "content": content,
    }]

    prompt = proc.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )

    inputs = proc(
        text=prompt,
        images=frames,
        return_tensors="pt",
        truncation=False,
    )

    inputs = {
        k: (
            v.to(DEVICE)
            if hasattr(v, "to")
            else v
        )
        for k, v in inputs.items()
    }

    out = model(
        **inputs,
        classification_only=True,
    )

    probs = torch.softmax(
        out["cls_logits"].float(),
        dim=-1,
    )[0]

    return float(probs[0]), float(probs[1])


def metric_block(rows):
    y = np.array([
        1 if r["ground_truth"] == "fake" else 0
        for r in rows
    ])

    p = np.array([
        r["p_fake"]
        for r in rows
    ])

    pred = (p >= 0.5).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    result = {
        "n": len(rows),
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "precision_fake": float(
            precision_score(
                y, pred, zero_division=0
            )
        ),
        "recall_fake": float(
            recall_score(
                y, pred, zero_division=0
            )
        ),
        "f1_fake": float(
            f1_score(
                y, pred, zero_division=0
            )
        ),
        "real_specificity": (
            float(tn / (tn + fp))
            if (tn + fp)
            else None
        ),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }

    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(
            roc_auc_score(y, p)
        )
    else:
        result["roc_auc"] = None

    return result


def main():
    records = build_records()

    print("=" * 78)
    print("V3 MP4-CONTROLLED ORIGINAL VALIDATION — CLASSIFICATION ONLY")
    print("=" * 78)
    print("Videos:", len(records))
    print(
        "Real:",
        sum(r["ground_truth"] == "real" for r in records),
    )
    print(
        "Fake:",
        sum(r["ground_truth"] == "fake" for r in records),
    )
    print("DF40 used: NO")
    print("=" * 78)

    if len(records) != 3304:
        raise RuntimeError(
            f"Expected 3304 validation videos, found {len(records)}"
        )

    model = load_model()

    rows = []

    with PRED_PATH.open(
        "w",
        encoding="utf-8",
    ) as fout:

        for i, rec in enumerate(records, 1):
            try:
                frames = load_frames(rec["path"])

                p_real, p_fake = classify(
                    model,
                    frames,
                )

                prediction = (
                    "fake"
                    if p_fake >= 0.5
                    else "real"
                )

                row = {
                    "filename": rec["filename"],
                    "ground_truth": rec["ground_truth"],
                    "extension": rec["extension"],
                    "p_real": p_real,
                    "p_fake": p_fake,
                    "prediction": prediction,
                    "correct":
                        prediction == rec["ground_truth"],
                    "error": None,
                }

            except Exception as exc:
                row = {
                    "filename": rec["filename"],
                    "ground_truth": rec["ground_truth"],
                    "extension": rec["extension"],
                    "p_real": None,
                    "p_fake": None,
                    "prediction": None,
                    "correct": False,
                    "error":
                        f"{type(exc).__name__}: {exc}",
                }

            rows.append(row)

            fout.write(
                json.dumps(row) + "\n"
            )
            fout.flush()

            if i <= 10 or i % 100 == 0:
                print(
                    f"[{i:,}/{len(records):,}] "
                    f"{rec['filename']} "
                    f"GT={rec['ground_truth'].upper()} "
                    f"P(fake)="
                    f"{row['p_fake'] if row['p_fake'] is not None else 'ERR'}",
                    flush=True,
                )

    valid = [
        r for r in rows
        if r["p_fake"] is not None
    ]

    if len(valid) != 3304:
        raise RuntimeError(
            f"Expected 3304 valid predictions; "
            f"got {len(valid)}"
        )

    overall = metric_block(valid)

    subgroups = {}

    subgroup_defs = {
        "real_flv": lambda r:
            r["ground_truth"] == "real"
            and r["extension"] == ".flv",

        "real_mp4": lambda r:
            r["ground_truth"] == "real"
            and r["extension"] == ".mp4",

        "fake_mp4": lambda r:
            r["ground_truth"] == "fake"
            and r["extension"] == ".mp4",

        "mp4_only": lambda r:
            r["extension"] == ".mp4",
    }

    for name, predicate in subgroup_defs.items():
        subset = [
            r for r in valid
            if predicate(r)
        ]

        if name in {
            "real_flv",
            "real_mp4",
            "fake_mp4",
        }:
            p_values = np.asarray(
                [r["p_fake"] for r in subset],
                dtype=float,
            )

            predictions = np.asarray(
                [p >= 0.5 for p in p_values]
            )

            subgroups[name] = {
                "n": len(subset),
                "mean_p_fake":
                    float(np.mean(p_values)),
                "median_p_fake":
                    float(np.median(p_values)),
                "predicted_fake":
                    int(predictions.sum()),
                "predicted_real":
                    int((~predictions).sum()),
            }

            if name.startswith("real"):
                subgroups[name][
                    "real_specificity"
                ] = float(
                    (~predictions).mean()
                )

            if name == "fake_mp4":
                subgroups[name][
                    "fake_recall"
                ] = float(
                    predictions.mean()
                )

        else:
            subgroups[name] = metric_block(
                subset
            )

    METRICS_PATH.write_text(
        json.dumps(
            overall,
            indent=2,
        ) + "\n"
    )

    SUBGROUP_PATH.write_text(
        json.dumps(
            subgroups,
            indent=2,
        ) + "\n"
    )

    print()
    print("=" * 78)
    print("V3 VALIDATION RESULTS")
    print("=" * 78)
    print(json.dumps(overall, indent=2))
    print()
    print("SUBGROUPS")
    print(json.dumps(subgroups, indent=2))
    print()
    print("Predictions:", PRED_PATH)
    print("Metrics:", METRICS_PATH)
    print("Subgroups:", SUBGROUP_PATH)


if __name__ == "__main__":
    main()
