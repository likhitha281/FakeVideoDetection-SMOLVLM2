#!/usr/bin/env python3

import json
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path("/scratch/lgeddam1/gemma_captioning")

CAL_ROOT = ROOT / "evaluation/calibration"
THRESHOLD_FILE = CAL_ROOT / "frozen_thresholds.json"
HASH_FILE = CAL_ROOT / "frozen_thresholds.sha256"

DF40_ROOT = (
    ROOT / "evaluation/df40/deepfacelab"
)

OUTPUT = (
    DF40_ROOT / "validation_calibrated_comparison.json"
)

FRAME_COUNTS = (4, 6, 8, 12)


def verify_frozen_artifact():
    payload = THRESHOLD_FILE.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()

    expected = (
        HASH_FILE.read_text()
        .strip()
        .split()[0]
    )

    if actual != expected:
        raise RuntimeError(
            "FROZEN THRESHOLD HASH MISMATCH\n"
            f"Expected: {expected}\n"
            f"Actual:   {actual}"
        )

    print("Frozen threshold SHA-256 verified:")
    print(actual)

    return json.loads(payload), actual


def load_df40(frames):
    path = (
        DF40_ROOT
        / f"{frames}frames"
        / "multitask_predictions.jsonl"
    )

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    valid = [
        row for row in rows
        if row.get("p_fake") is not None
        and not row.get("error")
    ]

    if len(valid) != 149:
        raise RuntimeError(
            f"{frames}f expected 149 DF40 predictions; "
            f"found {len(valid)}"
        )

    y_true = np.array(
        [
            1 if row["ground_truth"] == "fake" else 0
            for row in valid
        ],
        dtype=np.int64,
    )

    p_fake = np.array(
        [float(row["p_fake"]) for row in valid],
        dtype=np.float64,
    )

    return y_true, p_fake


def evaluate(y_true, p_fake, threshold):
    y_pred = (p_fake >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision_fake": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall_fake": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "specificity_real": float(specificity),
        "f1_fake": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, p_fake)
        ),
        "confusion_matrix": {
            "tn_real_correct": int(tn),
            "fp_real_as_fake": int(fp),
            "fn_fake_as_real": int(fn),
            "tp_fake_correct": int(tp),
        },
    }


def main():
    frozen, digest = verify_frozen_artifact()

    if frozen.get("df40_used_for_selection") is not False:
        raise RuntimeError(
            "Frozen artifact does not certify "
            "DF40 exclusion."
        )

    result = {
        "dataset": "DF40",
        "method": "DeepFaceLab",
        "test_total": 149,
        "real": 49,
        "fake": 100,
        "threshold_source": "original_validation",
        "threshold_selection_objective":
            frozen["selection_objective"],
        "df40_used_for_threshold_selection": False,
        "frozen_threshold_sha256": digest,
        "models": {},
    }

    print("=" * 78)
    print("DF40 — FROZEN VALIDATION THRESHOLD APPLICATION")
    print("NO THRESHOLD OPTIMIZATION IS PERFORMED ON DF40")
    print("=" * 78)

    for frames in FRAME_COUNTS:
        y_true, p_fake = load_df40(frames)

        threshold = float(
            frozen["models"]
            [f"{frames}frames"]
            ["calibrated"]
            ["threshold"]
        )

        default = evaluate(
            y_true,
            p_fake,
            0.5,
        )

        calibrated = evaluate(
            y_true,
            p_fake,
            threshold,
        )

        result["models"][f"{frames}frames"] = {
            "default_0_5": default,
            "validation_calibrated": calibrated,
            "balanced_accuracy_delta":
                calibrated["balanced_accuracy"]
                - default["balanced_accuracy"],
            "accuracy_delta":
                calibrated["accuracy"]
                - default["accuracy"],
        }

        print()
        print(f"{frames} FRAMES")
        print(
            f"  frozen threshold: {threshold:.10f}"
        )
        print(
            "  default balanced accuracy:   "
            f"{default['balanced_accuracy']:.6f}"
        )
        print(
            "  calibrated balanced accuracy:"
            f" {calibrated['balanced_accuracy']:.6f}"
        )
        print(
            "  default real specificity:    "
            f"{default['specificity_real']:.6f}"
        )
        print(
            "  calibrated real specificity: "
            f"{calibrated['specificity_real']:.6f}"
        )
        print(
            "  calibrated fake recall:      "
            f"{calibrated['recall_fake']:.6f}"
        )
        print(
            "  ROC-AUC (unchanged):          "
            f"{calibrated['roc_auc']:.6f}"
        )
        print(
            "  calibrated confusion matrix: "
            f"{calibrated['confusion_matrix']}"
        )

    OUTPUT.write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print()
    print("=" * 78)
    print("RESULT SAVED")
    print(OUTPUT)
    print("=" * 78)


if __name__ == "__main__":
    main()
