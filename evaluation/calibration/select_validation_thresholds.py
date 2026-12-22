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

FRAME_COUNTS = (4, 6, 8, 12)


def load_predictions(frames):
    path = (
        CAL_ROOT
        / f"{frames}frames"
        / "validation_predictions.jsonl"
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

    if len(valid) != 3304:
        raise RuntimeError(
            f"{frames}f expected 3304 valid rows; "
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


def metrics_at_threshold(y_true, p_fake, threshold):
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


def choose_threshold(y_true, p_fake):
    # A classification changes only when the threshold crosses
    # one of the observed validation probabilities.
    unique = np.unique(p_fake)

    candidates = [0.0]

    if len(unique) > 1:
        mids = (
            unique[:-1] + unique[1:]
        ) / 2.0
        candidates.extend(mids.tolist())

    candidates.extend([1.0, 0.5])

    candidates = sorted(set(float(x) for x in candidates))

    scored = [
        metrics_at_threshold(
            y_true,
            p_fake,
            threshold,
        )
        for threshold in candidates
    ]

    # Primary objective:
    #   maximum validation balanced accuracy.
    #
    # Predefined tie-breaks:
    #   1. higher fake F1
    #   2. threshold closest to 0.5
    #   3. lower threshold
    #
    # No DF40 information is used here.
    best = max(
        scored,
        key=lambda m: (
            m["balanced_accuracy"],
            m["f1_fake"],
            -abs(m["threshold"] - 0.5),
            -m["threshold"],
        ),
    )

    return best, len(candidates)


def main():
    artifact = {
        "selection_dataset": "original_validation",
        "validation_total": 3304,
        "validation_real": 1400,
        "validation_fake": 1904,
        "selection_objective": "maximize_balanced_accuracy",
        "tie_breaks": [
            "higher_fake_f1",
            "threshold_closest_to_0.5",
            "lower_threshold",
        ],
        "df40_used_for_selection": False,
        "models": {},
    }

    print("=" * 78)
    print("VALIDATION-ONLY THRESHOLD SELECTION")
    print("DF40 USED FOR SELECTION: NO")
    print("=" * 78)

    for frames in FRAME_COUNTS:
        y_true, p_fake = load_predictions(frames)

        baseline = metrics_at_threshold(
            y_true,
            p_fake,
            0.5,
        )

        calibrated, n_candidates = choose_threshold(
            y_true,
            p_fake,
        )

        artifact["models"][f"{frames}frames"] = {
            "candidate_thresholds_evaluated": n_candidates,
            "default_0_5": baseline,
            "calibrated": calibrated,
        }

        print()
        print(f"{frames} FRAMES")
        print(
            "  default threshold:",
            f"{baseline['threshold']:.8f}",
        )
        print(
            "  default balanced accuracy:",
            f"{baseline['balanced_accuracy']:.6f}",
        )
        print(
            "  calibrated threshold:",
            f"{calibrated['threshold']:.10f}",
        )
        print(
            "  calibrated balanced accuracy:",
            f"{calibrated['balanced_accuracy']:.6f}",
        )
        print(
            "  calibrated fake recall:",
            f"{calibrated['recall_fake']:.6f}",
        )
        print(
            "  calibrated real specificity:",
            f"{calibrated['specificity_real']:.6f}",
        )
        print(
            "  ROC-AUC:",
            f"{calibrated['roc_auc']:.6f}",
        )

    out = CAL_ROOT / "frozen_thresholds.json"

    # Deterministic formatting makes the hash reproducible.
    payload = json.dumps(
        artifact,
        indent=2,
        sort_keys=True,
    ) + "\n"

    out.write_text(payload)

    digest = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    hash_path = CAL_ROOT / "frozen_thresholds.sha256"
    hash_path.write_text(
        f"{digest}  frozen_thresholds.json\n"
    )

    print()
    print("=" * 78)
    print("THRESHOLDS FROZEN")
    print("Artifact:", out)
    print("SHA-256:", digest)
    print("DF40 has NOT been read by this script.")
    print("=" * 78)


if __name__ == "__main__":
    main()
