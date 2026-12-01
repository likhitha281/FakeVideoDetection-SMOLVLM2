# DF40 Zero-Shot Generalization Evaluation

This directory contains the external generalization evaluation for the
multi-task SmolVLM2 deepfake detector.

## Evaluation protocol

DF40 was used strictly as an external test dataset.

- No DF40 samples were used for training.
- No fine-tuning was performed on DF40.
- DF40 was not used for validation or checkpoint selection.
- All checkpoints were frozen before DF40 evaluation.
- The same deterministic evenly spaced frame-sampling strategy was used
  for all experiments.

The first evaluated DF40 manipulation method is **DeepFaceLab**.

Dataset composition:

| Class | Videos |
|---|---:|
| Real | 49 |
| Fake | 100 |
| Total | 149 |

Each video was evaluated independently using 4, 6, 8, and 12
uniformly sampled frames.

For every video, the system produces:

1. Classification-head REAL/FAKE prediction
2. Classification probabilities
3. Language-model REAL/FAKE verdict
4. Natural-language visual explanation
5. Classifier/LM agreement information

## Zero-shot results

| Frames | CLS Accuracy | CLS Balanced Accuracy | ROC-AUC | Fake Recall | LM Accuracy | LM Balanced Accuracy | LM Fake F1 | Head Agreement |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 67.11% | 50.00% | 55.61% | 100.00% | 66.44% | 50.54% | 79.51% | 96.64% |
| 6 | 67.11% | 50.00% | 57.90% | 100.00% | 64.43% | 50.08% | 77.64% | 91.95% |
| 8 | 67.11% | 50.00% | 59.06% | 100.00% | 68.46% | 52.04% | 80.97% | 98.66% |
| 12 | 67.11% | 50.00% | 59.73% | 100.00% | 65.10% | 49.02% | 78.69% | 96.64% |

## Interpretation

The classification head retains 100% fake recall on DF40 DeepFaceLab,
but predicts all external samples as FAKE at the default decision
threshold. Therefore, raw accuracy (67.11%) largely reflects the class
distribution and should not be interpreted as successful
generalization.

Balanced accuracy is 50% for every frame setting, indicating a severe
cross-dataset decision-boundary failure.

However, classifier ROC-AUC increases as temporal sampling increases:

- 4 frames: 0.5561
- 6 frames: 0.5790
- 8 frames: 0.5906
- 12 frames: 0.5973

This suggests that additional temporal context improves score ranking
to some extent, even though it does not correct the classification
threshold/domain-shift problem.

The generative LM shows limited external discrimination. Its strongest
DeepFaceLab result occurs at 8 frames, with 68.46% accuracy and 52.04%
balanced accuracy.

These results indicate that increasing temporal context alone is not
sufficient to solve cross-dataset generalization.

## Reproducibility

`infer_df40_multitask.py` is parameterized using:

    SMOL_NUM_FRAMES=4
    SMOL_NUM_FRAMES=6
    SMOL_NUM_FRAMES=8
    SMOL_NUM_FRAMES=12

Example:

    sbatch --job-name=df40-8f \
      --export=ALL,SMOL_NUM_FRAMES=8 \
      evaluation/df40/infer_df40_multitask.slurm

Per-frame aggregate metrics are stored under:

    evaluation/results/df40/deepfacelab/

Full per-video predictions, generated explanations, and CSV outputs are
stored separately as research artifacts and are not required to run the
evaluation code.

The DF40 source videos are not redistributed in this repository.
