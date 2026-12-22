# Cross Dataset Generalization Findings

## Motivation

The original multi task SmolVLM2 detector showed strong aggregate performance on the original validation set, but zero shot evaluation on DF40 DeepFaceLab revealed severe external generalization failure.

DF40 was kept strictly external throughout this investigation. No DF40 samples were used for training, fine tuning, calibration, threshold selection, or checkpoint selection.

## DF40 zero shot evaluation

| Frames | Balanced Accuracy | ROC AUC | Fake Recall |
|---:|---:|---:|---:|
| 4 | 50.00% | 0.5561 | 100.00% |
| 6 | 50.00% | 0.5790 | 100.00% |
| 8 | 50.00% | 0.5906 | 100.00% |
| 12 | 50.00% | 0.5973 | 100.00% |

Increasing temporal context improved ranking performance, but did not correct the decision boundary.

## Validation only threshold calibration

Classification thresholds were selected exclusively using the original validation set by maximizing balanced accuracy.

The thresholds were frozen before application to DF40.

Applying these frozen thresholds did not improve DF40 balanced accuracy. The classifier continued to predict all DF40 DeepFaceLab samples as FAKE.

This showed that the external failure could not be explained solely by the default 0.5 classification threshold.

## Subgroup analysis

Further analysis revealed a major validation subgroup failure.

The original model performed very well on REAL FLV videos but classified essentially all REAL MP4 videos as FAKE.

For the 8 frame model, MP4 only validation performance was approximately:

| Metric | Result |
|---|---:|
| REAL MP4 specificity | 0.00% |
| FAKE MP4 recall | 99.95% |
| Balanced accuracy | 49.97% |
| ROC AUC | 0.6545 |

This demonstrated that strong aggregate validation performance masked a severe domain dependent failure.

## Domain robust V2

A second model introduced common spatial normalization and label independent degradation augmentations including downsampling, JPEG recompression, blur, noise, and color perturbation.

V2 results on MP4 validation:

| Metric | Result |
|---|---:|
| REAL MP4 specificity | 0.00% |
| FAKE MP4 recall | 99.84% |
| Balanced accuracy | 49.92% |
| ROC AUC | 0.6361 |

Low level domain augmentation therefore did not resolve the failure.

## MP4 controlled V3

A final controlled experiment removed FLV samples entirely from training.

Training annotations:

| Class | Videos |
|---|---:|
| REAL MP4 | 1,462 |
| FAKE MP4 | 9,634 |
| FLV | 0 |

The original 3,304 video validation set remained unchanged.

V3 complete validation results:

| Metric | Result |
|---|---:|
| Accuracy | 57.63% |
| Balanced accuracy | 50.00% |
| REAL specificity | 0.00% |
| FAKE recall | 100.00% |
| ROC AUC | 0.6995 |

V3 MP4 only results:

| Metric | Result |
|---|---:|
| REAL MP4 specificity | 0.00% |
| FAKE MP4 recall | 100.00% |
| Balanced accuracy | 50.00% |
| ROC AUC | 0.6385 |

Removing the FLV correlation was therefore insufficient to recover meaningful REAL MP4 classification.

## Conclusion

The experiments show that the failure is not explained solely by classification threshold choice, file format, spatial resolution, or simple compression characteristics.

The persistent collapse suggests deeper source, acquisition, content, identity, or dataset provenance biases between the real and fake video populations.

An important methodological finding is that aggregate validation accuracy can conceal severe subgroup failures. Balanced accuracy, ROC AUC, class specific recall, and source aware subgroup analysis are necessary when evaluating cross dataset deepfake detection systems.

The V3 model retained some ranking information, with an overall validation ROC AUC of approximately 0.70, despite the fixed classification boundary predicting every validation sample as FAKE.

No DF40 data was used to optimize any of these models.
