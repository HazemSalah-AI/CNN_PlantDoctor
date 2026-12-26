# PlantDoctor — Evaluation Protocol

> **Phase 1 draft.** See the [current implementation](../../README.md) for the shipped features and measured results.

## Document Information

- Project: PlantDoctor
- Version: 0.1.0
- Status: Draft — pending review
- Author: Hazem Salah
- Last updated: 2026-12-17
- Related task: P01-T08

## 1. Evaluation Objectives

The evaluation protocol defines how PlantDoctor models will be compared, selected, and assessed before release. The objectives are to:

- Measure single-label multi-class classification performance on unseen images.
- Assess minority-class performance and identify frequently confused classes.
- Investigate confidence calibration, uncertainty, and systematic failure modes.
- Assess generalization to independent field images when suitable data is available.
- Measure inference latency, model size, memory consumption, and training cost.
- Ensure reproducible, leakage-aware, and scientifically controlled comparisons.

All performance targets in this document are preliminary. No model has been trained or evaluated as part of Phase 1.

## 2. Dataset Partitioning Policy

### 2.1 Candidate Split Strategies

| Strategy | Training | Validation | Test | Status |
| --- | --- | --- | --- | --- |
| A — Initial proposal | 70% | 15% | 15% | Proposed |
| B — Preserve published test split | ~68% | ~12% | ~20% | Alternative under consideration |

Strategy B preserves the approximately 80/20 train/test partition documented by the PlantVillage maintainers and divides the original training partition into 85% training and 15% validation. Actual ratios may differ because physical-leaf groups must remain intact. The dataset source, revision, grouping metadata and split integrity must be verified before adopting either strategy. The final decision is deferred to Phases 3 and 5.

### 2.2 Partition Responsibilities

- **Training:** Optimize model weights and fit any data-dependent preprocessing or imbalance-handling parameters.
- **Validation:** Select hyperparameters, checkpoints, model architecture, and development-time reliability policies. Use a dedicated calibration subset within development data, or another documented validation-based strategy, when calibration is implemented.
- **Test:** Provide a final independent assessment after all model development decisions are frozen.

### 2.3 Leakage Prevention

- Images of the same physical leaf must remain in one partition.
- Exact duplicates and identified near-duplicates must be grouped before splitting or otherwise prevented from crossing partitions.
- Group integrity takes precedence over exact split ratios. Preserve class coverage wherever feasible.
- Apply randomized augmentation only after splitting and only to training samples.
- Use deterministic evaluation preprocessing compatible with the selected model weights.
- Save split manifests, group identifiers, class mappings, dataset revision and random seeds.
- Report missing grouping metadata and unresolved duplicate risks; do not claim complete leakage prevention without evidence.
- Do not use test metrics to choose models, thresholds, hyperparameters, or preprocessing.

## 3. Primary Evaluation Metric

Validation Macro F1-score is the primary model selection metric. It assigns equal weight to each supported class regardless of its sample count.

For each class $i$, using a one-vs-rest interpretation:

$$
Precision_i = \frac{TP_i}{TP_i+FP_i}
$$

$$
Recall_i = \frac{TP_i}{TP_i+FN_i}
$$

$$
F1_i = \frac{2\,Precision_i\,Recall_i}{Precision_i+Recall_i}
$$

$$
F1_{macro} = \frac{1}{C}\sum_{i=1}^{C} F1_i
$$

Where $C$ is the verified number of supported classes  TP, FP and FN denote true positives, false positives and false negatives.

Macro F1 is preferred over accuracy alone because frequent classes can dominate overall accuracy. For example, a classifier that predicts only the majority class in an illustrative dataset with class counts 900, 80 and 20 achieves 90% accuracy but only approximately 31.58% Macro F1 when undefined scores are set to zero. This is a hypothetical example, not a PlantDoctor result.

If future use cases establish asymmetric error costs, disease recall or another justified metric may supplement or replace the primary metric through a documented decision before final testing.

## 4. Secondary Evaluation Metrics

| Metric | Purpose |
| --- | --- |
| Accuracy | Overall fraction of correct predictions |
| Balanced accuracy | Mean recall across classes |
| Macro precision and recall | Equal-weight class-level performance |
| Weighted F1 | Class F1 weighted by ground-truth support |
| Per-class precision, recall and F1 | Identify weak and frequently confused classes |
| Per-class support | Provide context for individual class scores |
| Confusion matrix | Identify counts of classification errors |
| Row-normalized confusion matrix | Compare error patterns relative to actual class support |

Use the fixed verified class-index mapping for all metric computations. Compute metrics from predictions aggregated over the entire evaluation partition, not by averaging per-batch F1 values. Report all supported classes and check that each has nonzero ground-truth support in validation and test partitions; missing coverage must be investigated and documented. Undefined precision, recall or F1 will be assigned zero for consistent reporting, with affected classes explicitly identified. Use scikit-learn with an explicit class list and `zero_division=0` where applicable. Rows in confusion matrices represent actual labels and columns represent predicted labels.

## 5. Baseline Models

| ID | Architecture | Validation Macro F1 | Final Test Macro F1 | Status | Priority |
| --- | --- | --- | --- | --- | --- |
| M0 | Majority-class predictor | TBD | Not scheduled | Not evaluated | P0 |
| M1 | Custom CNN from scratch | TBD | Not scheduled | Not trained | P0 |
| M2 | Frozen MobileNetV2 backbone | TBD | Not scheduled | Not trained | P0 |
| M3 | Fine-tuned MobileNetV2 | TBD | Not scheduled | Not trained | P0 |
| M4 | EfficientNet-B0 transfer learning | TBD | Not scheduled | Not trained | P1 |

The majority class must be determined from training labels only. Candidate comparisons use validation data. Only the selected and frozen model is scheduled for final test evaluation under the current protocol. Fine-tuning EfficientNet-B0 is optional if the computational budget permits.

## 6. Model Selection Policy

Candidates must be evaluated using comparable splits, metrics and documented computational budgets. Model-specific preprocessing differences must be recorded. Selection will follow this order:

1. Verify dataset integrity, leakage checks, and evaluation correctness.
2. Compare validation Macro F1.
3. Examine per-class recall, minority-class performance, and high-impact errors.
4. Investigate reliability and confidence behavior before freezing the release candidate.
5. Compare CPU inference latency, artifact size, memory usage and training cost.
6. Prefer the simpler or more efficient candidate when performance differences are not meaningful.

Use repeated runs for close comparisons where resources permit, reporting variability rather than a single favorable result. Record the experiment ID, hypothesis, configuration, seed, data revision, split identifier, Git commit, training duration and validation metrics. Do not select a model using final test data.

## 7. Preliminary Performance Targets

| Metric | MVP Target (P0) | Portfolio Target (P1) |
| --- | --- | --- |
| Macro F1 | >= 90% | >= 95% |
| Accuracy | >= 90% | >= 95% |
| Balanced accuracy | Report | >= 90% |
| Minimum per-class recall | >= 70% | >= 85% |
| Weighted F1 | Report | Report |
| Expected Calibration Error (ECE) | Report if implemented | <= 0.05 |
| CPU inference p95 | <= 1,000 ms | <= 500 ms |
| Model artifact size | <= 25 MB | <= 20 MB |
| Essential automated test pass rate | 100% | 100% |
| Verified cross-split leaf-group overlap | 0 | 0 |

All targets are proposed engineering objectives, not measured results or guarantees. Classification targets refer to the controlled, in-distribution evaluation; they do not establish real-world agricultural performance. Review feasibility after EDA and benchmarking, and document any changes before final testing. Unmet targets must be reported, investigated, and reflected in the release decision rather than concealed by modifying the test protocol.

## 8. Reliability and Calibration

### 8.1 Confidence Evaluation

Evaluate maximum Softmax confidence versus observed correctness, high-confidence errors, and the following reliability measures as applicable:

- Reliability diagrams.
- Expected Calibration Error (ECE), using a documented binning policy.
- Negative Log-Likelihood (NLL).
- Temperature scaling (P1), where justified.

Fit calibration parameters using development data only. Record the calibration subset, bin count, temperature and methodology. Evaluate final calibration on untouched test data only after the policy is frozen.

### 8.2 Uncertainty and Abstention

Select confidence thresholds using validation-based coverage versus error analysis. Report coverage (accepted predictions divided by all evaluated predictions) and error rate among accepted predictions. Report ordinary Top-1 classification metrics over all supported test samples independently of abstention results.

Investigate unsupported species, non-leaf images, unknown diseases, multiple leaves, blur and field images. A low-confidence threshold is not a guaranteed out-of-distribution detector. If reliable rejection cannot be established, document the limitation and avoid misleading guarantees.

### 8.3 Explainability

Use Grad-CAM analysis (P1) to inspect correct predictions, incorrect predictions, high-confidence errors and potential background reliance. Grad-CAM does not establish causal reasoning. Gradio integration remains optional (P2).

## 9. Operational Benchmarks

| Item | Proposed measurement protocol |
| CPU | Intel Core i7-8850H; record actual thread configuration |
| GPU | NVIDIA Quadro P2000  |
| Batch size | 1 for interactive inference |
| Resolution | 224 x 224, preliminary |
| Warm-up | 10 iterations |
| Timed iterations | At least 100 representative valid-image requests |
| Latency statistics | Mean, median and p95 |
| Pipeline timing | Validation, preprocessing, forward pass and post-processing |
| Exclusions | Network transfer, UI rendering and one-time model initialization |
| Additional measurements | Forward-pass latency, preprocessing latency, parameter count, peak RAM/VRAM and training duration |
| Artifact size | Measure the actual inference artifact in bytes; use decimal MB (1 MB = 1,000,000 bytes) for these targets |

Use a monotonic high-resolution timer. Synchronize CUDA operations for GPU timing where relevant. Record model version, image set, hardware, software versions, thread settings and benchmark conditions. Report cold-start time separately if measured. The inference artifact excludes optimizer states and training-only checkpoints. No benchmark has been run in Phase 1.

## 10. Final Test Evaluation Rules

- Verify the final test manifest and keep it separate from model development.
- Freeze architecture, weights, preprocessing, hyperparameters, class mapping, calibration and uncertainty policy before evaluation.
- Evaluate the selected model under the predeclared protocol.
- Report all required classification metrics, reliability results where applicable, and important failure patterns.
- Record the dataset version, model artifact identifier, configuration and Git commit.
- Do not tune or repeatedly select models using final test results. If redevelopment is necessary, document it and use a fresh independent evaluation set when feasible.

## 11. External Evaluation

Evaluate independent, reliably labeled field images where available. Verify usage rights, class taxonomy compatibility, independence from development data, and image collection conditions. Report sample counts, metrics and limitations separately from PlantVillage results. If independent data is unavailable or unsuitable, document that limitation. Do not infer real-world diagnostic validity from controlled-dataset performance.

## 12. Result Reporting Rules

- Separate targets, assumptions, illustrative examples and measured results.
- Report successful and unsuccessful experiments, hardware conditions and resource consumption.
- Include per-class results, confusion matrices, reliability results and operational benchmarks as applicable.
- Report systematic errors, unresolved risks, and known limitations.
- Store evaluation reports and versioned experiment records with the associated model and dataset identifiers.
- Do not claim production readiness for agricultural diagnosis without independent supporting evidence.
