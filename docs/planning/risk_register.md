# PlantDoctor — Risk Register

> **Phase 1 draft.** See the [current implementation](../../README.md) for the shipped features and measured results.

## Document Information

- Project: PlantDoctor
- Version: 0.1.0
- Status: Draft — initial risk assessment
- Author: Hazem Salah
- Last updated: 2026-12-17
- Related task: P01-T10

## 1. Risk Assessment Methodology

This register identifies technical, computational, data quality, reliability and operational risks that may affect PlantDoctor. Each risk has a unique ID, an owner, an initial likelihood and impact assessment, mitigation actions, a status and a review phase. The Project Engineer is responsible for maintaining the register and collecting verification evidence.

Likelihood and impact are rated on a qualitative scale from 1 to 5. These are engineering judgments, not statistically measured probabilities. When evidence is insufficient, the likelihood and risk score remain TBD.

| Score | Likelihood | Impact |
| --- | --- | --- |
| 1 | Very unlikely | Negligible |
| 2 | Unlikely | Minor |
| 3 | Possible | Moderate |
| 4 | Likely | Major |
| 5 | Very likely | Critical |

$$
Risk\ Score = Likelihood \times Impact
$$

## 2. Risk Severity Levels

| Score | Severity | Required response |
| --- | --- | --- |
| 1–4 | Low | Monitor during relevant phase |
| 5–9 | Medium | Plan mitigation and verification |
| 10–16 | High | Prioritize mitigation before affected acceptance gates |
| 17–25 | Critical | Do not proceed with the affected operation until the risk is addressed or a documented scope restriction prevents unsafe or invalid claims |
| TBD | Unassessed | Collect evidence before assigning likelihood and severity |

These thresholds are a project-specific prioritization method. They do not replace judgment: risks that invalidate evaluation or create misleading agricultural claims require attention regardless of the calculated score.

## 3. Risk Register

All ratings are initial estimates. `Open` means mitigation has not been verified; `Pending Verification` means additional evidence is needed.

| ID | Risk | L | I | Score | Severity | Mitigation | Owner | Status | Review phase |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-001 | Data leakage | 4 | 5 | 20 | Critical | Group-aware splitting and duplicate leakage checks | Project Engineer | Open | 3–5 |
| R-002 | Real-world domain shift | 5 | 5 | 25 | Critical | Independent field evaluation where available; restrict claims | Project Engineer | Open | 10–11 |
| R-003 | Background shortcut learning | 4 | 4 | 16 | High | EDA, background analysis and Grad-CAM | Project Engineer | Open | 4, 10 |
| R-004 | Class imbalance | 4 | 4 | 16 | High | Stratified group-aware splitting, Macro F1 and per-class metrics | Project Engineer | Open | 4–5, 9 |
| R-005 | Overfitting | 3 | 4 | 12 | High | Validation monitoring, regularization and early stopping | Project Engineer | Open | 6–9 |
| R-006 | Model overconfidence | 4 | 4 | 16 | High | Calibration analysis and validation-based confidence policy | Project Engineer | Open | 10 |
| R-007 | Unsupported inputs | 4 | 5 | 20 | Critical | Investigate rejection behavior and communicate limitations | Project Engineer | Open | 10, 12–13 |
| R-008 | Incorrect healthy prediction | 3 | 5 | 15 | High | Healthy-versus-diseased error analysis and disease recall reporting | Project Engineer | Open | 10–11 |
| R-009 | GPU memory exhaustion | 4 | 3 | 12 | High | Small batches and measured peak VRAM | Project Engineer | Open | 6–8 |
| R-010 | Non-reproducible experiments | 3 | 4 | 12 | High | Versioned configurations, splits, seeds and environment | Project Engineer | Open | 2–9 |
| R-011 | Invalid or oversized image uploads | 3 | 3 | 9 | Medium | Validate formats, integrity, file size and decoded dimensions | Project Engineer | Open | 12–14 |
| R-012 | Dataset licensing uncertainty | TBD | 4 | TBD | Unassessed | Verify the selected source, license and redistribution rights | Project Engineer | Pending Verification | 3 |
| R-013 | Insufficient C: drive storage | 5 | 4 | 20 | Critical | Recheck and safely free sufficient space before dependency installation | Project Engineer | Open | 1–2 |
| R-014 | CUDA software incompatibility | TBD | 4 | TBD | Unassessed | Verify driver/build compatibility and GPU smoke tests | Project Engineer | Pending Verification | 2 |

## 4. Detailed Critical Risks

### R-001 — Data Leakage

- **Status:** Open.
- **Description:** Multiple images of the same physical leaf or highly similar samples may appear in different partitions. Test data may also inadvertently influence model development decisions.
- **Impact:** Overestimated performance, invalid model comparison and misleading evaluation claims.
- **Preventive measures:** Inspect leaf identifiers; detect exact and near-duplicates; group related samples; create reproducible split manifests; restrict augmentation to training; isolate the test set.
- **Verification:** Confirm zero overlap among verified leaf groups, pass duplicate leakage checks, verify class coverage, and document incomplete grouping metadata. Review the evaluation protocol before final testing.
- **Review:** Phases 3–5; recheck in Phase 11.

### R-002 — Real-World Domain Shift

- **Status:** Open.
- **Description:** Controlled PlantVillage images may differ from field images in lighting, backgrounds, camera quality, leaf orientation and symptom presentation.
- **Impact:** High controlled-dataset accuracy may not translate into reliable field performance. Users could make inappropriate decisions based on incorrect predictions.
- **Preventive measures:** Investigate dataset conditions, use justified augmentation, evaluate robustness, and seek independent reliably labeled field data with compatible classes and usage rights.
- **Verification:** Report controlled and independent evaluation results separately, including class coverage and limitations. If independent data is unavailable, document the evidence gap and restrict the product to an educational demonstration.
- **Review:** Phases 4, 10–11 and 16.

### R-007 — Unsupported Inputs

- **Status:** Open.
- **Description:** The model may assign a supported class to a non-leaf image, unknown species, unseen disease, or image containing multiple leaves or diseases.
- **Impact:** Incorrect or overconfident predictions may mislead users.
- **Preventive measures:** Validate image files, investigate unsupported-input behavior, select confidence policies using development data, and communicate the model's closed-set limitations. Do not treat low Softmax confidence as a universal detector.
- **Verification:** Test a documented set of supported and unsupported input scenarios. Report rejection behavior and coverage-versus-error results where applicable. Confirm uncertainty messages and disclaimers are displayed. Do not claim reliable detection of every unsupported input without evidence.
- **Review:** Phases 10, 12–14.

### R-013 — Insufficient C: Drive Storage

- **Status:** Open — previously reported constraint.
- **Description:** The project owner previously reported only 1.69 GB free on C:. Installers, Windows, and temporary files may use this drive even if the project is placed on D:.
- **Impact:** Failed dependency installations, interrupted work, and potential system instability.
- **Preventive measures:** Recheck free space, safely remove unnecessary files or relocate eligible user data, and reserve approximately 20–30 GB free on C: before major installation. Keep project files, datasets, environments and caches on D: where practical.
- **Verification:** Record current C: and D: free space in `hardware_assessment.md` and confirm sufficient space for the planned environment before installation.
- **Review:** Phase 1 and before Phase 2 installation.

### R-014 — CUDA Compatibility (Pending Assessment)

- **Status:** Pending Verification. Severity is not yet assigned; investigate early because GPU training depends on this decision.
- **Description:** The reported Quadro P2000 is a legacy GPU and the existing PyTorch installation is CPU-only. A new CUDA-enabled build may not support the installed driver or GPU architecture.
- **Impact:** GPU training may be unavailable, leading to slower experiments and additional resource requirements.
- **Preventive measures:** Record GPU and driver diagnostics, select a compatible Python/PyTorch/TorchVision environment, preserve the existing environment, and maintain CPU/cloud fallback strategies.
- **Verification:** In Phase 2 verify device visibility, GPU capability, successful tensor operations, and a small forward/backward pass on CUDA. Record failures without claiming compatibility. If local GPU use is infeasible, revise the computational plan.
- **Review:** Phase 2.

## 5. Risk Mitigation Plan

| Risk IDs | Planned action | Verification evidence | Priority |
| R-001 | Group-aware split and duplicate analysis | Disjoint group manifests and passing leakage checks | P0 |
| R-002 | Document domain limitations; conduct field evaluation if available | External evaluation report or explicit evidence-gap statement | P0 limitations / P1 external evaluation |
| R-003 | Analyze backgrounds and model attention | EDA findings and Grad-CAM report | P1 |
| R-004 | Review class coverage and imbalance | Class distribution and per-class evaluation report | P0 |
| R-005 | Monitor training/validation curves and checkpoint selection | Training logs and validation results | P0 |
| R-006 | Evaluate confidence and calibration | Reliability diagrams and calibration report where implemented | P1 |
| R-007 | Validate input handling and uncertainty behavior | Unsupported-input scenarios and UI/inference tests | P0 |
| R-008 | Analyze disease-to-healthy confusion | Confusion matrix and disease recall report | P0 |
| R-009 | Benchmark conservative batches | Peak VRAM and throughput measurements | P0 |
| R-010 | Record reproducibility metadata | Versioned configuration, split manifest, seeds and environment | P0 |
| R-011 | Validate file and image constraints | Passing invalid-file and oversized-image tests | P0 |
| R-012 | Verify dataset rights before redistribution | Source revision and documented license review | P0 |
| R-013 | Resolve C: drive storage blocker | Updated storage diagnostics | P0 |
| R-014 | Verify GPU execution or adopt fallback | CUDA smoke test or documented CPU/cloud strategy | P0 |

## 6. Risk Review Policy

- Review the register at the end of each implementation phase and whenever new evidence changes a risk.
- Record newly identified risks, updated likelihood and impact, mitigation owners and review phases.
- Do not mark a risk mitigated or closed without verification evidence.
- Document residual risks after mitigation and any scope restrictions or explicit acceptance decisions.
- Block affected operations when unresolved risks invalidate the evaluation, prevent safe execution or support misleading claims.
- Keep the register consistent with requirements, evaluation protocol, hardware assessment and architecture decisions.
