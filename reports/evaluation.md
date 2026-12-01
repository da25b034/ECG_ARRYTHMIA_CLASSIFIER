# Evaluation

The final model is compared with the patient-adversarial CNN that supplies its S and Q predictions. Both use the same peak locations within each evaluation. The strict DS2 comparison excludes record 202 because it shares a patient with DS1 record 201.

## Annotated peak results

| Class | True beats | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| N | 42,020 | 98.51% | 98.49% | 0.985 |
| S | 1,776 | 78.76% | 82.49% | 0.806 |
| V | 3,189 | 95.95% | 90.00% | 0.929 |
| F | 387 | 20.39% | 27.13% | 0.233 |
| Q | 7 | 0.00% | 0.00% | 0.000 |

Five-class macro F1 reached 0.590 and accuracy reached 96.7%. The fusion branch correctly labeled 105 of 387 fusion beats. Its 410 false fusion calls included 230 V, 172 N, and eight S beats. Ventricular precision rose from 78.36% to 95.95%, while ventricular recall fell from 93.79% to 90.00%.

## Automatic peak results

The automatic evaluation matches detections to annotations one-to-one within 150 ms. A missed reference beat counts against the recall of its class. An extra prediction counts against precision for its predicted class. The first nine peaks supply rhythm history and are included as misses when appropriate. The final classifier reached 0.577 macro F1 with 0.778 S, 0.911 V, and 0.215 F F1.

## Patient-level sensitivity

The paired intervals resample patients 4,000 times with the models held fixed. The 95% interval for the macro-F1 gain was +0.018 to +0.090 with reference peaks and +0.015 to +0.085 with automatic peaks. These intervals omit retraining and model selection uncertainty.

- Record 213 supplied 93 of the 105 recovered fusion beats. Removing it lowers fusion F1 to 0.067 and macro F1 to 0.562. The anchor scored 0.529 macro F1 on the same subset.
- Removing record 232 lowers S F1 from 0.806 to 0.372 for both models.
- The original patient-identity probe remained highly predictive. Patient-adversarial training describes the training objective, and it does not establish patient invariance.

## Artifacts

| File | Contents |
| --- | --- |
| [scores.csv](evaluation/scores.csv) | Class scores for both peak protocols |
| [cm_refined_0.csv](evaluation/cm_refined_0.csv) and [cm_refined_1.csv](evaluation/cm_refined_1.csv) | Final confusion matrices with reference and automatic peaks |
| [patients.csv](evaluation/patients.csv) | Per-record results for both models |
| [subject_sensitivity.csv](evaluation/subject_sensitivity.csv) | Results with records 213 or 232 excluded |
| [paired_refined_0.csv](evaluation/paired_refined_0.csv) and [paired_refined_1.csv](evaluation/paired_refined_1.csv) | Paired patient-bootstrap intervals |
| [reference_predictions.csv.gz](evaluation/reference_predictions.csv.gz) and [detected_predictions.csv.gz](evaluation/detected_predictions.csv.gz) | Per-beat predictions |
| [development/](development/) | Scores from selecting the morphology blend on DS1 |

The integer class order in per-beat files is N, S, V, F, Q. CSV files ending in `_0` use annotated peaks and those ending in `_1` use automatic detection.
