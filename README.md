# ECG Arrhythmia Classifier

I built an offline pipeline that takes raw ECG recordings, finds R-peaks, and classifies individual heartbeats into five AAMI categories. A motivating use case is helping clinicians prioritize suspected premature beats when reviewing long Holter recordings. I evaluated the pipeline as a research prototype on MIT-BIH.

The main challenge was **detecting rare beat types on patients the model had never seen**. The patient-adversarial CNN detected supraventricular ectopic beats well, but missed all 387 fusion beats in the test set. I added a morphology branch that recovered **105 fusion beats** while retaining all of the original CNN's supraventricular decisions.

[Results](#results) · [How it works](#how-it-works) · [Run the model](#run-the-model) · [Retrain](#retrain)

## A prediction on a real ECG

![Annotated ECG strip showing reference and predicted beat classes](reports/evaluation/example_strip.png)

*Illustrative strip from the first correctly recovered fusion beat in recording order. Each label shows the annotation followed by the model prediction.*

## Results

The reference-peak comparison uses **47,379 beats from 21 held-out MIT-BIH patients**. I exclude record 202 because it shares a patient with training record 201. The automatic-peak test uses the same patients and includes all eligible reference annotations, counting missed and extra detections.

![Grouped F1 comparison for the adversarial CNN and final hybrid, with separate panels for annotated and automatically detected peaks](reports/evaluation/f1_comparison.png)

| Evaluation | Model | Macro F1 | Supraventricular F1 | Ventricular F1 | Fusion F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Annotated peaks | Patient-adversarial CNN | 0.527 | 0.806 | 0.854 | 0.000 |
| Annotated peaks | **Final hybrid** | **0.590** | **0.806** | **0.929** | **0.233** |
| Automatic peaks | Patient-adversarial CNN | 0.518 | 0.778 | 0.840 | 0.000 |
| Automatic peaks | **Final hybrid** | **0.577** | **0.778** | **0.911** | **0.215** |

The final model achieved **96.7% accuracy** with annotated peaks. The paired patient-bootstrap 95% interval for the macro-F1 gain was **+0.018 to +0.090** with annotated peaks and **+0.015 to +0.085** with automatic peaks. See the [evaluation report](reports/evaluation.md) for per-class precision and recall, confusion matrices, and patient-level sensitivity.

## How it works

```mermaid
flowchart TD
    Signal["Raw two-lead ECG"] --> Peak["Automatic R-peak detection"]
    Annotations["Annotated R-peaks"] -. "Evaluation option" .-> Beats
    Peak --> Beats["Beat windows and RR intervals"]
    Beats --> Anchor["Adversarial 1D CNN"]
    Beats --> Shape["Morphology CNN and boosted models"]
    Anchor --> Route{"Anchor predicts S or Q?"}
    Route -->|"Yes"| Keep["Keep S or Q"]
    Route -->|"No"| Refine["Select N, V, or F"]
    Shape --> Refine
    Keep --> Output["Final heartbeat label"]
    Refine --> Output
```

1. **Find the beats.** The automatic path uses a band-pass filter and a signal-energy detector to locate candidate R-peaks. For benchmark comparisons, the same classifier can use annotated peaks.
2. **Classify timing and waveform.** A 1D CNN takes an MLII beat window resampled to 128 points and two normalized RR intervals. During training, gradient reversal applies the patient-ID loss to the shared encoder. The patient-ID head is used only during training.
3. **Compare local morphology.** A second 1D CNN compares fixed-duration MLII windows with a template of preceding beats. I used patient-by-class resampling, amplitude jitter, and small time shifts during training. Boosted models add two-lead morphology descriptors and local rhythm features.
4. **Combine the decisions.** The original CNN keeps its S and Q predictions. The morphology branch routes the remaining beats to N, V, or F. I selected the blend and its fusion weight using four patient-grouped folds in the development set.

| Label | Beat category |
| --- | --- |
| N | Normal and related beat types |
| S | Supraventricular ectopic beat |
| V | Ventricular ectopic beat |
| F | Fusion of ventricular and normal beats |
| Q | Unknown or unclassifiable beat |

## Run the model

Use Python 3.12. The pinned dependencies were tested with a CPU build of PyTorch.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` instead of the `source` command.

Download the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) from PhysioNet. Point the commands to the directory containing the original `.hea`, `.dat`, and `.atr` files. Automatic inference only needs the header and signal for the requested recording. The model expects two channels sampled at 360 Hz, with MLII as one of the leads.

```bash
# Waveform-only inference
python -m refined.predict data/mitdb 213 --output predictions.csv

# Inference with annotated peaks
python -m refined.predict data/mitdb 213 --reference --output reference.csv

# Reproduce the final model and anchor scorecards on the full strict DS2 split
python -m refined.evaluate --raw data/mitdb --out runs/evaluation
```

The prediction CSV includes the peak sample, time in seconds, original CNN label, and final label. Load model files from a trusted checkout because the tree models use joblib serialization.

## Retrain

```bash
python -m paper.zhang_train --raw data/mitdb --out runs/anchor
python -m paper.patient_adversarial --out runs/anchor --name adversarial --strength 0.005
python -m refined.train --raw data/mitdb --out runs/models
```

Copy `runs/anchor/adversarial/weights.pt` to `runs/models/anchor.pt`. Pass `--models runs/models` when running inference or evaluation. Both training commands use DS1 only. The anchor uses a within-DS1 validation split for early stopping. The morphology training command rebuilds its patient-grouped folds, fits the model components, and writes the chosen rules and checkpoints to its output directory. A fresh fit can select different fusion weights and produce different scores. The results above are reproducible with the shipped checkpoints and decision rules.

**The released checkpoints reproduced the reported scores on Windows. A from-scratch Windows run reproduced the hybrid’s improvement over its anchor, with lower S F1.**

## Repository layout

| Path | Contents |
| --- | --- |
| `ecg/` | MIT-BIH reader, filtering, peak matching, and morphology features |
| `paper/` | Paper-inspired CNN and training-only patient adversary |
| `refined/` | Final classifier, grouped morphology training, and evaluation |
| `models/` | Frozen checkpoints and decision rules used for the published results |
| `reports/` | Development scores, final evaluation, and ECG example |

## Limitations

The pipeline uses full-record statistics, zero-phase filtering, and some future RR context. The reported numbers describe offline evaluation. Fusion precision was **20.4%**, and one patient contributed 93 of the 105 correctly classified fusion beats. Q achieved zero F1 on seven test beats. The test set comes from the same database used throughout project development. External-cohort performance remains unverified.

The patient-adversarial approach was inspired by [Zhang et al. (2021), *Interpatient ECG Heartbeat Classification with an Adversarial Convolutional Neural Network*](https://doi.org/10.1155/2021/9946596).
