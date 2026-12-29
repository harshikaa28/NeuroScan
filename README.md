# NeuroScan AI

A research prototype for multi-label intracranial hemorrhage classification from head CT images using a pretrained ResNet50.

## What it predicts

Six independent labels:
- `any`
- `epidural`
- `intraparenchymal`
- `intraventricular`
- `subarachnoid`
- `subdural`

A CT slice can contain more than one hemorrhage subtype, so this is **multi-label classification**, not single-class softmax classification.

## Dataset (no Kaggle API)

Recommended dataset: **RSNA Intracranial Hemorrhage Detection (2019)**.

Request access through the RSNA Medical Imaging Resource for AI (MIRA):
https://imaging.rsna.org/

The RSNA download process asks for an email address and acceptance of the terms, then emails a download link. The dataset package includes DICOM images and CSV annotations. This is a large dataset; do not assume it will fit on a laptop. For a short project, start with a small subset.

Important: RSNA data is for non-commercial research/education under its terms. Do not upload the dataset or patient data to GitHub or redistribute it. Cite:
“Brain CT Hemorrhage Dataset, Copyright RSNA, 2019.”
Flanders et al., Radiology: Artificial Intelligence, 2020;2(3).

## Expected folder layout

After extracting the RSNA download, arrange a training DICOM folder and original CSV like this:

```text
NeuroScan_AI/
  data/
    stage_2_train.csv
    train/
      ID_<image-id>.dcm
      ...
```

The original RSNA CSV is long-format with columns `ID` and `Label`. Each image ID appears in multiple rows, one per label.

Convert it to the wide CSV used by this project:

```bash
python prepare_labels.py --source data/stage_2_train.csv --dicom-dir data/train --output data/labels.csv
```

The generated `labels.csv` contains:
`image_path, patient_id, any, epidural, intraparenchymal, intraventricular, subarachnoid, subdural`

The script reads `PatientID` from each DICOM header. This may take time because the RSNA dataset contains many images.

## Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux/macOS:
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

Settings are in `config.py`:
- ResNet50 with ImageNet pretrained weights
- 100 epochs
- SGD optimizer
- momentum = 0.9
- BCEWithLogitsLoss for multi-label classification
- patient-level train/validation/test split
- best validation-loss checkpoint saved to `checkpoints/resnet50_best.pth`

The training script uses all available valid rows in `labels.csv`. For a quick smoke test, make a small CSV subset first. Keep patient groups together when creating subsets.

## Predict one DICOM slice

```bash
python predict.py --image "data/train/ID_<image-id>.dcm"
```

The six sigmoid scores are shown as percentages. They are model scores, not necessarily calibrated probabilities.

## Hardware note

ResNet50 at 224×224 for 100 epochs is computationally expensive on a CPU-only laptop, especially with a large CT dataset. The code is configured for 100 epochs as requested, but use a small subset for a laptop test. A CUDA GPU is strongly recommended for full training. You can reduce `BATCH_SIZE` to 2 or 4 if memory is limited.

## Important limitations

- This is an educational research prototype, not a medical device or diagnostic system.
- A slice-level prediction is not the same as a patient-level diagnosis.
- Do not use model outputs to make treatment or surgery decisions.
- Report actual held-out test metrics; never invent or overstate performance.
- The current pipeline reports per-label ROC-AUC. More complete evaluation should also include per-label precision, recall, F1 and confusion matrices at a threshold selected on validation data.
- The default brain window is a simple starting point; CT windowing and preprocessing should be reviewed against the dataset documentation.

## GitHub

Do not commit `data/`, DICOM files, CSV patient labels, or model checkpoints. The `.gitignore` excludes these folders.
