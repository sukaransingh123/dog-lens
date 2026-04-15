# DogLens V2

DogLens V2 is a Flask-based dog breed analysis app with a presentation-focused cyber glass UI.

## Presentation Quick Start

Tomorrow's fastest launch path is:

```bash
cd /Users/sukaransingh/Developer/DogLensV2
./scripts/run_presentation.sh
```

That script:
- creates a reusable demo user
- checks the database and model artifacts
- runs a quick route preflight
- starts the app on `http://127.0.0.1:5000`

Default demo login:

```text
username: demo
password: doglens123
```

## Inference Path

- Final breed prediction comes from the Google deep ensemble in [`predict.py`](/Users/sukaransingh/Developer/DogLensV2/predict.py):
  - `MobileNetV2`
  - `EfficientNetB0`
- If available, an optional fine-tuned MobileNetV2 breed head can refine the final readout for the supported dataset.
- The classical branch is available for real artifact training and sidebar telemetry:
  - `SVM`
  - `k-NN`
- Classical outputs are loaded for diagnostics only. They do not decide the final breed result.

## Run The App

```bash
venv/bin/python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

## Presentation Preflight Only

If you only want to verify the app before launching:

```bash
venv/bin/python scripts/setup_presentation.py
venv/bin/python scripts/preflight_check.py
```

## Train The Classical Models

The training script expects a Stanford Dogs-style folder layout:

```text
<dataset_root>/
  Images/
    n02085620-Chihuahua/
    n02085782-Japanese_Spaniel/
    ...
  Annotation/
    n02085620-Chihuahua/
    n02085782-Japanese_Spaniel/
    ...
```

Run:

```bash
venv/bin/python scripts/train_classical_models.py --dataset-root /absolute/path/to/stanford_dogs
```

Optional flags:

```bash
venv/bin/python scripts/train_classical_models.py \
  --dataset-root /absolute/path/to/stanford_dogs \
  --output-dir models/classical \
  --limit-per-class 250 \
  --test-size 0.15 \
  --knn-neighbors 5
```

Artifacts written:

- `models/classical/svm.pkl`
- `models/classical/knn.pkl`
- `models/classical/labels.json`
- `models/classical/metadata.json`

Once those artifacts exist, the app auto-loads them on startup. If they are missing, the classical sidebar falls back to demo placeholders while the deep ensemble still works normally.

## Train The Fine-Tuned Breed Head

The app can optionally load a fine-tuned MobileNetV2 breed head from the Stanford Dogs dataset:

```bash
venv/bin/python scripts/train_finetuned_breed_model.py \
  --dataset-root data/stanford_dogs \
  --output-dir models/fine_tuned \
  --limit-per-class 15 \
  --epochs 2 \
  --fine-tune-epochs 1 \
  --batch-size 16
```

Artifacts written:

- `models/fine_tuned/breed_head.keras`
- `models/fine_tuned/labels.json`
- `models/fine_tuned/metadata.json`
