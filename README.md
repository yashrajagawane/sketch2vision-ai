# Sketch2Vision AI

A Flask web app that turns a face sketch into a portrait with the project's trained TensorFlow/Keras Pix2Pix generator.

## What is included

- Flask API and browser interface for sketch upload, sample selection, generation, history, and downloads.
- Trained generator at `artifacts/training/best_generator.keras`.
- Sketch preprocessing, sample manifest and 12 bundled sample sketches.
- Actual saved training history/previews and evaluation results/examples.
- Render Blueprint (`render.yaml`) and its Gunicorn dependency file.

The full CUFS dataset, training scripts, intermediate checkpoints, local user history, and generated user images are not included. The model was trained on a limited CUHK subset, so output quality can vary.

## Run locally on Windows

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python backend\app.py
```

Open `http://127.0.0.1:5000`. Portrait generation requires the included trained checkpoint.

## Render deployment

The repository root contains `render.yaml`. Connect this repository to Render as a Blueprint and review the service plan and disk before creating it. The prepared service uses a paid 1 CPU / 2 GB plan and a persistent disk. Confirm current charges in Render and obtain the owner's approval before provisioning.
