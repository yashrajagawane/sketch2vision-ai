<div align="center">

# Sketch2Vision AI

### From hand-drawn face sketches to AI-generated portrait previews

<p>
  <img src="https://img.shields.io/badge/Python-3.11--3.13-3776AB?logo=python&logoColor=white" alt="Python 3.11 to 3.13">
  <img src="https://img.shields.io/badge/TensorFlow-2.20.0-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow 2.20.0">
  <img src="https://img.shields.io/badge/Flask-3.1.3-000000?logo=flask&logoColor=white" alt="Flask 3.1.3">
  <img src="https://img.shields.io/badge/Model-Pix2Pix%20cGAN-6B5B95" alt="Pix2Pix conditional GAN">
  <img src="https://img.shields.io/badge/Hosting-Not%20deployed-lightgrey" alt="Hosting not deployed">
</p>

**Sketch2Vision AI** is a browser-based research demo for paired face sketch-to-photo translation. A Flask API serves a TensorFlow/Keras generator and a responsive web studio for sketch upload, portrait generation, result review, and download.

</div>

> **Project status:** The application package and Render Blueprint are in this repository. No public hosting deployment has been created yet.

## Contents

- [Project overview](#project-overview)
- [Sample input](#sample-input)
- [Project components](#project-components)
- [Application architecture](#application-architecture)
- [AI model](#ai-model)
- [Dataset and scope](#dataset-and-scope)
- [Run locally on Windows](#run-locally-on-windows)
- [API reference](#api-reference)
- [Hosting and deployment](#hosting-and-deployment)
- [Privacy and security](#privacy-and-security)
- [License](#license)
- [Contributing](#contributing)

## Project overview

The application follows a simple image-to-image workflow: provide a face sketch, preprocess it to the model input format, run the trained generator, and review or download the generated portrait.

### Core capabilities

| Area | Available functionality |
| --- | --- |
| **Studio** | Upload PNG, JPG/JPEG, or WEBP sketches (up to 10 MB), or choose one of 12 bundled sketches |
| **Generation** | Run the included trained TensorFlow/Keras checkpoint and view the input and output side by side |
| **History** | Browse recent generations and reopen or download stored images |
| **Downloads** | Save generated portraits as PNG files |
| **Training & evaluation views** | Read report data when present; the deployment-only package omits those optional artifacts, so these views may be empty |
| **Model information** | View the active model and its health state |

### User flow

1. Open the web studio.
2. Upload a sketch or select a bundled sample.
3. Generate a portrait with the trained checkpoint.
4. Compare the input and generated result.
5. Download the result or revisit it in History.

The inference package includes the model and sample inputs. Full CUFS archives, training scripts, local histories, and intermediate checkpoints are intentionally kept out of this deployment repository.

## Sample input

The repository bundles 12 sample sketches for demonstrations. This is an actual input sketch; generated output is produced by the application at runtime.

<p align="center">
  <img src="deployment/samples/f-039.jpg" alt="Bundled CUHK face sketch input sample" width="260">
</p>

## Project components

| Path | Purpose |
| --- | --- |
| `backend/app.py` | Flask application, API routes, inference, history, and downloads |
| `frontend/` | Browser interface, styling, and client-side workflow |
| `training/data.py` | Image conversion, aspect-preserving resize, and model input normalization |
| `artifacts/training/best_generator.keras` | Trained generator checkpoint used for inference |
| `data/splits.json` | Sample identity manifest used by the sample picker |
| `deployment/samples/` | Small bundled sample-sketch set for hosted use |
| `render.yaml` | Render Blueprint configuration |
| `requirements-render.txt` | Runtime dependencies plus Gunicorn |

## Application architecture

```mermaid
flowchart LR
    U[User browser] --> W[Flask web app]
    W --> UI[Frontend assets]
    W --> API[Flask API]
    API --> V[Validate image upload]
    V --> P[Preprocess to 128 x 160 RGB]
    P --> G[TensorFlow / Keras generator]
    G --> R[Generated portrait PNG]
    R --> S[History and image storage]
    API --> D[Download endpoint]
    S --> D
    API --> C[Health, model, and sample endpoints]
```

The app loads `artifacts/training/best_generator.keras` on the first generation request. On Render, `S2V_DATA_DIR` points history and generated files to the configured persistent disk. The bundled samples are served from `deployment/samples/` using the identity manifest in `data/splits.json`.

## AI model

The deployed checkpoint is a compact **Pix2Pix conditional GAN** trained on paired CUHK face-sketch data.

| Component | Implementation |
| --- | --- |
| Generator | Five-level U-Net with encoder/decoder skip connections |
| Discriminator | Conditional 70 x 70 PatchGAN used during training |
| Framework | TensorFlow 2.20.0 with the Keras API |
| Model input | RGB image, 128 pixels wide by 160 pixels high |
| Output | RGB portrait preview at the model canvas resolution |
| Checkpoint | `artifacts/training/best_generator.keras` (about 23.9 MB) |

### Inference preprocessing

The backend applies EXIF orientation, converts transparent images onto a white background, optionally removes the handwritten header found on tall CUHK scan pages, preserves aspect ratio with white letterboxing, and normalizes pixels to the range `[-1, 1]`. The model output is converted back to an RGB PNG for display and download.

The architecture is the implementation actually included here. It is not the more advanced six-level FaceGAN design described in the project’s technical proposal.

## Dataset and scope

The local project dataset contains **188 paired CUHK examples** from CUFS: 88 official training pairs and 100 held-out official test pairs. The trained model used a smaller identity-separated split of the training portion. The dataset archives are not included in this GitHub deployment package; the 12 small demonstration sketches are bundled separately.

This repository is prepared for **inference and web deployment**, not model training. Training/evaluation source scripts, the complete dataset, resumable training checkpoints, and local user-generated files remain outside the deployment package.

### Known limitations

- The training set is small, so generated portraits can be blurry or inconsistent.
- Outputs are low-resolution previews (128 x 160), not production-quality photographs.
- The model is a research demonstration and has not been validated across broad populations or real-world forensic use.
- Training/evaluation screens show available report data only; they do not launch training jobs.
- Uploaded sketches and generated portraits are stored in application history. Do not use sensitive images on a public instance.

## Run locally on Windows

### Prerequisites

- Windows 10 or 11, 64-bit
- Python 3.11 through 3.13
- Internet access for package installation
- The repository and its included trained checkpoint

### Installation and startup

Open PowerShell in the repository root (the folder containing `backend`, `frontend`, and `requirements.txt`) and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python backend\app.py
```

Keep that terminal open while using the app. Then open **http://127.0.0.1:5000** in your browser. Stop the server with **Ctrl+C** in the terminal.

The main packages are pinned in `requirements.txt`: TensorFlow 2.20.0, Flask 3.1.3, Pillow 12.0.0, and NumPy 2.3.2. The CUFS archives are not needed for uploaded-image inference; the model checkpoint is included in the repository.

## API reference

The Flask backend exposes these routes:

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | App and checkpoint availability |
| `GET` | `/api/models` | Active model and input metadata |
| `GET` | `/api/samples` | Bundled sample list |
| `GET` | `/api/samples/<sample_id>/image` | Retrieve a sample sketch |
| `POST` | `/api/generate` | Generate from multipart `image` or a `sample_id` |
| `GET` | `/api/history` | List recent saved generations |
| `GET` | `/api/download/<id>?type=generated` or `type=sketch` | Download an output or source sketch |
| `GET` | `/api/training/history` | Read training history if present |
| `GET` | `/api/training/previews` | List training previews if present |
| `GET` | `/api/evaluation` | Read evaluation results if present |

Uploads are limited to 10 MB and accepted image formats are PNG, JPG/JPEG, and WEBP. Invalid uploads return an error response instead of being passed to the model.

By default, local history and generation files are written under `artifacts/`. The Render Blueprint sets `S2V_DATA_DIR=/var/data` so runtime images and history use its persistent disk. The backend keeps up to the latest 100 history records.

## Hosting and deployment

The repository includes a Render Blueprint at `render.yaml` and a production dependency file at `requirements-render.txt`.

### Render configuration

- Python runtime: 3.13.5
- Web process: Gunicorn with one worker and one thread
- Health check: `/api/health`
- Persistent disk: 1 GB mounted at `/var/data`
- Runtime sample directory: `deployment/samples/`
- Automatic deploys: disabled in the Blueprint

To deploy, connect the GitHub repository to Render, create a Blueprint from the repository root, review the service settings, and apply only after approving the charges. The selected `1c-2g` service and persistent disk are **paid resources**. Check Render’s current pricing and the account’s billing details before provisioning. No hosted deployment or public service URL has been created yet.

### Runtime configuration

The Blueprint sets `S2V_DATA_DIR`, `S2V_SAMPLE_DIR`, `TF_NUM_INTRAOP_THREADS`, and `TF_NUM_INTEROP_THREADS`. Render supplies `PORT`. No application API keys or secrets are required by this configuration.

## Privacy and security

- The app has no user authentication. Anyone who can reach a public deployment can use its upload and generation endpoints.
- History and download routes can expose previously uploaded sketches and generated portraits to visitors of the same app.
- Use non-sensitive demonstration images and restrict access at the hosting layer if the app will be shared publicly.
- The server limits image size and validates file types, but this project is a student demonstration rather than a hardened multi-user service.

## License

This repository includes the MIT License in [`LICENSE`](LICENSE). Dataset archives are excluded from the repository; verify the dataset’s own terms before redistributing dataset material.

## Contributing

Bug reports and focused improvements are welcome. Please keep changes aligned with the implemented TensorFlow/Flask stack and avoid committing datasets, local uploads, secrets, or generated user history.


---

<p align="center"><sub>Sketch2Vision AI · A focused research demo for sketch-to-portrait translation</sub></p>
