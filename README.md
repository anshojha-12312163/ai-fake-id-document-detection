# AI Fake-Based Identity Document Analysis (ML Module)

Capstone project – Lovely Professional University  
Author: Ansh (Reg. No. 12312163)

Detects **forged / AI-generated identity documents** (genuine vs fake) using forensic
features + classical ML, with an optional fine-tuned ResNet-18 and a face-match
check between the ID photo and a live selfie.

> ⚠️ Real ID documents are private and are **not** included. The repo ships a synthetic-data
> generator; numbers on synthetic data show how the pipeline behaves, not real-world accuracy.

## Pipeline

```
ID image ─► resize 224x224 ─► ELA + LBP + FFT + colour (52 features) ─► Random Forest / SVM ─┐
         └─────────────────► ResNet-18 (optional) ───────────────────────────────────────────┼─► fake probability
ID photo + selfie ─► face embeddings ─► cosine similarity ──────────────────────────────────┘      ─► human verifier
```

| Feature group | Size | What it captures |
|---|---|---|
| ELA (Error Level Analysis) | 12 | compression inconsistency from edited regions |
| LBP (uniform, P=24, R=3) | 26 | micro-texture changes from smoothing / generation |
| FFT radial bands | 8 | spectral artifacts of generated images |
| Colour mean/std | 6 | global colour distribution |

## Models

| Model | Library | Notes |
|---|---|---|
| Random Forest | scikit-learn | 300 trees, gives feature importances |
| SVM (RBF) | scikit-learn | standardised features |
| ResNet-18 | PyTorch / torchvision | ImageNet-pretrained, last layer → 2 classes (optional) |
| Face matching | facenet-pytorch (MTCNN + InceptionResnetV1) | cosine similarity (optional) |

## Quick start

```bash
git clone https://github.com/<your-username>/fake-id-detector.git
cd fake-id-detector
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python fake_id_detector.py make-demo        # synthetic data -> data/genuine, data/fake
python fake_id_detector.py train            # trains RF + SVM, writes models/ and results/
python fake_id_detector.py predict data/fake/fake_0001.jpg
```

Optional deep-learning parts:

```bash
pip install -r requirements-dl.txt
python fake_id_detector.py train-cnn --epochs 5
python fake_id_detector.py face-match id_photo.jpg selfie.jpg
```

Use from other code (e.g. a FastAPI / Flask backend):

```python
from fake_id_detector import predict
predict("path/to/id.jpg")   # {'label': 'fake', 'fake_probability': 0.73, 'confidence': 0.73}
```

## Using your own data

Put images in `data/genuine/` and `data/fake/` (jpg/png). Split is 70/15/15 stratified, fixed seed.
If a fake is an edited copy of a genuine image, keep both in the same split (avoid leakage).
See `docs/DATASETS.md` for public specimen datasets.

## Outputs

`results/metrics.json`, `results/roc_curve.png`, `results/confusion_matrices.png`,
`results/feature_importance.png`, `models/svm.joblib`, `models/random_forest.joblib`.

## Results

> **Note:** These numbers come from a **synthetic dataset** (600 generated images: 300 genuine, 300 fake; 420 train / 90 val / 90 test), **not** real identity documents.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion (TN/FP/FN/TP) | 5-fold CV (Acc / Recall / AUC) |
|---|---:|---:|---:|---:|---:|---|---|
| Random Forest | 0.878 | 0.905 | 0.844 | 0.874 | 0.945 | 41 / 4 / 7 / 38 | 0.858 ± 0.022 / 0.803 ± 0.019 / 0.939 ± 0.011 |
| SVM (RBF) | 0.889 | 0.927 | 0.844 | 0.884 | 0.930 | 42 / 3 / 7 / 38 | 0.860 ± 0.010 / 0.793 ± 0.008 / 0.931 ± 0.014 |

Feature group importance (Random Forest): **LBP** 61.2%, **FFT** 17.8%, **ELA** 14.8%, **Colour** 6.2%.

![ROC Curve](results/roc_curve.png)

![Confusion Matrices](results/confusion_matrices.png)

![Feature Importance](results/feature_importance.png)

## Limitations & ethics

Small / synthetic data; detectors degrade on unseen generators; ELA weakens on screenshots;
face matching can be less accurate for some groups. The system **assists a human verifier**
and never makes the final decision. Never commit real ID documents.

## Project layout

```
fake_id_detector.py   whole pipeline + CLI
tests/                unit tests
data/                 genuine/ and fake/ (git-ignored)
models/, results/     generated outputs
docs/                 dataset + GitHub guides
```

License: MIT
