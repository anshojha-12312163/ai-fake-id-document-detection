"""
Fake ID Document Detector - machine learning module (capstone).

Commands:
  make-demo   create a synthetic dataset in data/genuine and data/fake
  train       extract features, train Random Forest + SVM, save models/metrics/plots
  train-cnn   fine-tune ResNet-18 (needs PyTorch + torchvision)
  predict     label + fake probability for one image
  face-match  cosine similarity between ID photo and selfie (needs facenet-pytorch)

Also importable:  from fake_id_detector import predict
"""
import argparse, io, json, os, random, sys, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SIZE = (224, 224)
SEED = 42
FEATURE_GROUPS = {"ELA": 12, "LBP": 26, "FFT": 8, "Colour": 6}


# ----------------------------------------------------------------- features
def load_rgb(path):
    return Image.open(path).convert("RGB").resize(SIZE)


def ela_features(img, quality=90):
    """Re-save as JPEG, diff with original. 4 values x 3 channels = 12."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(img, dtype=np.float32) - np.asarray(resaved, dtype=np.float32))
    feats = []
    for c in range(3):
        d = diff[..., c]
        feats += [d.mean(), d.std(), d.max(), float((d > 8).mean())]  # last = histogram tail
    return np.array(feats, dtype=np.float32)


def lbp_features(img, P=24, R=3):
    """Uniform LBP histogram -> P+2 = 26 bins."""
    from skimage.feature import local_binary_pattern
    gray = np.asarray(img.convert("L"))
    lbp = local_binary_pattern(gray, P, R, method="uniform")
    hist, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)
    return hist.astype(np.float32)


def fft_features(img, bands=8):
    """Energy in 8 radial bands of the log-magnitude spectrum."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    h, w = mag.shape
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    edges = np.linspace(0, r.max(), bands + 1)
    total = mag.sum() + 1e-9
    return np.array([mag[(r >= edges[i]) & (r < edges[i + 1])].sum() / total
                     for i in range(bands)], dtype=np.float32)


def colour_features(img):
    a = np.asarray(img, dtype=np.float32) / 255.0
    return np.concatenate([a.mean(axis=(0, 1)), a.std(axis=(0, 1))]).astype(np.float32)


def extract_features(path_or_img):
    img = load_rgb(path_or_img) if not isinstance(path_or_img, Image.Image) else path_or_img.convert("RGB").resize(SIZE)
    return np.concatenate([ela_features(img), lbp_features(img), fft_features(img), colour_features(img)])


def feature_names():
    names = []
    for c in "RGB":
        names += [f"ELA_{c}_{s}" for s in ("mean", "std", "max", "tail")]
    names += [f"LBP_{i}" for i in range(26)]
    names += [f"FFT_band{i}" for i in range(8)]
    names += [f"Colour_{c}_{s}" for s in ("mean", "std") for c in "RGB"]
    return names


# --------------------------------------------------------------- demo data
def synth_card(rng, fake):
    w, h = 320, 200
    base = tuple(int(x) for x in rng.integers(180, 240, 3))
    img = Image.new("RGB", (w, h), base)
    d = ImageDraw.Draw(img)
    header = tuple(int(x) for x in rng.integers(20, 160, 3))
    d.rectangle([0, 0, w, 36], fill=header)
    d.rectangle([14, 52, 94, 142], fill=tuple(int(x) for x in rng.integers(90, 170, 3)))  # photo placeholder
    for i in range(5):
        y = 56 + i * 18
        d.rectangle([110, y, 110 + int(rng.integers(90, 190)), y + 7], fill=(40, 40, 40))
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 4, (h, w, 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    if fake:
        pw, ph = int(rng.integers(40, 120)), int(rng.integers(25, 80))
        px, py = int(rng.integers(0, w - pw)), int(rng.integers(0, h - ph))
        patch = img.crop((px, py, px + pw, py + ph))
        if rng.random() < 0.7:
            patch = patch.filter(ImageFilter.GaussianBlur(1.2))
        buf = io.BytesIO()
        patch.save(buf, "JPEG", quality=int(rng.integers(55, 86)))
        patch = Image.open(buf).convert("RGB")
        patch = ImageEnhance.Brightness(patch).enhance(float(rng.uniform(0.92, 1.08)))
        pa = np.asarray(patch, dtype=np.float32) + rng.normal(0, 2, (ph, pw, 3))
        patch = Image.fromarray(np.clip(pa, 0, 255).astype(np.uint8))
        dx, dy = int(rng.integers(-30, 30)), int(rng.integers(-20, 20))
        img.paste(patch, (int(np.clip(px + dx, 0, w - pw)), int(np.clip(py + dy, 0, h - ph))))
    return img


def make_demo(n_per_class=300):
    rng = np.random.default_rng(SEED)
    for label, fake in (("genuine", False), ("fake", True)):
        out = DATA / label
        out.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            img = synth_card(rng, fake)
            img.save(out / f"{label}_{i:04d}.jpg", "JPEG", quality=int(rng.integers(70, 96)))
    print(f"Created {n_per_class} genuine + {n_per_class} fake images in {DATA}")


# ----------------------------------------------------------------- dataset
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images():
    paths, labels = [], []
    for label, folder in enumerate(("genuine", "fake")):
        for p in sorted((DATA / folder).glob("*")):
            if p.suffix.lower() in EXTS:
                paths.append(p)
                labels.append(label)
    if not paths:
        sys.exit("No images found. Put images in data/genuine and data/fake, or run: python fake_id_detector.py make-demo")
    return paths, np.array(labels)


def split_indices(labels):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(labels))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=labels[rest], random_state=SEED)
    return tr, va, te


# ------------------------------------------------------------------- train
def train():
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                                 recall_score, roc_auc_score, roc_curve)
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    paths, y = list_images()
    print(f"Extracting features from {len(paths)} images ...")
    X = np.stack([extract_features(p) for p in paths])
    tr, va, te = split_indices(y)
    print(f"split -> train {len(tr)}, val {len(va)}, test {len(te)}")

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=SEED)),
    }
    metrics, plt_roc = {}, plt.figure(figsize=(5, 4))
    for name, model in models.items():
        model.fit(X[tr], y[tr])
        proba = model.predict_proba(X[te])[:, 1]
        pred = (proba >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], pred).ravel()
        metrics[name] = {
            "accuracy": accuracy_score(y[te], pred), "precision": precision_score(y[te], pred),
            "recall": recall_score(y[te], pred), "f1": f1_score(y[te], pred),
            "roc_auc": roc_auc_score(y[te], proba),
            "confusion": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        }
        fpr, tpr, _ = roc_curve(y[te], proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={metrics[name]['roc_auc']:.3f})")
        cv = cross_validate(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                            scoring=("accuracy", "recall", "roc_auc"))
        metrics[name]["cv_5fold"] = {k: [float(cv[f"test_{k}"].mean()), float(cv[f"test_{k}"].std())]
                                     for k in ("accuracy", "recall", "roc_auc")}
        joblib.dump(model, MODELS / ("random_forest.joblib" if "Forest" in name else "svm.joblib"))
        print(f"\n{name}: " + ", ".join(f"{k}={metrics[name][k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc")))
        print("  confusion:", metrics[name]["confusion"])
        print("  5-fold CV:", {k: f"{m:.3f}+-{s:.3f}" for k, (m, s) in metrics[name]["cv_5fold"].items()})

    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curve (test set)"); plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS / "roc_curve.png", dpi=150); plt.close()

    # confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for ax, (name, m) in zip(axes, metrics.items()):
        c = m["confusion"]; mat = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
        ax.imshow(mat, cmap="Blues"); ax.set_title(name)
        ax.set_xticks([0, 1], ["genuine", "fake"]); ax.set_yticks([0, 1], ["genuine", "fake"])
        ax.set_xlabel("predicted"); ax.set_ylabel("actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, mat[i, j], ha="center", va="center")
    plt.tight_layout(); plt.savefig(RESULTS / "confusion_matrices.png", dpi=150); plt.close()

    # feature importance (RF) grouped
    rf = models["Random Forest"]
    imp = rf.feature_importances_
    names = feature_names()
    groups = {g: 0.0 for g in FEATURE_GROUPS}
    for n, v in zip(names, imp):
        groups[n.split("_")[0]] += v
    metrics["feature_group_importance"] = {g: float(v) for g, v in groups.items()}
    top5 = [names[i] for i in np.argsort(imp)[::-1][:5]]
    metrics["top5_features"] = top5
    print("\nFeature group importance:", {g: f"{v*100:.1f}%" for g, v in groups.items()}, "\nTop-5:", top5)
    plt.figure(figsize=(5, 3.5)); plt.bar(groups.keys(), [v * 100 for v in groups.values()])
    plt.ylabel("importance (%)"); plt.title("Random Forest feature groups"); plt.tight_layout()
    plt.savefig(RESULTS / "feature_importance.png", dpi=150); plt.close()

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved models -> {MODELS}, metrics/plots -> {RESULTS}")


# --------------------------------------------------------------------- CNN
def train_cnn(epochs=5, batch=16, lr=1e-4):
    try:
        import torch, torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
        from torchvision import models, transforms
    except ImportError:
        sys.exit("PyTorch not installed. pip install torch torchvision")
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

    paths, y = list_images()
    tr, va, te = split_indices(y)
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    t_train = transforms.Compose([transforms.RandomRotation(5), transforms.ColorJitter(brightness=0.1),
                                  transforms.RandomAffine(0, translate=(0.03, 0.03)), transforms.ToTensor(), norm])
    t_eval = transforms.Compose([transforms.ToTensor(), norm])

    class DS(Dataset):
        def __init__(s, idx, tf): s.idx, s.tf = idx, tf
        def __len__(s): return len(s.idx)
        def __getitem__(s, i):
            j = s.idx[i]; return s.tf(load_rgb(paths[j])), int(y[j])

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception as e:
        print("Could not download pretrained weights (", e, ") -> training from scratch"); net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 2); net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr); lossf = nn.CrossEntropyLoss()
    dl = lambda idx, tf, sh: DataLoader(DS(idx, tf), batch_size=batch, shuffle=sh)
    tl, vl, el = dl(tr, t_train, True), dl(va, t_eval, False), dl(te, t_eval, False)

    def run(loader):
        net.eval(); P, T = [], []
        with torch.no_grad():
            for xb, yb in loader:
                P += torch.softmax(net(xb.to(dev)), 1)[:, 1].cpu().tolist(); T += yb.tolist()
        return np.array(P), np.array(T)

    best = 0
    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    for ep in range(epochs):
        net.train()
        for xb, yb in tl:
            opt.zero_grad(); loss = lossf(net(xb.to(dev)), yb.to(dev)); loss.backward(); opt.step()
        p, t = run(vl); acc = accuracy_score(t, p >= .5)
        print(f"epoch {ep+1}/{epochs} val acc {acc:.3f}")
        if acc >= best: best = acc; torch.save(net.state_dict(), MODELS / "resnet18.pt")
    net.load_state_dict(torch.load(MODELS / "resnet18.pt", map_location=dev))
    p, t = run(el); pred = p >= .5
    m = {"accuracy": accuracy_score(t, pred), "precision": precision_score(t, pred), "recall": recall_score(t, pred),
         "f1": f1_score(t, pred), "roc_auc": roc_auc_score(t, p)}
    print("ResNet-18 test:", {k: round(v, 3) for k, v in m.items()})
    f = RESULTS / "metrics.json"
    allm = json.loads(f.read_text()) if f.exists() else {}
    allm["ResNet-18"] = m; f.write_text(json.dumps(allm, indent=2))


# ----------------------------------------------------------------- predict
def predict(image_path, model="svm", threshold=0.5):
    """Return {'label': 'fake'|'genuine', 'fake_probability': float, 'confidence': float}."""
    import joblib
    f = MODELS / ("svm.joblib" if model == "svm" else "random_forest.joblib")
    if not f.exists():
        raise FileNotFoundError(f"{f} not found - run `python fake_id_detector.py train` first")
    clf = joblib.load(f)
    p = float(clf.predict_proba(extract_features(image_path)[None])[0, 1])
    label = "fake" if p >= threshold else "genuine"
    return {"label": label, "fake_probability": round(p, 4), "confidence": round(max(p, 1 - p), 4)}


# ------------------------------------------------------------- face match
def face_match(id_image, selfie, threshold=0.6):
    try:
        import torch
        from facenet_pytorch import MTCNN, InceptionResnetV1
    except ImportError:
        sys.exit("pip install facenet-pytorch  (needs torch)")
    mtcnn, net = MTCNN(image_size=160), InceptionResnetV1(pretrained="vggface2").eval()
    embs = []
    for p in (id_image, selfie):
        face = mtcnn(Image.open(p).convert("RGB"))
        if face is None:
            return {"match": False, "similarity": None, "note": f"no face found in {p}"}
        with torch.no_grad():
            embs.append(net(face.unsqueeze(0))[0].numpy())
    a, b = embs
    sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return {"match": sim >= threshold, "similarity": round(sim, 4),
            "note": "below threshold -> send to human review, do not auto-reject" if sim < threshold else "ok"}


# --------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("make-demo"); s.add_argument("--n", type=int, default=300)
    sub.add_parser("train")
    s = sub.add_parser("train-cnn"); s.add_argument("--epochs", type=int, default=5)
    s = sub.add_parser("predict"); s.add_argument("image"); s.add_argument("--model", choices=["svm", "rf"], default="svm")
    s = sub.add_parser("face-match"); s.add_argument("id_image"); s.add_argument("selfie")
    a = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED)
    if a.cmd == "make-demo": make_demo(a.n)
    elif a.cmd == "train": train()
    elif a.cmd == "train-cnn": train_cnn(a.epochs)
    elif a.cmd == "predict": print(json.dumps(predict(a.image, a.model), indent=2))
    elif a.cmd == "face-match": print(json.dumps(face_match(a.id_image, a.selfie), indent=2))


if __name__ == "__main__":
    main()
