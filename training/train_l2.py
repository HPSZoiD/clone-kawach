"""
L2 Prosody XGBoost training per FOUNDATION §10.
Uses ASVspoof2019 LA train/dev + clone_train data.
Output: models/l2_xgb.json
"""
import numpy as np
import soundfile as sf
import json
import os
import sys
import yaml
from pathlib import Path

import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from training.features.prosody_extract import extract_prosody_features


def load_config():
    with open(PROJECT_ROOT / "configs/constants.yaml") as f:
        return yaml.safe_load(f)


def parse_asvspoof_protocol(proto_path: str) -> list:
    """Parse ASVspoof protocol file → list of (file_id, label)."""
    entries = []
    with open(proto_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                file_id = parts[1]
                label = parts[4]
                entries.append((file_id, label))
    return entries


def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load audio file, return mono float32."""
    audio, sr = sf.read(path, dtype='float32')
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != target_sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio


def extract_features_from_file(path: str, sr: int = 16000) -> np.ndarray:
    """Extract 12-dim prosody features from a single audio file."""
    try:
        audio = load_audio(path, sr)
        return extract_prosody_features(audio, sr)
    except Exception as e:
        print(f"  [WARN] Failed to extract from {path}: {e}")
        return np.zeros(12, dtype=np.float32)


def build_training_set(max_bona: int = 500, max_spoof: int = 500, include_clones: bool = True):
    """
    Build balanced training set from ASVspoof train + clone_train.
    Returns (features, labels) where label=1 is spoof.
    """
    features = []
    labels = []

    proto_dir = PROJECT_ROOT / "data/asvspoof2019/LA/ASVspoof2019_LA_cm_protocols"
    train_proto = None
    for f in proto_dir.glob("*train*"):
        train_proto = f
        break

    if train_proto is None:
        print("[ERROR] No ASVspoof train protocol found!")
        return None, None

    audio_dir = PROJECT_ROOT / "data/asvspoof2019/LA/ASVspoof2019_LA_train/flac"
    entries = parse_asvspoof_protocol(str(train_proto))

    bona_files = [(fid, audio_dir / f"{fid}.flac") for fid, lab in entries if lab == "bonafide"]
    spoof_files = [(fid, audio_dir / f"{fid}.flac") for fid, lab in entries if lab == "spoof"]

    np.random.seed(42)
    bona_sample = bona_files[:max_bona] if len(bona_files) > max_bona else bona_files
    spoof_sample = spoof_files[:max_spoof] if len(spoof_files) > max_spoof else spoof_files
    np.random.shuffle(bona_sample)
    np.random.shuffle(spoof_sample)

    print(f"ASVspoof train: {len(bona_sample)} bona, {len(spoof_sample)} spoof")

    for i, (fid, path) in enumerate(bona_sample):
        if i % 100 == 0:
            print(f"  Bona {i}/{len(bona_sample)}...")
        feat = extract_features_from_file(str(path))
        features.append(feat)
        labels.append(0)

    for i, (fid, path) in enumerate(spoof_sample):
        if i % 100 == 0:
            print(f"  Spoof {i}/{len(spoof_sample)}...")
        feat = extract_features_from_file(str(path))
        features.append(feat)
        labels.append(1)

    if include_clones:
        clone_dir = PROJECT_ROOT / "data/channel/clone_train"
        clone_manifest = clone_dir / "manifest.json"
        if clone_manifest.exists():
            with open(clone_manifest) as f:
                manifest_data = json.load(f)
            clones = manifest_data.get("entries", manifest_data) if isinstance(manifest_data, dict) else manifest_data
            print(f"Clone train: {len(clones)} clones")
            for i, item in enumerate(clones):
                if i % 50 == 0:
                    print(f"  Clone {i}/{len(clones)}...")
                path = PROJECT_ROOT / item["path"]
                feat = extract_features_from_file(str(path))
                features.append(feat)
                labels.append(1)

    return np.array(features), np.array(labels)


def evaluate_on_dev(model, max_eval: int = 200):
    """Evaluate trained model on ASVspoof dev split."""
    proto_dir = PROJECT_ROOT / "data/asvspoof2019/LA/ASVspoof2019_LA_cm_protocols"
    dev_proto = None
    for f in proto_dir.glob("*dev*"):
        dev_proto = f
        break

    if dev_proto is None:
        print("[WARN] No dev protocol found, skipping eval")
        return None

    audio_dir = PROJECT_ROOT / "data/asvspoof2019/LA/ASVspoof2019_LA_dev/flac"
    entries = parse_asvspoof_protocol(str(dev_proto))

    bona_files = [(fid, audio_dir / f"{fid}.flac") for fid, lab in entries if lab == "bonafide"]
    spoof_files = [(fid, audio_dir / f"{fid}.flac") for fid, lab in entries if lab == "spoof"]

    np.random.seed(123)
    n_each = max_eval // 2
    bona_eval = bona_files[:n_each]
    spoof_eval = spoof_files[:n_each]
    np.random.shuffle(bona_eval)
    np.random.shuffle(spoof_eval)

    print(f"\nEvaluating on ASVspoof dev: {len(bona_eval)} bona, {len(spoof_eval)} spoof")

    features = []
    labels = []

    for fid, path in bona_eval:
        feat = extract_features_from_file(str(path))
        features.append(feat)
        labels.append(0)

    for fid, path in spoof_eval:
        feat = extract_features_from_file(str(path))
        features.append(feat)
        labels.append(1)

    X_eval = np.array(features)
    y_eval = np.array(labels)

    y_pred = model.predict(X_eval)
    acc = accuracy_score(y_eval, y_pred)
    print(f"\nDev Accuracy: {acc:.4f}")
    print(classification_report(y_eval, y_pred, target_names=["bonafide", "spoof"]))
    return acc


def train():
    """Main training loop."""
    print("=" * 60)
    print("L2 PROSODY XGBOOST TRAINING")
    print("=" * 60)

    print("\n[1/4] Extracting features...")
    X, y = build_training_set(max_bona=500, max_spoof=500, include_clones=True)

    if X is None:
        print("[FATAL] Could not build training set")
        return

    print(f"\nTotal samples: {len(X)} (bona={np.sum(y==0)}, spoof={np.sum(y==1)})")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n[2/4] Training XGBoost...")
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        use_label_encoder=False
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    y_val_pred = model.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    print(f"\nValidation Accuracy: {val_acc:.4f}")
    print(classification_report(y_val, y_val_pred, target_names=["bonafide", "spoof"]))

    print("\n[3/4] Feature Importances:")
    feature_names = [
        "f0_mean", "f0_std", "f0_p95", "voiced_fraction",
        "energy_mean", "energy_std",
        "pauses_per_sec", "mean_pause_ms",
        "syllables_per_sec",
        "jitter", "shimmer", "hnr"
    ]
    importances = model.feature_importances_
    for name, imp in sorted(zip(feature_names, importances), key=lambda x: -x[1]):
        print(f"  {name:20s}: {imp:.4f}")

    print("\n[4/4] Dev set evaluation...")
    dev_acc = evaluate_on_dev(model)

    model_path = PROJECT_ROOT / "models/l2_xgb.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    print(f"\nModel saved to: {model_path}")

    meta = {
        "feature_names": feature_names,
        "n_features": 12,
        "val_accuracy": float(val_acc),
        "dev_accuracy": float(dev_acc) if dev_acc else None,
        "n_train_samples": len(X),
    }
    meta_path = PROJECT_ROOT / "models/l2_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved to: {meta_path}")

    return val_acc, dev_acc


if __name__ == "__main__":
    train()
