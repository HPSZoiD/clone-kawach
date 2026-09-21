# Fits a 3-feature logistic prosody scorer on the calibration set, writes
# configs/l2_fallback.json, reports in-sample + leave-one-speaker-out.
# Usage: .venv\Scripts\python.exe scripts\fit_l2_fallback.py
import os, sys, json, math, re
import numpy as np, pandas as pd, librosa
sys.path.insert(0, os.getcwd())
from edge.vad import VadStream, _load_raw_model
from edge.chunker import Chunker
from training.features.prosody_extract import extract_prosody_features

TARGET_RMS = 0.05
FN12 = ["f0_mean","f0_std","f0_p95","voiced_frac","energy_mean","energy_std",
        "pauses_per_sec","mean_pause_ms","syll_per_sec","jitter","shimmer","hnr"]
USE = ["shimmer", "hnr", "voiced_frac", "f0_std", "pauses_per_sec"]
L2_REG, ITERS, LR = 1e-3, 3000, 0.5
ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/calibration"

_SPEAKER_MAP = {}
_mp = os.path.join("data", "calibration", "speaker_map.txt")
if os.path.exists(_mp):
    for line in open(_mp, encoding="utf-8"):
        line = line.strip()
        if line and "|" in line and not line.startswith("#"):
            n, t = line.split("|", 1)
            _SPEAKER_MAP[n.strip()] = t.strip()

def speaker_of(fn):
    base = os.path.splitext(fn)[0].strip()
    if base in _SPEAKER_MAP: return _SPEAKER_MAP[base]
    m = re.search(r'[sS](\d{1,2})', fn)
    return f"s{int(m.group(1)):02d}" if m else "s??"

def file_chunks(path, vad_model):
    y, _ = librosa.load(path, sr=16000, mono=True)
    r = float(np.sqrt(np.mean(y ** 2)))
    if len(y) < 16000 or r < 1e-4: return []
    y = np.clip(y * (TARGET_RMS / r), -1.0, 1.0).astype(np.float32)
    vs, ch = VadStream(model=vad_model), Chunker()
    out = []
    for s in range(0, len(y), 16000):
        f = y[s:s+16000]
        if len(f) < 16000: f = np.pad(f, (0, 16000-len(f))).astype(np.float32)
        out.extend(ch.append(f, vs.process(f)))
    return out

def collect(vad_model):
    rows = []
    for sub, label in (("real_wav", "real"), ("clone_wav", "synth")):
        d = os.path.join(ROOT, sub)
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".wav"): continue
            for c in file_chunks(os.path.join(d, fn), vad_model):
                f = extract_prosody_features(c, sr=16000)
                if f is None: continue
                f = np.asarray(f, float)
                if f.size != 12 or not np.all(np.isfinite(f)): continue
                rows.append(dict(file=fn, label=label,
                                 speaker=speaker_of(fn) if label == "real" else "s??",
                                 **{k: float(f[FN12.index(k)]) for k in USE}))
    return pd.DataFrame(rows)

def fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(ITERS):
        p = 1 / (1 + np.exp(-(Z @ w)))
        w -= LR * (Z.T @ (p - y) / len(y) + L2_REG * w)
    return mu, sd, w[:-1], w[-1]

def apply_(X, mu, sd, w, b):
    return 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b)))

def auc(y, p):
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    pos, neg = y == 1, y == 0
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))

def main():
    df = collect(_load_raw_model())
    X, y = df[USE].values, (df.label == "synth").astype(float).values
    assert (y == 0).sum() >= 100 and (y == 1).sum() >= 100, "not enough chunks"

    mu, sd, w, b = fit(X, y)
    df["p"] = apply_(X, mu, sd, w, b)
    real, syn = df[df.label == "real"], df[df.label == "synth"]
    print(f"in-sample: AUC={auc(y, df.p.values):.3f}")
    print(f"  real  p50={real.p.median():.3f} p95={real.p.quantile(0.95):.3f} p99={real.p.quantile(0.99):.3f}")
    print(f"  clone p50={syn.p.median():.3f} p10={syn.p.quantile(0.10):.3f}")

    aucs, dets, escs = [], [], []
    print("\nLOSO (hold out one real speaker; clones pooled):")
    for h in sorted(df[df.label == "real"].speaker.unique()):
        if h == "s??": continue
        tr = df[(df.label == "synth") | ((df.label == "real") & (df.speaker != h))]
        te = df[(df.label == "real") & (df.speaker == h)]
        mu2, sd2, w2, b2 = fit(tr[USE].values, (tr.label == "synth").astype(float).values)
        pr = apply_(te[USE].values, mu2, sd2, w2, b2)
        ps = apply_(syn[USE].values, mu2, sd2, w2, b2)
        a = auc(np.hstack([np.zeros(len(pr)), np.ones(len(ps))]), np.hstack([pr, ps]))
        thr = np.percentile(pr, 95)
        d, f = float((ps >= thr).mean()), float((pr >= thr).mean())
        aucs.append(a); dets.append(d); escs.append(f)
        print(f"  {h}: AUC={a:.3f}  clone-det@real-p95={d:.0%}  real-esc={f:.0%}")
    print(f"LOSO mean AUC={np.mean(aucs):.3f}  min AUC={np.min(aucs):.3f}  "
          f"mean det={np.mean(dets):.0%}  mean esc={np.mean(escs):.0%}")

    out = {"enabled": True, "mode": "fallback_v1", "features": USE,
           "means": mu.tolist(), "stds": sd.tolist(),
           "weights": w.tolist(), "bias": float(b),
           "trained_on": {"real_chunks": int((y == 0).sum()),
                          "synth_chunks": int((y == 1).sum())},
           "loso": {"mean_auc": float(np.mean(aucs)), "min_auc": float(np.min(aucs))}}
    os.makedirs("configs", exist_ok=True)
    with open("configs/l2_fallback.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote configs/l2_fallback.json")
    print("weights:", dict(zip(USE, [round(v, 3) for v in w])), "bias:", round(b, 3))

if __name__ == "__main__":
    main()
