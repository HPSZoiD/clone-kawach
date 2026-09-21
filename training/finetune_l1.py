"""1.F.4 v2 — feature-cache trainer (post INCIDENT-2). No DataLoader, no per-step I/O/fe.
Train rows come from data/cache/feat_train.json (fp16 memmap shard), oversampling by
index duplication, dev/holdout eval from cached shards. Semantics otherwise as v1."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from training.eval.metrics import eer  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_shard(name: str):
    cfg = yaml.safe_load((REPO / "configs" / "finetune.yaml").read_text(encoding="utf-8"))["phase1f"]
    man = json.loads((REPO / cfg["paths"]["cache_dir"] / f"feat_{name}.json")
                     .read_text(encoding="utf-8"))
    shard = np.memmap(str(REPO / man["shard"]), dtype=np.float16, mode="r",
                      shape=tuple(man["shape"]))
    return shard, man["rows"]


def main() -> int:
    cfg = yaml.safe_load((REPO / "configs" / "finetune.yaml").read_text(encoding="utf-8"))["phase1f"]
    models_cfg = yaml.safe_load((REPO / "configs" / "models.yaml").read_text(encoding="utf-8"))
    pinned = models_cfg["l1"]["pinned"]
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    from transformers import AutoModelForAudioClassification
    kw = {"revision": pinned["revision"]} if pinned.get("revision") else {}
    model = AutoModelForAudioClassification.from_pretrained(pinned["model_id"], **kw).to("cuda")
    id2label = dict(model.config.id2label)
    spoof_idx = int(pinned["spoof_idx"])
    other_idx = 1 - spoof_idx
    print(f"base={pinned['model_id']} spoof_idx={spoof_idx} id2label={id2label}")

    shard, rows = load_shard("train")
    dev_shard, dev_rows = load_shard("dev")
    hold_shard, hold_rows = load_shard("holdout")
    print(f"shards: train={shard.shape} dev={dev_shard.shape} hold={hold_shard.shape}")

    expanded = []
    for r in rows:
        expanded.extend([r] * int(cfg["oversample"].get(r["group"], 1)))
    batch = int(cfg["train"]["batch"])
    steps_per_epoch = len(expanded) // batch
    total_steps = steps_per_epoch * int(cfg["train"]["epochs"])
    print(f"expanded={len(expanded)} steps/epoch={steps_per_epoch} total={total_steps}")

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]),
                            weight_decay=float(cfg["train"]["weight_decay"]))
    warm = int(cfg["train"]["warmup_steps"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm
        else max(0.0, (total_steps - s) / max(1, total_steps - warm)))

    def batch_scores(sh, rws, bs=16):
        model.eval()
        out = []
        with torch.inference_mode():
            for i in range(0, len(rws), bs):
                idx = [r["shard_idx"] for r in rws[i:i + bs]]
                x = torch.from_numpy(np.stack([sh[j] for j in idx])).float().to("cuda")
                p = torch.softmax(model(input_values=x).logits.float(), dim=-1)[:, spoof_idx]
                out.extend(p.tolist())
        model.train()
        return out

    def dev_eval() -> dict:
        torch.cuda.empty_cache()
        scores = batch_scores(dev_shard, dev_rows)
        torch.cuda.empty_cache()
        per = {}
        for r, s in zip(dev_rows, scores):
            per.setdefault(r["utt"], {"label": r["label"], "s": []})["s"].append(s)
        bona = [float(np.mean(v["s"])) for v in per.values() if v["label"] == "bonafide"]
        spoof = [float(np.mean(v["s"])) for v in per.values() if v["label"] == "spoof"]
        e, thr = eer(bona, spoof)
        hold = None
        if hold_rows:
            hsc = batch_scores(hold_shard, hold_rows)
            hold = round(float(np.mean(hsc)), 4)
        return {"dev_chunk_eer": round(float(e), 4), "dev_threshold": round(float(thr), 4),
                "holdout_channel_bona_mean": hold}

    out_dir = REPO / cfg["paths"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    best, no_improve, history = 1e9, 0, []

    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        t0 = time.perf_counter()
        model.train()
        order = rng.permutation(len(expanded))
        losses = []

        for b in range(steps_per_epoch):
            sel = [expanded[i] for i in order[b * batch:(b + 1) * batch]]
            td = time.perf_counter()
            x = torch.from_numpy(np.stack([shard[r["shard_idx"]] for r in sel])).float().to("cuda")
            lab = torch.tensor([spoof_idx if r["label"] == "spoof" else other_idx for r in sel],
                               device="cuda")
            td = time.perf_counter() - td

            tg = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(
                    model(input_values=x).logits.float(), lab)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["grad_clip"]))
            opt.step()
            sched.step()
            tg = time.perf_counter() - tg

            losses.append(float(loss.item()))
            if (b + 1) % 200 == 0:
                torch.cuda.empty_cache()
            if (b + 1) % 25 == 0 or (b < 20 and epoch == 1):
                import time as _t
                print(f"  ep{epoch} {b + 1}/{steps_per_epoch} loss={np.mean(losses[-25:]):.4f} "
                      f"data={td * 1000:.0f}ms gpu={tg * 1000:.0f}ms "
                      f"wall={_t.strftime('%H:%M:%S')}", flush=True)

        if not all(np.isfinite(losses)):
            print("FAIL: NaN/inf loss — STOP", file=sys.stderr)
            return 4

        m = dev_eval()
        m.update({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
                  "epoch_time_s": round(time.perf_counter() - t0, 1)})
        history.append(m)
        print(json.dumps(m), flush=True)

        if m["dev_chunk_eer"] < best - 1e-4:
            best, no_improve = m["dev_chunk_eer"], 0
            model.save_pretrained(str(out_dir))
            print(f"  new best -> saved (dev_chunk_eer={best})")
        else:
            no_improve += 1
            if no_improve >= int(cfg["train"]["patience_epochs"]):
                print("early stop (patience)")
                break

    wfile = next(((out_dir / n) for n in ("model.safetensors", "pytorch_model.bin") if (out_dir / n).exists()), None)
    if wfile is None or not wfile.exists():
        print("FAIL: no saved weights", file=sys.stderr)
        return 4
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base": pinned,
        "id2label": id2label,
        "spoof_idx": spoof_idx,
        "seed": seed,
        "history": history,
        "best_dev_chunk_eer": best,
        "weights_sha256": sha256_file(wfile),
        "config": cfg,
        "cache": {"train_rows": len(rows), "expanded_rows": len(expanded)}}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    print(f"done. best_dev_chunk_eer={best} out={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
