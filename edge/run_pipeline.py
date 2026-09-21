"""edge/run_pipeline.py — Phase 2 file-mode pipeline."""
import sys
import yaml
import numpy as np
from contracts.messages import ChunkResult, new_id, now_utc

from edge.capture import read_stream
from edge.vad import vad_gate, get_initial_state
from edge.chunker import Chunker
from edge.l1_acoustic import l1_score
from edge.l2_prosody import l2_score
from edge.l3_voiceprint import l3_embed

def load_models_config():
    with open("configs/models.yaml", "r") as f:
        return yaml.safe_load(f)

def process_audio(audio_file: str):
    session_id = new_id()
    chunk_id = 0
    state = get_initial_state()
    chunker = Chunker()
    session_embeds = []

    models_cfg = load_models_config()
    model_versions = {
        "l1": models_cfg["l1"]["pinned"].get("revision", "unknown") if "pinned" in models_cfg["l1"] else "unknown",
        "l3": models_cfg["l3"].get("source", "unknown"),
        "vad": models_cfg["vad"].get("version", "unknown")
    }

    session_embeds = []

    print(f"Processing {audio_file}...")
    for frame in read_stream(audio_file):
        is_speech = False
        for i in range(0, 16000, 512):
            window = frame[i:i+512]
            if len(window) == 512:
                speech, state = vad_gate(window, state)
                if speech:
                    is_speech = True
                    break

        if is_speech:
            chunks = chunker.append(frame.astype(np.float32), is_speech)
        else:
            chunks = chunker.append(np.array([], dtype=np.float32), is_speech)

        for chunk in chunks:
            chunk_id += 1
            p_synth = l1_score(chunk)
            p_prosody = l2_score(chunk)
            emb = l3_embed(chunk)
            session_embeds.append(emb)

            sim = None
            if len(session_embeds) > 1:
                mean_emb = np.mean(session_embeds[:-1], axis=0)
                norm_mean = np.linalg.norm(mean_emb)
                norm_curr = np.linalg.norm(emb)
                if norm_mean > 0 and norm_curr > 0:
                    sim = float(np.dot(mean_emb, emb) / (norm_mean * norm_curr))

            msg = ChunkResult(
                session_id=session_id,
                chunk_id=chunk_id,
                ts=now_utc(),
                p_synth=p_synth,
                p_prosody=p_prosody,
                sim=sim,
                model_versions=model_versions
            )
            print(msg.model_dump_json())

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m edge.run_pipeline <audio_file>")
        sys.exit(1)
    process_audio(sys.argv[1])
