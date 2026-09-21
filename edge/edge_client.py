# edge/edge_client.py
"""Phase 3 edge WebSocket client — streams ChunkResult to cloud, receives RiskUpdate.
Supports file-injection with real-time pacing (demo armor).
"""
import sys
import os
import asyncio
import argparse
import time
import yaml
import numpy as np
import websockets

from contracts.messages import ChunkResult, RiskUpdate, new_id, now_utc
from edge.capture import read_stream
from edge.vad import vad_gate, get_initial_state
from edge.chunker import Chunker
from edge.l1_acoustic import l1_score
from edge.l2_prosody import l2_score, calibrate_l2
from edge.l3_voiceprint import l3_embed, IdentityTracker


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_model_versions() -> dict:
    cfg = load_yaml("configs/models.yaml")
    return {
        "l1": cfg.get("l1", {}).get("pinned", {}).get("revision", "unknown"),
        "l3": cfg.get("l3", {}).get("source", "unknown"),
        "vad": cfg.get("vad", {}).get("version", "unknown"),
    }


async def stream_file(
    audio_file: str,
    server_url: str,
    session_id: str,
    profile: str,
    mode: str,
    realtime: bool,
):
    constants = load_yaml("configs/constants.yaml")
    hop_seconds = constants["hop_samples"] / constants["sample_rate"]  # 1.5s

    model_versions = load_model_versions()
    state = get_initial_state()
    chunker = Chunker()
    identity_tracker = IdentityTracker()
    chunk_id = 0

    ws_url = f"{server_url}/ws/{session_id}?profile={profile}&mode={mode}"
    print(f"[edge] Connecting to {ws_url}")
    print(f"[edge] Realtime pacing: {realtime} (hop={hop_seconds:.2f}s)")

    async with websockets.connect(ws_url) as ws:
        print(f"[edge] Connected. Streaming {audio_file}...")
        start_time = time.time()

        for frame in read_stream(audio_file):
            # VAD gate over 512-sample windows within this 1s frame
            is_speech = False
            for i in range(0, len(frame), constants["vad_window"]):
                window = frame[i:i + constants["vad_window"]]
                if len(window) == constants["vad_window"]:
                    speech, state = vad_gate(window, state)
                    if speech:
                        is_speech = True
                        break

            chunks = chunker.append(frame.astype(np.float32), is_speech)

            for chunk in chunks:
                chunk_id += 1
                # --- L1 (calibrated inside l1_score) ---
                p1 = l1_score(chunk)

                # --- L2 (raw -> calibrated, shared constant) ---
                try:
                    p2_raw = l2_score(chunk)
                except Exception as e:
                    print(f"[EDGE] L2 failed on chunk {chunk_id}: {e}")
                    p2_raw = None
                p2 = calibrate_l2(p2_raw)

                # --- skip / degrade (same contract as cloud path) ---
                if p1 is None and p2 is None:
                    continue
                if p1 is None:
                    p1 = p2
                elif p2 is None:
                    p2 = p1
                p1 = float(np.clip(p1, 0.0, 1.0))
                p2 = float(np.clip(p2, 0.0, 1.0))

                emb = l3_embed(chunk)
                sim = identity_tracker.update(emb) if emb is not None else None

                msg = ChunkResult(
                    session_id=session_id,
                    chunk_id=chunk_id,
                    ts=now_utc(),
                    p_synth=p1,
                    p_prosody=p2,
                    sim=sim,
                    model_versions=model_versions,
                )
                await ws.send(msg.model_dump_json())

                # Receive RiskUpdate
                response = await ws.recv()
                update = RiskUpdate.model_validate_json(response)
                elapsed = time.time() - start_time
                print(
                    f"[{elapsed:6.2f}s] chunk={update.chunk_id:3d} "
                    f"risk={update.risk:.3f} level={update.level:6s} "
                    f"actions={update.actions}"
                )

                # Real-time pacing so the demo meter moves naturally
                if realtime:
                    await asyncio.sleep(hop_seconds)

        print(f"[edge] Stream complete. {chunk_id} chunks sent.")


def main():
    parser = argparse.ArgumentParser(description="Edge WS client (file-inject mode)")
    parser.add_argument("audio_file", help="Path to audio file to stream")
    parser.add_argument("--server", default="ws://localhost:8000", help="Cloud WS server URL")
    parser.add_argument("--session-id", default=None, help="Session ID (auto-generated if omitted)")
    parser.add_argument("--profile", default="GENERAL_CALL", help="Profile name from profiles.yaml")
    parser.add_argument("--mode", default="A", choices=["A", "B"], help="Mode A (no identity) or B (with identity)")
    parser.add_argument("--realtime", action="store_true", help="Pace chunks at real-time speed (1.5s hop)")
    args = parser.parse_args()

    session_id = args.session_id or new_id()

    try:
        asyncio.run(stream_file(
            audio_file=args.audio_file,
            server_url=args.server,
            session_id=session_id,
            profile=args.profile,
            mode=args.mode,
            realtime=args.realtime,
        ))
    except KeyboardInterrupt:
        print("\n[edge] Interrupted.")
    except Exception as e:
        print(f"[edge] Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
