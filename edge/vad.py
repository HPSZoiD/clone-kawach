# edge/vad.py — version-agnostic Silero VAD (v3 / v4 / v5 artifacts)
import numpy as np
import torch
import os

SR = 16000
WIN = 512   # window size @16kHz — valid for v3, v4 and v5


def _load_raw_model():
    """Load the Silero VAD artifact. Adapter handles every version automatically."""
    local_path = "models/silero_vad.jit"
    if os.path.exists(local_path):
        model = torch.jit.load(local_path)
    else:
        model, _ = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad')
    model.eval()
    return model


class _SileroAdapter:
    """Wraps any Silero VAD artifact; window_conf() always returns SPEECH
    probability. Conventions auto-detected once at construction:
      v3    : forward(x, sr, state) -> (conf, new_state), state external
      v4/v5 : forward(x, sr) -> tensor | dict, RNN state internal
    Polarity is normalized: 'no_speech_prob' dicts are inverted; raw-tensor
    outputs are probed with silence (speech-prob on silence ~ 0)."""

    def __init__(self, model):
        self.model = model
        self._tensor_inverted = False
        self.polarity_uncertain = False
        self._probe()
        self.reset()

    def _conf(self, out):
        if isinstance(out, dict):
            if "no_speech_prob" in out:
                return 1.0 - float(out["no_speech_prob"])
            for k in ("confidence", "speech_prob"):
                if k in out:
                    return float(out[k])
            raise RuntimeError(f"unknown Silero dict keys: {list(out)}")
        c = float(out.detach()) if hasattr(out, 'detach') else float(out)
        return 1.0 - c if self._tensor_inverted else c

    def _probe(self):
        zeros = torch.zeros(1, WIN, dtype=torch.float32)
        try:                                   # 1) v3 convention?
            st = torch.zeros(2, 1, 128)
            out = self.model(zeros, SR, st)
            if isinstance(out, (tuple, list)) and len(out) == 2:
                self.mode, self._shape = "v3", "2d"
                return
        except Exception:
            pass
        out = None                             # 2) v4/v5 convention
        for shape, w in (("2d", zeros), ("1d", zeros.squeeze(0))):
            try:
                out = self.model(w, SR)
                self.mode, self._shape = "new", shape
                break
            except Exception:
                continue
        if out is None:
            raise RuntimeError("Silero VAD artifact matches no known signature")
        if not isinstance(out, dict):          # 3) polarity probe on silence
            c = float(out.detach()) if hasattr(out, 'detach') else float(out)
            if c > 0.55:
                self._tensor_inverted = True       # silence scored HIGH -> no_speech_prob
            elif c > 0.35:
                self.polarity_uncertain = True     # ambiguous -> run vad_selfcheck!

    def reset(self):
        """MANDATORY at every session start for v4/v5: state lives in the model."""
        if getattr(self, "mode", None) == "v3":
            self.state = torch.zeros(2, 1, 128)
        else:
            for name in ("reset", "reset_states"):
                fn = getattr(self.model, name, None)
                if callable(fn):
                    try:
                        fn()
                        return
                    except Exception:
                        pass

    def window_conf(self, w512: np.ndarray) -> float:
        t = torch.from_numpy(np.ascontiguousarray(w512, dtype=np.float32))
        if self._shape == "2d":
            t = t.unsqueeze(0)
        if self.mode == "v3":
            out = self.model(t, SR, self.state)
            self.state = out[1]
            return float(out[0].detach())
        return self._conf(self.model(t, SR))


class VadStream:
    """One instance PER SESSION, owning its own model instance: v4/v5 keep
    RNN state inside the model, so a shared model bleeds state across
    sessions and races across concurrent request threads.
    Feed 16000-sample frames. Returns True iff >=30% of 512-sample windows
    are speech (BUG-06). Carries the 512-sample remainder (BUG-05)."""

    def __init__(self, model=None):
        self.adapter = _SileroAdapter(model if model is not None else _load_raw_model())
        self._rem = np.zeros(0, dtype=np.float32)
        self.last_confs = []

    def process(self, frame16000: np.ndarray) -> bool:
        buf = np.concatenate([self._rem, np.asarray(frame16000, dtype=np.float32)])
        n = len(buf) // WIN
        confs = [self.adapter.window_conf(buf[i * WIN:(i + 1) * WIN]) for i in range(n)]
        self._rem = buf[n * WIN:]
        self.last_confs = confs
        return sum(c > 0.5 for c in confs) >= 0.30 * max(len(confs), 1)


def get_initial_state():
    """Returns None — state is internal to the adapter for v4/v5."""
    return None
