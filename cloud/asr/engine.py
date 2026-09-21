import os
import re
import tempfile
from faster_whisper import WhisperModel
from transformers import pipeline

KEYWORD_LEXICON = ["urgent", "immediately", "don't tell", "secret", "transfer now", "right away"]

class ASREngine:
    def __init__(self):
        self.model = None
        self.backend = "none"
        try:
            self.model = WhisperModel("small", device="cpu", compute_type="int8")
            self.backend = "faster-whisper"
            print("ASR: Loaded faster-whisper small (int8).")
        except Exception as e:
            print(f"ASR: faster-whisper failed ({e}). Falling back to transformers fp16.")
            try:
                self.model = pipeline(
                    "automatic-speech-recognition", 
                    model="openai/whisper-small", 
                    device="cpu"
                )
                self.backend = "transformers"
                print("ASR: Loaded transformers whisper-small.")
            except Exception as e2:
                print(f"ASR: transformers failed ({e2}). ASR disabled.")

    def transcribe(self, audio_bytes: bytes) -> str:
        if self.backend == "none":
            return ""
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            temp_path = f.name
            
        try:
            if self.backend == "faster-whisper":
                segments, info = self.model.transcribe(temp_path, beam_size=5)
                text = "".join([segment.text for segment in segments]).strip()
            else:
                result = self.model(temp_path)
                text = result["text"].strip()
            return text
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    @staticmethod
    def normalize_nonce(text: str) -> str:
        return re.sub(r'\D', '', text)

    @staticmethod
    def scan_keywords(text: str) -> list[str]:
        text_lower = text.lower()
        return [k for k in KEYWORD_LEXICON if k in text_lower]

asr_engine = ASREngine()
