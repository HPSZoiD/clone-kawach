# cloud/engine/challenge.py
import random
import re
import numpy as np

def generate_nonce() -> str:
    """Generate 5 random digits."""
    return "".join(str(random.randint(0, 9)) for _ in range(5))

def normalize_text(text: str) -> str:
    """Extract digits from ASR text for comparison."""
    return re.sub(r"\D", "", text)

def edit_distance(a: str, b: str) -> int:
    """Small DP edit distance for fuzzy matching (BUG-25)."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j-1] + 1, prev + (0 if a[i-1] == b[j-1] else 1))
            prev = temp
    return dp[n]

def content_risk(asr_text: str, nonce: str) -> float:
    """BUG-25: Fuzzy match instead of exact match."""
    def _norm(s):
        return re.sub(r"[^a-z0-9]", "", s.lower()).strip()
    return 0.0 if edit_distance(_norm(asr_text), _norm(nonce)) <= 2 else 1.0

def evaluate_challenge(
    nonce: str,
    onset_ms: float,
    asr_text: str | None,
    p_synth_chunks: list[float],
    prior_onsets_ms: list[float] | None = None
) -> dict:
    """
    Foundation §5.4 Challenge-response evaluation.
    latency_risk  = clamp((onset_ms-baseline-300)/600, 0, 1)
    content_risk  = 0 if fuzzy_match(asr(response),nonce)<=2 else 1
    spoof_risk    = mean(p_synth over response chunks)
    challenge_risk = 0.3*latency + 0.3*content + 0.4*spoof
    """
    # 1. Latency risk (BUG-26: subtract session baseline)
    if prior_onsets_ms and len(prior_onsets_ms) >= 2:
        baseline = float(np.median(prior_onsets_ms))
    else:
        baseline = 0.0
    latency_risk = max(0.0, min(1.0, (onset_ms - baseline - 300.0) / 600.0))

    # 2. Content risk (BUG-25: fuzzy match)
    if asr_text is not None:
        c_risk = content_risk(asr_text, nonce)
    else:
        c_risk = 0.5

    # 3. Spoof risk (BUG-27: guard against empty list)
    spoof_risk = float(np.mean(p_synth_chunks)) if len(p_synth_chunks) > 0 else 0.0

    # 4. Total challenge risk
    challenge_risk = (0.3 * latency_risk) + (0.3 * c_risk) + (0.4 * spoof_risk)

    force_red = challenge_risk > 0.6
    actions = ["step_up_auth", "block"] if force_red else []

    return {
        "nonce": nonce,
        "latency_risk": round(latency_risk, 4),
        "content_risk": round(c_risk, 4),
        "spoof_risk": round(spoof_risk, 4),
        "challenge_risk": round(challenge_risk, 4),
        "force_red": force_red,
        "actions": actions,
        "asr_used": asr_text is not None
    }
