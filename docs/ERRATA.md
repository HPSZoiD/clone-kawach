# ERRATA & RATIFICATIONS

## ERRATUM v1.2-1 (Ratified D6): FSM Streak Counter Reset
**Original Spec:** FSM transitions based on streak thresholds.
**Correction:** Streak counters (`bad`, `good`) MUST explicitly reset to `0` on EVERY level transition (e.g., GREEN->YELLOW, YELLOW->RED, RED->YELLOW).
**Reasoning:** Prevents "streak bleed-over" where a few bad chunks at the end of a GREEN state immediately trigger a RED state upon entering YELLOW, making the system overly aggressive and non-forgiving.
