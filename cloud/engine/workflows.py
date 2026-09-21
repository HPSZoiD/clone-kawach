# cloud/engine/workflows.py
def get_actions(level: str, auto_block: bool) -> list[str]:
    """Foundation §5.5 — actions per risk level"""
    if level == "GREEN":
        return []
    elif level == "YELLOW":
        return ["banner", "optional_challenge"]
    elif level == "RED":
        actions = ["banner", "alert_sms", "step_up_auth", "challenge", "log_flag"]
        if auto_block:
            actions.append("block")
        return actions
    return []
