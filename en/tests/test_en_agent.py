from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

AGENT_PATH = Path(__file__).resolve().parents[1] / "agent" / "qwen4_max_astra_agent_en.py"


def load_agent():
    spec = importlib.util.spec_from_file_location("qwen4_max_astra_agent_en", AGENT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    a = load_agent()
    # 1. Static KV-safe English system prompt
    sp1 = a.build_system_prompt(False)
    sp2 = a.build_system_prompt(True)
    assert sp1 == a.build_system_prompt(False), "System prompt must be constant"
    assert "Anti-Sycophancy" in sp1 and "Epistemic" in sp1, "Missing Cognition 3.5 directives"
    assert "繁體中文" not in sp1, "English edition prompt should not mandate Traditional Chinese"
    assert a.est_tokens(sp2) < 1850, f"English system prompt too large: {a.est_tokens(sp2)} tok"

    # 2. Default model & S2T disabled by default for global English edition
    assert "en" in a.DEFAULT_MODEL.lower(), f"Unexpected DEFAULT_MODEL: {a.DEFAULT_MODEL}"
    sess = a.StrataSession("t1", ".", "http://127.0.0.1:28100", "k", a.DEFAULT_MODEL)
    assert a.s2t_wanted(sess) is False, "S2T must default to off in English Edition"

    # 3. Modes & Critical Regime Classification
    for m in ("balanced", "critic", "research-tidy", "uncensored"):
        assert m in a.MODES, f"Missing mode {m}"
    assert a._classify_task_regime("Write a python def merge_intervals(a)") == "precision"
    assert a._classify_task_regime("Please critique this pricing proposal and fact-check my assumptions") == "critical"
    assert a._classify_task_regime("Tell me about the history of the London Underground") == "balanced"

    # 4. Dual-stage Basalt sampling for critic & critical regime
    s_crit = a._sampling_for("critic", "high", regime="balanced", is_basalt=True)
    assert s_crit["thinking_temperature"] == 0.76 and s_crit["temperature"] == 0.28
    s_reg = a._sampling_for("balanced", "high", regime="critical", is_basalt=True)
    assert s_reg["thinking_temperature"] == 0.75 and s_reg["temperature"] == 0.28

    # 5. DeepConf online verification works identically
    dc_ok = a.compute_deepconf([{"token": "ok", "logprob": -0.05}] * 18)
    dc_low = a.compute_deepconf([{"token": "uh", "logprob": -2.1}] * 20)
    assert dc_ok["action"] == "accept" and dc_low["action"] == "escalate"

    print(
        f"[PASS] English Edition Cognition 3.5 Agent tests passed! "
        f"(prompt≈{a.est_tokens(sp2)} tok, modes={list(a.MODES.keys())})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
