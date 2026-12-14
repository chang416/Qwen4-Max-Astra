"""Unit tests for Cognition 3.0 upgrades in strata-acp-agent.py (pure CPU, no GPU required)."""
from __future__ import annotations

import importlib.util, math, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT_PATH = ROOT / "agent" / "qwen4_max_astra_agent.py"
spec = importlib.util.spec_from_file_location("strata_acp_agent", str(AGENT_PATH))
a = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(a)


def test_dual_stage_thinking_temperature():
    s_prec = a._sampling_for("balanced", "high", regime="precision", is_basalt=True)
    assert s_prec["thinking_temperature"] == 0.72, s_prec
    assert s_prec["temperature"] == 0.18, s_prec
    assert s_prec["min_p"] == 0.04, s_prec
    assert "dynatemp_min" not in s_prec

    s_bal = a._sampling_for("balanced", "high", regime="balanced", is_basalt=True)
    assert s_bal["thinking_temperature"] == 0.85, s_bal
    assert s_bal["temperature"] == 0.55, s_bal

    s_off = a._sampling_for("balanced", "off", regime="precision", is_basalt=True)
    assert "thinking_temperature" not in s_off

    # Non-Basalt fallback retains backward-compatible behavior
    s_legacy = a._sampling_for("balanced", "high", regime="precision", is_basalt=False)
    assert "thinking_temperature" not in s_legacy and s_legacy["temperature"] == 0.55

    lens_s = a._lens_sampling(a.SUPERHIGH_LENSES[2], True, is_basalt=True)
    assert lens_s["thinking_temperature"] == 0.92 and lens_s["temperature"] < 0.45
    print("[PASS] dual-stage thinking_temperature")


def test_self_certainty_and_deepconf():
    sharp = [{"token": "x", "logprob": -0.01, "top_logprobs": [{"token": "x", "logprob": -0.01}, {"token": "y", "logprob": -6.0}, {"token": "z", "logprob": -8.0}]}] * 8
    flat = [{"token": "x", "logprob": -1.1, "top_logprobs": [{"token": "x", "logprob": -1.1}, {"token": "y", "logprob": -1.1}, {"token": "z", "logprob": -1.1}]}] * 8
    sc_sharp = a.compute_self_certainty(sharp)
    sc_flat = a.compute_self_certainty(flat)
    assert sc_sharp > sc_flat + 1.0, (sc_sharp, sc_flat)
    dc = a.compute_deepconf(sharp)
    assert dc["self_certainty"] == round(sc_sharp, 4)
    print(f"[PASS] self_certainty: sharp={sc_sharp:.3f} > flat={sc_flat:.3f}")


def test_online_reasoning_monitor():
    # 1. EAT low-entropy stagnation after min_tokens
    mon_eat = a.OnlineReasoningMonitor(window=32, min_tokens=256)
    low_ent_entry = {
        "token": "ok",
        "logprob": -0.001,
        "top_logprobs": [{"token": "ok", "logprob": -0.001}, {"token": "no", "logprob": -9.0}],
    }
    trig = None
    for _ in range(15):
        trig = mon_eat.feed([low_ent_entry] * 32)
        if trig:
            break
    assert trig == "eat_converged", f"expected eat_converged, got {trig}"

    # 2. DeepConf collapse on sustained very low logprob
    mon_col = a.OnlineReasoningMonitor(window=32, min_tokens=256)
    col_entry = {
        "token": "uh",
        "logprob": -2.1,
        "top_logprobs": [{"token": "uh", "logprob": -1.5}, {"token": "hm", "logprob": -1.6}],
    }
    trig2 = None
    for i in range(15):
        trig2 = mon_col.feed([{**col_entry, "token": f"tok_{i}_{j}"} for j in range(32)])
        if trig2:
            break
    assert trig2 == "deepconf_collapse", f"expected deepconf_collapse, got {trig2}"

    # 3. Healthy varied reasoning must NOT trigger early stop
    mon_ok = a.OnlineReasoningMonitor(window=32, min_tokens=256)
    for i in range(15):
        batch = [{
            "token": f"step_{i}_{j}",
            "logprob": -0.35,
            "top_logprobs": [{"token": "a", "logprob": -0.35}, {"token": "b", "logprob": -1.5}],
        } for j in range(32)]
        assert mon_ok.feed(batch) is None
    print("[PASS] OnlineReasoningMonitor: eat_converged, deepconf_collapse, healthy pass")


def test_tool_call_uq_gate():
    calls = [{"id": "c1", "name": "write_file", "arguments": '{"path": "guessed_file.py", "content": "x"}'}]
    # Low-confidence tight-margin token in argument value -> BLOCK
    lp_bad = [{"index": 0, "content": [
        {"token": '{"', "logprob": -0.01},
        {"token": "path", "logprob": -0.02},
        {"token": '": "', "logprob": -0.01},
        {"token": "guessed", "logprob": -2.4, "top_logprobs": [{"token": "guessed", "logprob": -2.4}, {"token": "real", "logprob": -2.5}]},
        {"token": '_file.py"}', "logprob": -0.1},
    ]}]
    hit = a.inspect_tool_call_uq(calls, lp_bad)
    assert hit is not None and hit[0] == "write_file" and hit[1] == "guessed", hit

    # Low-confidence but wide top1-top2 margin -> ALLOW (clear winner)
    lp_clear = [{"index": 0, "content": [
        {"token": '{"path": "', "logprob": -0.01},
        {"token": "guessed", "logprob": -2.0, "top_logprobs": [{"token": "guessed", "logprob": -2.0}, {"token": "other", "logprob": -3.1}]},
    ]}]
    assert a.inspect_tool_call_uq(calls, lp_clear) is None

    # Read-only safe tool -> never blocked
    ro_calls = [{"id": "c2", "name": "read_file", "arguments": '{"path": "x.py"}'}]
    assert a.inspect_tool_call_uq(ro_calls, lp_bad) is None

    # edit_file code body variable name (e.g. "ny" in new_string) -> MUST NOT be falsely blocked
    edit_calls = [{"id": "c3", "name": "edit_file", "arguments": '{"path": "build.py", "old_string": "a", "new_string": "ny = 1"}'}]
    lp_code_var = [{"index": 0, "content": [
        {"token": '{"path": "build.py", "old_string": "a", "new_string": "', "logprob": -0.01},
        {"token": "ny", "logprob": -2.4, "top_logprobs": [{"token": "ny", "logprob": -2.4}, {"token": "nz", "logprob": -2.45}]},
        {"token": ' = 1"}', "logprob": -0.02},
    ]}]
    assert a.inspect_tool_call_uq(edit_calls, lp_code_var) is None
    print("[PASS] Function-Calling UQ gate (including code-body exemption)")


def test_tool_image_pruning_and_mtime_dedupe():
    hist = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,USER"}}]},
        {"role": "user", "_tool_media": True, "content": [{"type": "text", "text": "t1"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG1"}}]},
        {"role": "user", "_tool_media": True, "content": [{"type": "text", "text": "t2"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG2"}}]},
        {"role": "user", "_tool_media": True, "content": [{"type": "text", "text": "t3"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG3"}}]},
        {"role": "user", "_tool_media": True, "content": [{"type": "text", "text": "t4"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG4"}}]},
    ]
    dropped = a.prune_old_tool_images(hist, keep=2)
    assert dropped == 2, dropped
    # User-uploaded image untouched; oldest 2 tool images replaced; newest 2 preserved
    assert hist[0]["content"][0]["type"] == "image_url"
    assert hist[1]["content"][1]["type"] == "text"
    assert hist[2]["content"][1]["type"] == "text"
    assert hist[3]["content"][1]["type"] == "image_url"
    assert hist[4]["content"][1]["type"] == "image_url"

    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "preview.png"
        fp.write_bytes(b"v1")
        k1 = a._tool_dedupe_key(td, "read_file", {"path": str(fp)})
        fp.write_bytes(b"version_2_longer")
        k2 = a._tool_dedupe_key(td, "read_file", {"path": str(fp)})
        assert k1 != k2, (k1, k2)
    print("[PASS] tool image pruning & mtime-aware read_file dedupe")


def test_tactical_playbook_kv_safe():
    with tempfile.TemporaryDirectory() as td:
        dbp = Path(td) / "playbook.db"
        pb = a.TacticalPlaybook(dbp)
        n = pb.apply_ops([
            {"op": "ADD", "scope": "myproj", "kind": "pitfall", "title": "PowerShell UTF8", "rule": "Windows PowerShell 5.1 寫 JSON 避免 Set-Content 產生 BOM，改用 Python"},
            {"op": "ADD", "scope": "global", "kind": "tip", "title": "pytest 指令", "rule": "先執行 pytest -q 確認單元測試再改動"},
        ], "myproj")
        assert n == 2
        # Deduplication increments helpful instead of duplicating
        pb.apply_ops([{"op": "ADD", "scope": "myproj", "kind": "pitfall", "title": "PowerShell UTF8", "rule": "Windows PowerShell 5.1 改用 Python 寫 UTF-8 無 BOM"}], "myproj")
        hits = pb.retrieve("PowerShell JSON BOM 編碼錯誤", "myproj", limit=3, max_chars=320)
        assert len(hits) == 1 and hits[0]["helpful"] == 2 and "無 BOM" in hits[0]["rule"], hits
        # Harmful rule is filtered out when harmful >= helpful
        pb.apply_ops([{"op": "INC_HARMFUL", "id": hits[0]["id"]}, {"op": "INC_HARMFUL", "id": hits[0]["id"]}], "myproj")
        hits2 = pb.retrieve("PowerShell JSON BOM", "myproj")
        assert hits2 == [], hits2
        # Verify SYSTEM_PROMPT_CORE untouched
        assert "本機經驗備忘" not in a.SYSTEM_PROMPT_CORE
    print("[PASS] TacticalPlaybook SQLite+FTS5 + KV-safe isolation")


def test_pairwise_prompt_and_sandbox_fix():
    p = a.superhigh_pairwise_prompt(
        {"id": "A", "lens": "Spec", "content": "def f(x): return x+1", "deepconf": {"self_certainty": 2.1, "tail_lp": -0.1}},
        {"id": "B", "lens": "Edge", "content": "def f(x): return x+2", "deepconf": {"self_certainty": 1.2, "tail_lp": -0.4}},
        "分歧輸入實測：f(0) -> 候選 A=1, 候選 B=2",
    )
    assert "選項 A" in p and "選項 B" in p and "分歧輸入實測" in p
    # Check source fix for _run_py_sandbox
    src = AGENT_PATH.read_text(encoding="utf-8")
    assert 'return False, "blocked unsafe code"' in src
    assert 'return False, "empty code"' in src
    print("[PASS] V1-Infer pairwise prompt + _run_py_sandbox bug fix verified")


if __name__ == "__main__":
    test_dual_stage_thinking_temperature()
    test_self_certainty_and_deepconf()
    test_online_reasoning_monitor()
    test_tool_call_uq_gate()
    test_tool_image_pruning_and_mtime_dedupe()
    test_tactical_playbook_kv_safe()
    test_pairwise_prompt_and_sandbox_fix()
    print("ALL COGNITION 3.0 TESTS PASSED!")
