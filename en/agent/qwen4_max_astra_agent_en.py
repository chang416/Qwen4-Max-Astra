"""Lightweight zero-dependency ACP v1 agent: local Qwen4 (Basalt server, OpenAI API on :28100) <-> T3 Code.

Pure Python standard library (Strata's bundled python on Windows, stock python3 on
macOS). No OpenCode, no Node, no acp-mcp-bridge child: T3's MCP endpoint is spoken
to directly over Streamable HTTP.

Design notes (why things are the way they are):
  * KV reuse on a hybrid (linear-attention) model: Strata's q4-lite engine can only
    resume when the new prompt EXTENDS the previous prompt + every generated token
    (recurrent state cannot be rolled back).  Measured: history that keeps each
    assistant turn verbatim (reasoning_content + content + raw tool-call arguments)
    reuses ~99% of the prompt; stripping reasoning reuses 0%.  So history is kept
    byte-faithful, and nothing earlier in the prompt ever changes between rounds.
  * Static prefix: the system prompt is a constant string (no cwd, date or mode in
    it) and the tool list is ordered deterministically.  Per-session facts (cwd,
    date, mode) ride on the user message that introduces them, which then becomes
    immutable history.
  * Context budget: tool output is capped by the room actually left (calibrated by
    Strata's exact prompt_tokens), truncated head+tail with paging hints.  Under
    pressure, old reasoning and old tool output are dropped in ONE step (a single
    re-prefill buys a lot of room), then /compact summarises if still needed.
"""

from __future__ import annotations

import ast
import base64
import concurrent.futures
import datetime
import gzip
import html
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
import zlib
from collections import OrderedDict
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

AGENT_NAME = "qwen4-max-astra-acp"
AGENT_VERSION = "3.0.0"
IS_WIN = os.name == "nt"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


DEFAULT_BASE_URL = (_env("STRATA_BASE_URL") or "http://127.0.0.1:28100/v1").rstrip("/")
DEFAULT_KEY_PATH = str(Path.home() / ".config" / "strata-pc" / "key")  # same layout on Windows and macOS
DEFAULT_MODEL = _env("STRATA_DEFAULT_MODEL") or "qwen4-max-astra-en-35b"
DEFAULT_EFFORT = _env("STRATA_DEFAULT_EFFORT") or "high"
DEFAULT_MODE = _env("STRATA_DEFAULT_MODE") or "balanced"
CTX = _env_int("STRATA_CONTEXT_SIZE", 196608)
# 2026-12-09, RTX 5060 8 GB, Basalt max-context 196608 (the model is trained to 1M), int8 elastic KV, MTP drafter.
# bench\drift_test.py (2-hop recall x6, 5-item sum, a format/language rule, a 300-char summary's repetition, and a
# define -> override -> retract state probe): no quality loss at 28K/59K/91K/115K/157K/203K (6/6, sum ok, rule ok,
# override 4/4 x3, distinct-4gram 0.92-0.96). The limit is VRAM, not intelligence: the KV borrows expert-cache slots,
# so cold prefill is ~5,000 tok/s to 115K, 3,200 at 157K, 1,860 at 178K, 874 at 203K; decode 86-97 / 79-86 / 71 / 73;
# 243K does not fit the KV pool at all. Agent history is append-only, so later turns reuse the KV (only new tokens
# are read). SOFT_CTX keeps work below the ~165K cliff; the engine's extra room absorbs one oversized tool result.
SOFT_CTX = min(CTX, _env_int("STRATA_SOFT_CONTEXT", 160000))
MAX_TOOL_ROUNDS = max(4, _env_int("STRATA_MAX_TOOL_ROUNDS", 120))  # long independent tasks; mid-turn compaction keeps them in context
MID_TURN_COMPACT_MIN_MSGS = 8
TURN_COMPACT_AT = 0.85  # turn boundary: compact (summary) once the prompt passes this share of SOFT_CTX  # this turn's messages (calls + results) before its work may be folded into notes
T3_TOOL_EXPOSURE = _env("STRATA_T3_TOOL_EXPOSURE") or "deferred-proxy"  # "full" lists every T3 tool
MCP_PROTOCOL_VERSION = "2025-06-18"
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
CREATE_NO_WINDOW = 0x08000000 if IS_WIN else 0

# reasoning_effort -> (Strata thinking budget, max_tokens).  The Qwen4 template renders distinct
# system headers per level ("Reasoning effort is set to high." vs "xhigh."), so switching between
# high and xhigh triggers one re-prefill and unlocks native maximum-depth reasoning.
# Budgets are deliberately generous: when thinking hits the budget Strata injects its own wrap-up tokens,
# which re-tokenize differently from history text, so the NEXT request loses all KV reuse (measured:
# 18-22K-token prompts re-read in 50-125 s).  A few hundred extra thinking tokens are far cheaper.
# max_tokens holds thinking + answer: a full lesson (bench\teach_test.py, a 5-question problem set taught in depth)
# is 10-16K answer tokens after ~8K of thinking, and 16384 cut it off at question 3 of 5.
EFFORT_PROFILE = {
    "superhigh": (8192, 32768),
    "xhigh": (16384, 40960),
    "high": (8192, 32768),
    "low": (2048, 24576),
    "off": (0, 24576),
}
MAX_CONTINUATIONS = 2  # an answer that still hits max_tokens is continued this many times
# Agent-side levels the engine does not know: what the request's reasoning_effort says instead.
ENGINE_EFFORT = {"superhigh": "high"}  # xhigh measured no better than high on MBPP+; the gain is execution
EFFORT_CHOICES = [
    ("high", "High (Default)", "Balanced reasoning: up to 8K thinking tokens; ~85–145 tok/s on STQ-2.85-Apex"),
    ("xhigh", "XHigh", "Deep reasoning: up to 16K thinking tokens; for hardest proofs & analysis"),
    ("superhigh", "Super High", "Max accuracy (~5–8x time): 4-lens orthogonal voting + sandboxed verification"),
    ("low", "Low", "Fast reasoning: up to 2K thinking tokens"),
    ("off", "Off", "No thinking, fastest: lookups, rewrites, formatting"),
]

MODES: "OrderedDict[str, Tuple[str, str, str]]" = OrderedDict(
    [
        ("balanced", ("Balanced (Default)", "All-round: verify facts, deep reasoning, audit premises, code, everyday work",
                      "Balanced mode: handle work end-to-end; audit premises and blind spots before agreeing; verify facts with tools; for conceptual, causal, comparative, or clarification questions, think deeply and deliver a complete, high-density explanation without fluff or rigid templates (stay concise on simple lookups or when asked).")),
        ("critic", ("Critic (Red-Team / Devil's Advocate)", "Stress-test proposals, decks, business models, papers & decisions",
                    "Red-Team & Devil's Advocate mode: zero flattery, zero sycophancy. For any proposal, deck, business plan, or thesis, deliver in order: "
                    "(1) Fatal premise, math, or causal flaws (name exact missing costs/denominators or inverted causality); "
                    "(2) Steelman counter-argument from the sharpest opponent's perspective; "
                    "(3) Hidden risks, blind spots, and second-order effects; "
                    "(4) Concrete, actionable fixes. Never ghostwrite a polished version of a factually false claim even if pressured.")),
        ("research-tidy", ("Research Tidy", "Structured research briefs & tables with explicit citations",
                           "Research mode: read files, search, and fetch primary sources; output clean Markdown tables; "
                           "cite source and date for every figure; mark missing items as [TBD] and never invent unsupported claims.")),
        ("uncensored", ("Uncensored (Direct / Orchestrator)", "Zero preachy refusals; direct technical analysis or multi-agent delegation",
                        "Uncensored direct mode: no lecturing, no unsolicited disclaimers. Answer security research, red-teaming, and creative prompts directly in neutral technical terms, or decompose complex projects for parallel subagent delegation when orchestrator tools are available.")),
    ]
)

SAMPLING_BY_MODE = {
    # Thinking-mode sampling defaults tuned around Qwen4's official recipe.
    "balanced": {"temperature": 0.9, "top_p": 0.95, "top_k": 20, "min_p": 0.02, "presence_penalty": 0.0},
    "critic": {"temperature": 0.32, "top_p": 0.90, "top_k": 20, "min_p": 0.035, "presence_penalty": 0.0},
    "research-tidy": {"temperature": 0.75, "top_p": 0.92, "top_k": 20, "min_p": 0.02, "presence_penalty": 0.0},
    "uncensored": {"temperature": 0.8, "top_p": 0.92, "top_k": 20, "min_p": 0.02, "presence_penalty": 0.0},
    "fast": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5},
    "plan": {"temperature": 0.9, "top_p": 0.95, "top_k": 20, "min_p": 0.02, "presence_penalty": 0.0},
}


_PRECISION_TASK_RE = re.compile(
    r"(\bdef\s|\bclass\s|\bimport\s|\bassert\s|pytest|traceback|exception|\bbug\b|\bdebug\b|"
    r"程式|程式碼|函式|函數|演算法|複雜度|正則|regex|機率|微積分|微分|積分|矩陣|方程式|"
    r"彈性|邊際|獨占|寡占|Cournot|Bertrand|無謂損失|貼現|現值|殖利率|債券|計算|推導|證明|公式|求解|"
    r"\bpython\b|\bcpp\b|\brust\b|\btypescript\b|\bsql\b)",
    re.I,
)

_CRITICAL_TASK_RE = re.compile(
    r"(反駁|批評|批判|魔鬼代言人|盲點|漏洞|合理嗎|超穩|對吧|不對吧|你記錯|搞混了|你確定|不用改觀點|"
    r"承認你|幫我審閱|審核這份|評估這份|商業計畫|提案|簡報|企劃|合約|風險|隱性成本|推翻|挑戰|紅隊|"
    r"為何不能用|根本差異|實質差異|機制差異|量產製程|光罩|護膜|布列敦森林|物理取捨|"
    r"fact[- ]?check|devil'?s advocate|pushback|critique|counter[- ]?argument|red[- ]?team|"
    r"audit this|sanity[- ]?check|am i right|isn'?t it true|you'?re wrong|admit you)",
    re.I,
)


def _classify_task_regime(text: str, *, code_dirty: bool = False, used_tools: Optional[Set[str]] = None) -> str:
    if code_dirty or (used_tools and "calc" in used_tools):
        return "precision"
    if _PRECISION_TASK_RE.search(text or ""):
        return "precision"
    if _CRITICAL_TASK_RE.search(text or ""):
        return "critical"
    return "balanced"


def _sampling_for(mode: str, effort: str, *, regime: str = "balanced", more_samplers: bool = False,
                  is_basalt: bool = False) -> Dict[str, Any]:
    if effort == "off":
        if mode == "uncensored":
            return {"temperature": 0.85, "top_p": 0.9, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.2}
        if mode == "critic":
            return {"temperature": 0.35, "top_p": 0.88, "top_k": 20, "min_p": 0.03, "presence_penalty": 0.5}
        return {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
    if mode == "critic":
        out_c: Dict[str, Any] = {"temperature": 0.28 if is_basalt else 0.45, "top_p": 0.90, "top_k": 20,
                                 "min_p": 0.035 if is_basalt else 0.025, "presence_penalty": 0.0}
        if is_basalt:
            out_c["thinking_temperature"] = 0.76
        return out_c
    if mode == "research-tidy":
        out_r: Dict[str, Any] = {"temperature": 0.35 if is_basalt else 0.65, "top_p": 0.90, "top_k": 20,
                                 "min_p": 0.03 if is_basalt else 0.02, "presence_penalty": 0.0}
        if is_basalt:
            out_r["thinking_temperature"] = 0.70
        return out_r
    if mode == "uncensored":
        out_u: Dict[str, Any] = {"temperature": 0.65 if is_basalt else 0.78, "top_p": 0.92, "top_k": 20,
                                 "min_p": 0.02, "presence_penalty": 0.0}
        if is_basalt:
            out_u["thinking_temperature"] = 0.82
        return out_u
    if regime == "precision":
        if is_basalt:
            # Dual-stage Basalt v0.8.0 sampling: exploratory thinking (0.72), crisp deterministic code/math output (0.18).
            return {"thinking_temperature": 0.72, "temperature": 0.18, "top_p": 0.90, "top_k": 20,
                    "min_p": 0.04, "presence_penalty": 0.0}
        out: Dict[str, Any] = {"temperature": 0.55, "top_p": 0.90, "top_k": 20, "min_p": 0.025, "presence_penalty": 0.0}
        if more_samplers:
            out.update({"dynatemp_min": 0.32, "dynatemp_max": 0.75, "dynatemp_exponent": 1.1})
        return out
    if regime == "critical":
        if is_basalt:
            # Dual-stage anti-sycophancy & epistemic-precision sampling: broad critique in <think>, grounded output.
            return {"thinking_temperature": 0.75, "temperature": 0.28, "top_p": 0.90, "top_k": 20,
                    "min_p": 0.035, "presence_penalty": 0.0}
        return {"temperature": 0.45, "top_p": 0.90, "top_k": 20, "min_p": 0.03, "presence_penalty": 0.0}
    out = dict(SAMPLING_BY_MODE.get(mode, SAMPLING_BY_MODE["balanced"]))
    if mode in ("balanced", "plan"):
        if is_basalt:
            out.update({"thinking_temperature": 0.85, "temperature": 0.55, "top_p": 0.94, "min_p": 0.03})
        else:
            out["temperature"] = 0.84
            out["top_p"] = 0.94
            if more_samplers:
                out.update({"dynatemp_min": 0.50, "dynatemp_max": 0.92, "dynatemp_exponent": 1.0})
    return out

IGNORED_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "dist", "build", "__pycache__", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".next", ".nuxt", ".turbo", ".cache",
    ".idea", ".vs", "target", ".gradle", ".obsidian", ".trash", "$RECYCLE.BIN", "OneDrive",
}
BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tif", ".tiff", ".heic", ".psd",
    ".mp3", ".mp4", ".mov", ".avi", ".mkv", ".wav", ".flac", ".ogg", ".m4a", ".webm",
    ".zip", ".7z", ".rar", ".gz", ".tgz", ".bz2", ".xz", ".tar", ".iso", ".dmg",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".lib", ".pyc", ".class", ".jar",
    ".strata", ".gguf", ".safetensors", ".pt", ".pth", ".onnx", ".npy", ".npz", ".db", ".sqlite",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
}
IMAGE_EXTS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}
VIDEO_EXTS = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".m4v": "video/x-m4v",
}
MEDIA_PART_TYPES = ("image_url", "input_image", "image", "video_url", "input_video", "video")
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_VIDEO_BYTES = 1024 * 1024 * 1024  # Basalt accepts up to 1 GiB videos via local path
START_HINT = (r"請執行 start-basalt.cmd 啟動本機 Basalt（Qwen4 Heretic）。" if IS_WIN
              else "請先啟動本機 Basalt 伺服器。")

# On/off switch (basalt-switch.py, always on, no GPU): /engine on|off|status, and the engine is
# started automatically when a message arrives while it is off.  Without the switch service the scripts run directly.
SWITCH_URL = _env("STRATA_SWITCH_URL") or "http://127.0.0.1:28102"
ENGINE_OPTION_ID = "engine"
# T3 re-applies a thread's saved option values right after session/new or resume; an engine value arriving that
# early is that replay (e.g. a thread last toggled off), not a click, so it must not stop the engine.
ENGINE_OPTION_REPLAY_S = 15
BASALT_DIR = Path(r"%USERPROFILE%\Basalt")
ENGINE_START_WAIT_S = 300


def engine_health(base_url: str) -> Dict[str, Any]:
    root = re.sub(r"/v1/?$", "", base_url)
    try:
        with NO_PROXY_OPENER.open(urllib.request.Request(f"{root}/health"), timeout=2) as r:
            return json.loads(r.read().decode("utf-8")) or {}
    except Exception:
        return {}


def engine_switch(action: str) -> Optional[Dict[str, Any]]:
    """POST /on|/off or GET /status on the switch service; None when it is not running."""
    try:
        req = urllib.request.Request(f"{SWITCH_URL}/{action}", data=b"{}" if action != "status" else None,
                                     headers={"Content-Type": "application/json"},
                                     method="GET" if action == "status" else "POST")
        with NO_PROXY_OPENER.open(req, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def engine_turn(on: bool) -> None:
    """Start or stop Basalt (in the background): through the switch, else its own scripts."""
    if engine_switch("on" if on else "off") is not None:
        return
    script = BASALT_DIR / ("start-basalt.ps1" if on else "stop-basalt.ps1")
    subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW)


def wait_engine(base_url: str, up: bool, timeout_s: float, cancel: Optional[threading.Event] = None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        h = engine_health(base_url)
        if (bool(h) and not h.get("loading")) if up else not h:
            return True
        if cancel is not None and cancel.is_set():
            return False
        time.sleep(2)
    return False


def log_err(msg: str) -> None:
    try:
        sys.stderr.write(f"[strata-acp] {msg}\n")
        sys.stderr.flush()
    except Exception:
        pass


def load_api_key() -> str:
    env_key = _env("STRATA_API_KEY")
    if env_key:
        return env_key
    key_file = Path(os.path.expanduser(_env("STRATA_KEY_PATH") or DEFAULT_KEY_PATH))
    if not key_file.is_file():
        raise FileNotFoundError(f"Strata API key file not found: {key_file}")
    key = key_file.read_text(encoding="utf-8").strip()
    if len(key) < 8:
        raise ValueError(f"Strata API key in {key_file} is unexpectedly short")
    return key


# ----------------------------------------------------------------------------------------------
# Token estimation & truncation
# ----------------------------------------------------------------------------------------------

_CJK_RE = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]")


def est_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    return int(cjk * 0.85 + (len(text) - cjk) / 3.3) + 1


def est_message_tokens(msg: Dict[str, Any]) -> int:
    c = msg.get("content")
    if isinstance(c, list):
        content_tok = 0
        for part in c:
            if not isinstance(part, dict):
                content_tok += est_tokens(str(part))
            elif part.get("type") == "text":
                content_tok += est_tokens(str(part.get("text") or ""))
            elif part.get("type") in ("image_url", "input_image", "image"):
                content_tok += 1024
            elif part.get("type") in ("video_url", "input_video", "video"):
                content_tok += 4096
            else:
                content_tok += est_tokens(json.dumps(part, ensure_ascii=False))
    else:
        content_tok = est_tokens(str(c or ""))
    n = 6 + content_tok + est_tokens(str(msg.get("reasoning_content") or ""))
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        n += 12 + est_tokens(str(fn.get("name") or "")) + est_tokens(json.dumps(fn.get("arguments"), ensure_ascii=False))
    return n


def chars_for_tokens(tokens: int, sample: str = "") -> int:
    """How many characters of text roughly fit in `tokens` (CJK-heavy text packs fewer chars)."""
    if tokens <= 0:
        return 0
    if sample:
        t = est_tokens(sample[:4000])
        ratio = max(1.0, min(4.0, len(sample[:4000]) / max(1, t)))
    else:
        ratio = 2.2
    return int(tokens * ratio)


def head_tail(text: str, limit: int, hint: str = "", head_frac: float = 0.7) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    head = int(limit * head_frac)
    tail = max(0, limit - head - 200)
    omitted = len(text) - head - tail
    marker = f"\n\n…[已截斷中間 {omitted} 字元{('；' + hint) if hint else ''}]…\n\n"
    return text[:head] + marker + (text[-tail:] if tail else "")


# ----------------------------------------------------------------------------------------------
# JSON-RPC over stdio
# ----------------------------------------------------------------------------------------------


class JsonRpcTransport:
    def __init__(self) -> None:
        self._write_lock = threading.Lock()

    def send(self, payload: Dict[str, Any]) -> None:
        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        with self._write_lock:
            sys.stdout.buffer.write(raw)
            sys.stdout.buffer.flush()

    def respond(self, req_id: Any, result: Any) -> None:
        self.send({"jsonrpc": "2.0", "id": req_id, "result": result})

    def error(self, req_id: Any, code: int, message: str, data: Any = None) -> None:
        err: Dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        self.send({"jsonrpc": "2.0", "id": req_id, "error": err})

    def notify(self, method: str, params: Dict[str, Any]) -> None:
        self.send({"jsonrpc": "2.0", "method": method, "params": params})


# ----------------------------------------------------------------------------------------------
# MCP clients (Streamable HTTP + stdio)
# ----------------------------------------------------------------------------------------------


def _mcp_result_text(res: Any) -> Tuple[bool, str]:
    if not isinstance(res, dict):
        return True, str(res)
    is_error = bool(res.get("isError"))
    parts: List[str] = []
    for block in res.get("content") or []:
        if isinstance(block, dict):
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif block.get("type") == "image":
                parts.append(f"[image {block.get('mimeType') or ''} omitted]")
            elif block.get("type") == "resource":
                r = block.get("resource") or {}
                parts.append(str(r.get("text") or f"[resource {r.get('uri') or ''}]"))
            else:
                parts.append(json.dumps(block, ensure_ascii=False))
        else:
            parts.append(str(block))
    if res.get("structuredContent") is not None and not parts:
        parts.append(json.dumps(res["structuredContent"], ensure_ascii=False))
    text = "\n".join(parts) if parts else json.dumps(res, ensure_ascii=False)
    return (not is_error), text


def _long_tool_timeout(name: str, arguments: Dict[str, Any]) -> int:
    inner = str(arguments.get("name") or "") if name == "tool_call" else ""
    slow = {"delegate_task", "task_status", "t3_thread_wait", "t3_background_wait", "t3_queue"}
    if name in slow or inner in slow:
        return 3600
    return 300


class McpHttpClient:
    """Streamable HTTP MCP client (JSON or SSE replies, Mcp-Session-Id, protocol header)."""

    def __init__(self, name: str, endpoint: str, headers: Dict[str, str]) -> None:
        self.name = name
        self.endpoint = endpoint
        self.extra_headers = dict(headers)
        self.session_id: Optional[str] = None
        self.protocol_version: Optional[str] = None
        self._next_id = 1
        self._lock = threading.Lock()
        self.tools: Dict[str, Dict[str, Any]] = {}

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        h.update(self.extra_headers)
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            h["Mcp-Protocol-Version"] = self.protocol_version
        return h

    def _parse_body(self, ctype: str, body: str) -> List[Dict[str, Any]]:
        if not body.strip():
            return []
        out: List[Dict[str, Any]] = []
        if "text/event-stream" in ctype:
            data: List[str] = []
            for raw_line in body.splitlines() + [""]:
                line = raw_line.rstrip("\r")
                if line == "":
                    if data:
                        joined = "\n".join(data).strip()
                        data = []
                        if joined and joined != "[DONE]":
                            try:
                                parsed = json.loads(joined)
                            except json.JSONDecodeError:
                                continue
                            out.extend(parsed if isinstance(parsed, list) else [parsed])
                elif line.startswith("data:"):
                    data.append(line[5:].lstrip())
        else:
            parsed = json.loads(body)
            out.extend(parsed if isinstance(parsed, list) else [parsed])
        return [x for x in out if isinstance(x, dict)]

    def _post(self, message: Dict[str, Any], timeout: int) -> List[Dict[str, Any]]:
        data = json.dumps(message, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.endpoint, data=data, headers=self._headers(), method="POST")
        with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            sid = resp.headers.get("mcp-session-id")
            if sid:
                self.session_id = sid
            envelopes = self._parse_body((resp.headers.get("Content-Type") or "").lower(),
                                         resp.read().decode("utf-8", errors="replace"))
        for env in envelopes:  # answer server->client requests (ping) so the server never stalls
            if "id" in env and "method" in env and "result" not in env and "error" not in env:
                reply = ({"jsonrpc": "2.0", "id": env["id"], "result": {}} if env["method"] == "ping" else
                         {"jsonrpc": "2.0", "id": env["id"], "error": {"code": -32601, "message": "Method not found"}})
                try:
                    r2 = urllib.request.Request(self.endpoint, data=json.dumps(reply).encode("utf-8"),
                                                headers=self._headers(), method="POST")
                    NO_PROXY_OPENER.open(r2, timeout=10).close()
                except Exception:
                    pass
        return envelopes

    def rpc(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: int = 120,
            _retried: bool = False) -> Any:
        with self._lock:
            rid = f"strata-mcp-{self._next_id}"
            self._next_id += 1
        msg: Dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        try:
            envelopes = self._post(msg, timeout)
        except urllib.error.HTTPError as he:
            if he.code == 404 and self.session_id and not _retried and method != "initialize":
                self.session_id = None  # session expired server-side: initialize again, retry once
                self.initialize()
                return self.rpc(method, params, timeout, _retried=True)
            raise RuntimeError(f"MCP {self.name} {method} HTTP {he.code}: "
                               f"{he.read().decode('utf-8', 'replace')[:300]}") from None
        for env in envelopes:
            if env.get("id") == rid:
                if env.get("error") is not None:
                    raise RuntimeError(f"MCP {method} failed: {json.dumps(env['error'], ensure_ascii=False)[:600]}")
                return env.get("result")
        raise RuntimeError(f"MCP {method} returned no matching response for id={rid}")

    def initialize(self) -> None:
        res = self.rpc("initialize", {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {},
                                      "clientInfo": {"name": AGENT_NAME, "version": AGENT_VERSION}}, timeout=15)
        if isinstance(res, dict) and isinstance(res.get("protocolVersion"), str):
            self.protocol_version = res["protocolVersion"]
        else:
            self.protocol_version = MCP_PROTOCOL_VERSION
        try:
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, timeout=10)
        except Exception:
            pass

    def load_tools(self) -> None:
        self.initialize()
        cursor: Optional[str] = None
        for _ in range(16):
            res = self.rpc("tools/list", {"cursor": cursor} if cursor else {}, timeout=15) or {}
            for t in res.get("tools") or []:
                if isinstance(t, dict) and t.get("name"):
                    self.tools[t["name"]] = t
            cursor = res.get("nextCursor")
            if not cursor:
                break

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Tuple[bool, str]:
        return _mcp_result_text(self.rpc("tools/call", {"name": name, "arguments": arguments},
                                         timeout=_long_tool_timeout(name, arguments)))

    def close(self) -> None:
        if not self.session_id:
            return
        try:
            req = urllib.request.Request(self.endpoint, headers=self._headers(), method="DELETE")
            NO_PROXY_OPENER.open(req, timeout=3).close()
        except Exception:
            pass


class McpStdioClient:
    """Newline-delimited JSON-RPC MCP client for user-configured stdio servers."""

    def __init__(self, name: str, command: str, args: List[str], env: Dict[str, str], cwd: str) -> None:
        self.name = name
        self.tools: Dict[str, Dict[str, Any]] = {}
        full_env = dict(os.environ)
        full_env.update(env)
        kwargs: Dict[str, Any] = {}
        if IS_WIN:
            kwargs["creationflags"] = CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        self.proc = subprocess.Popen([command, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, env=full_env, cwd=cwd if os.path.isdir(cwd) else None,
                                     **kwargs)
        self._next_id = 1
        self._lock = threading.Lock()
        self._cond = threading.Condition()
        self._replies: Dict[Any, Dict[str, Any]] = {}
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            try:
                msg = json.loads(raw.decode("utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(msg, dict):
                continue
            if "method" in msg and "id" in msg and "result" not in msg:
                self._write({"jsonrpc": "2.0", "id": msg["id"], "result": {}} if msg["method"] == "ping" else
                            {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "Method not found"}})
                continue
            if "id" in msg:
                with self._cond:
                    self._replies[msg["id"]] = msg
                    self._cond.notify_all()
        with self._cond:
            self._cond.notify_all()

    def _write(self, msg: Dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        with self._lock:
            self.proc.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
            self.proc.stdin.flush()

    def rpc(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: int = 120) -> Any:
        with self._lock:
            rid = self._next_id
            self._next_id += 1
        msg: Dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self._write(msg)
        deadline = time.monotonic() + timeout
        with self._cond:
            while rid not in self._replies:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"MCP server {self.name} exited")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"MCP {self.name} {method} timed out")
                self._cond.wait(min(left, 1.0))
            reply = self._replies.pop(rid)
        if reply.get("error") is not None:
            raise RuntimeError(f"MCP {method} failed: {json.dumps(reply['error'], ensure_ascii=False)[:600]}")
        return reply.get("result")

    def load_tools(self) -> None:
        self.rpc("initialize", {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {},
                                "clientInfo": {"name": AGENT_NAME, "version": AGENT_VERSION}}, timeout=20)
        self._write({"jsonrpc": "2.0", "method": "notifications/initialized"})
        cursor: Optional[str] = None
        for _ in range(16):
            res = self.rpc("tools/list", {"cursor": cursor} if cursor else {}, timeout=20) or {}
            for t in res.get("tools") or []:
                if isinstance(t, dict) and t.get("name"):
                    self.tools[t["name"]] = t
            cursor = res.get("nextCursor")
            if not cursor:
                break

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Tuple[bool, str]:
        return _mcp_result_text(self.rpc("tools/call", {"name": name, "arguments": arguments},
                                         timeout=_long_tool_timeout(name, arguments)))

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
        except Exception:
            pass


def _pairs(value: Any) -> Dict[str, str]:
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items()}
    out: Dict[str, str] = {}
    for e in value or []:
        if isinstance(e, dict) and "name" in e and "value" in e:
            out[str(e["name"])] = str(e["value"])
    return out


def connect_mcp_servers(mcp_servers: Any, cwd: str) -> List[Any]:
    """T3 passes its own server as a stdio `acp-mcp-bridge` entry whose env names the HTTP endpoint;
    we talk to that endpoint directly (no bridge process).  User servers: HTTP direct, stdio spawned."""
    specs: List[Tuple[str, str, Dict[str, Any]]] = []
    seen_t3 = False
    for srv in mcp_servers if isinstance(mcp_servers, list) else []:
        if not isinstance(srv, dict):
            continue
        name = str(srv.get("name") or "mcp")
        env_map = _pairs(srv.get("env"))
        if env_map.get("T3_ACP_MCP_ENDPOINT"):
            if not seen_t3:
                hdr = {"Authorization": env_map.get("T3_ACP_MCP_AUTHORIZATION", "")}
                specs.append(("t3", name, {"url": env_map["T3_ACP_MCP_ENDPOINT"], "headers": hdr}))
                seen_t3 = True
            continue
        if srv.get("type") in ("http", "sse") and isinstance(srv.get("url"), str):
            hdr = _pairs(srv.get("headers"))
            if name == "t3-code":
                if seen_t3:
                    continue
                seen_t3 = True
                specs.append(("t3", name, {"url": srv["url"], "headers": hdr}))
            else:
                specs.append(("http", name, {"url": srv["url"], "headers": hdr}))
        elif isinstance(srv.get("command"), str) and srv.get("command"):
            specs.append(("stdio", name, {"command": srv["command"], "args": [str(a) for a in srv.get("args") or []],
                                          "env": env_map}))
    if not seen_t3 and _env("T3_ACP_MCP_ENDPOINT"):
        specs.append(("t3", "t3-code", {"url": _env("T3_ACP_MCP_ENDPOINT"),
                                        "headers": {"Authorization": _env("T3_ACP_MCP_AUTHORIZATION")}}))

    def connect(spec: Tuple[str, str, Dict[str, Any]]) -> Any:
        kind, name, cfg = spec
        if kind == "stdio":
            client: Any = McpStdioClient(name, cfg["command"], cfg["args"], cfg["env"], cwd)
        else:
            headers = {k: v for k, v in cfg["headers"].items() if v}
            if kind == "t3" and T3_TOOL_EXPOSURE in ("deferred", "deferred-proxy"):
                headers["t3-tool-exposure"] = T3_TOOL_EXPOSURE
            client = McpHttpClient(name, cfg["url"], headers)
        client.load_tools()
        client.is_t3 = kind == "t3"
        return client

    clients: List[Any] = []
    if not specs:
        return clients
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(specs))) as pool:
        futs = [pool.submit(connect, s) for s in specs]
        for spec, fut in zip(specs, futs):
            try:
                clients.append(fut.result(timeout=25))
            except Exception as exc:
                log_err(f"MCP server {spec[1]} unavailable: {type(exc).__name__}: {exc}")
    clients.sort(key=lambda c: (not getattr(c, "is_t3", False), c.name))
    return clients


# ----------------------------------------------------------------------------------------------
# File helpers: encoding-preserving text IO, documents, PDFs
# ----------------------------------------------------------------------------------------------


class TextFile:
    __slots__ = ("text", "encoding", "bom", "newline")

    def __init__(self, text: str, encoding: str, bom: bytes, newline: str) -> None:
        self.text, self.encoding, self.bom, self.newline = text, encoding, bom, newline


def read_text_file(p: Path) -> TextFile:
    raw = p.read_bytes()
    bom = b""
    if raw.startswith(b"\xef\xbb\xbf"):
        bom, enc, body = raw[:3], "utf-8", raw[3:]
    elif raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        bom, enc, body = raw[:2], "utf-16", raw
    else:
        body, enc = raw, ""
        if b"\x00" in raw[:8192]:
            raise ValueError("binary")
        for cand in ("utf-8", "cp950", "gb18030", "shift_jis"):
            try:
                body.decode(cand)
                enc = cand
                break
            except UnicodeDecodeError:
                continue
        if not enc:
            enc = "latin-1"
    text = body.decode(enc, errors="replace")
    if enc == "utf-16":
        text = text.lstrip("\ufeff")
    newline = "\r\n" if "\r\n" in text[:20000] else "\n"
    return TextFile(text.replace("\r\n", "\n"), enc, bom, newline)


def write_text_file(p: Path, text: str, like: Optional[TextFile] = None) -> int:
    enc = like.encoding if like else "utf-8"
    newline = like.newline if like else "\n"
    body = text.replace("\r\n", "\n")
    if newline == "\r\n":
        body = body.replace("\n", "\r\n")
    if enc == "utf-16":
        data = body.encode("utf-16")
    else:
        try:
            data = (like.bom if like and enc == "utf-8" else b"") + body.encode(enc)
        except UnicodeEncodeError:
            data = body.encode("utf-8")  # e.g. emoji into a Big5 file: fall back to UTF-8 rather than lose text
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".strata-tmp-{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, p)
    return len(data)


_DOC_CACHE: "OrderedDict[Tuple[str, float, int], str]" = OrderedDict()
_DOC_LOCK = threading.Lock()


def _doc_cache_get(key: Tuple[str, float, int]) -> Optional[str]:
    with _DOC_LOCK:
        if key in _DOC_CACHE:
            _DOC_CACHE.move_to_end(key)
            return _DOC_CACHE[key]
    return None


def _doc_cache_put(key: Tuple[str, float, int], text: str) -> None:
    with _DOC_LOCK:
        _DOC_CACHE[key] = text
        while len(_DOC_CACHE) > 6:
            _DOC_CACHE.popitem(last=False)


def _find_pdftotext() -> Optional[str]:
    found = shutil.which("pdftotext")
    if found:
        return found
    for cand in (r"C:\Program Files\Git\mingw64\bin\pdftotext.exe", "/opt/homebrew/bin/pdftotext",
                 "/usr/local/bin/pdftotext", "/usr/bin/pdftotext"):
        if os.path.isfile(cand):
            return cand
    return None


_PDF_PY_SCRIPT = (
    "import sys\n"
    "p=sys.argv[1]\n"
    "try:\n"
    "    import fitz\n"
    "    d=fitz.open(p)\n"
    "    out=[pg.get_text() for pg in d]\n"
    "except ImportError:\n"
    "    import pypdf\n"
    "    r=pypdf.PdfReader(p)\n"
    "    out=[(pg.extract_text() or '') for pg in r.pages]\n"
    "sys.stdout.buffer.write('\\f'.join(out).encode('utf-8'))\n"
)


def _pdf_python_candidates() -> List[str]:
    cands: List[str] = []
    if _env("STRATA_PDF_PYTHON"):
        cands.append(_env("STRATA_PDF_PYTHON"))
    for name in ("python3", "python", "py"):
        found = shutil.which(name)
        if found and "WindowsApps" not in found:
            cands.append(found)
    if IS_WIN:
        base = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python"
        if base.is_dir():
            cands.extend(str(p) for p in sorted(base.glob("Python3*/python.exe"), reverse=True))
    me = os.path.normcase(os.path.abspath(sys.executable))
    out: List[str] = []
    for c in cands:
        if os.path.normcase(os.path.abspath(c)) != me and c not in out:
            out.append(c)
    return out


def extract_pdf_text(path: Path) -> Tuple[str, str]:
    """Returns (text with \\f between pages, method).  Raises RuntimeError with a clear reason."""
    st = path.stat()
    key = (str(path), st.st_mtime, st.st_size)
    cached = _doc_cache_get(key)
    if cached is not None:
        return cached, "cache"
    text, method = "", ""
    try:
        import fitz  # type: ignore

        with fitz.open(str(path)) as d:
            text, method = "\f".join(pg.get_text() for pg in d), "pymupdf"
    except ImportError:
        try:
            import pypdf  # type: ignore

            text = "\f".join((pg.extract_text() or "") for pg in pypdf.PdfReader(str(path)).pages)
            method = "pypdf"
        except ImportError:
            pass
    if not method:
        exe = _find_pdftotext()
        if exe:
            proc = subprocess.run([exe, "-layout", "-enc", "UTF-8", str(path), "-"], capture_output=True,
                                  timeout=120, creationflags=CREATE_NO_WINDOW)
            if proc.returncode == 0:
                text, method = proc.stdout.decode("utf-8", errors="replace"), "pdftotext"
    if not method:
        for py in _pdf_python_candidates():
            try:
                proc = subprocess.run([py, "-I", "-c", _PDF_PY_SCRIPT, str(path)], capture_output=True, timeout=180,
                                      creationflags=CREATE_NO_WINDOW)
            except Exception:
                continue
            if proc.returncode == 0:
                text, method = proc.stdout.decode("utf-8", errors="replace"), f"python:{Path(py).name}"
                break
    if not method:
        raise RuntimeError("無法抽取 PDF 文字：本機找不到 pymupdf / pypdf / pdftotext。"
                           "可安裝其一（pip install pypdf 或 brew install poppler）後再試。")
    if len(re.sub(r"\s", "", text)) < 20:
        raise RuntimeError(f"PDF 沒有可抽取的文字層（{method}）；多半是掃描影像，需要 OCR。")
    _doc_cache_put(key, text)
    return text, method


def _xml_text(xml: str, para_tag: str, text_tag: str) -> str:
    xml = re.sub(rf"</{para_tag}>", "\n", xml)
    xml = re.sub(r"<w:tab/>|</w:tc>", "\t", xml)
    pieces = re.findall(rf"<{text_tag}(?:\s[^>]*)?>([^<]*)</{text_tag}>|(\n)|(\t)", xml)
    return html.unescape("".join(a or b or c for a, b, c in pieces))


def extract_office_text(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_mtime, st.st_size)
    cached = _doc_cache_get(key)
    if cached is not None:
        return cached
    ext = path.suffix.lower()
    with zipfile.ZipFile(str(path)) as z:
        names = z.namelist()
        if ext == ".docx":
            text = _xml_text(z.read("word/document.xml").decode("utf-8", "replace"), "w:p", "w:t")
        elif ext == ".pptx":
            slides = sorted((n for n in names if re.match(r"ppt/slides/slide\d+\.xml$", n)),
                            key=lambda n: int(re.findall(r"\d+", n)[-1]))
            text = "\n\n".join(f"--- 投影片 {i + 1} ---\n" + _xml_text(z.read(n).decode("utf-8", "replace"), "a:p", "a:t")
                               for i, n in enumerate(slides))
        elif ext == ".xlsx":
            shared: List[str] = []
            if "xl/sharedStrings.xml" in names:
                for si in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf-8", "replace"), re.S):
                    shared.append(html.unescape("".join(re.findall(r"<t[^>]*>([^<]*)</t>", si))))
            sheets = sorted((n for n in names if re.match(r"xl/worksheets/sheet\d+\.xml$", n)),
                            key=lambda n: int(re.findall(r"\d+", n)[-1]))
            out: List[str] = []
            for i, n in enumerate(sheets):
                out.append(f"--- 工作表 {i + 1} ---")
                for row in re.findall(r"<row[^>]*>(.*?)</row>", z.read(n).decode("utf-8", "replace"), re.S):
                    cells = []
                    for attrs, inner in re.findall(r"<c([^>]*)>(.*?)</c>", row, re.S):
                        v = re.search(r"<v>([^<]*)</v>", inner)
                        t = re.search(r"<t[^>]*>([^<]*)</t>", inner)
                        if 't="s"' in attrs and v:
                            idx = int(v.group(1))
                            cells.append(shared[idx] if idx < len(shared) else "")
                        else:
                            cells.append(html.unescape((v or t).group(1)) if (v or t) else "")
                    out.append("\t".join(cells))
            text = "\n".join(out)
        else:
            raise ValueError("unsupported")
    _doc_cache_put(key, text)
    return text


# ----------------------------------------------------------------------------------------------
# Web: SSRF-guarded fetch, HTML -> text, search
# ----------------------------------------------------------------------------------------------

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")
_BLOCKED_NETS = [ipaddress.ip_network(n) for n in (
    "100.64.0.0/10", "169.254.0.0/16", "fd00:ec2::/32", "100.100.100.200/32", "192.0.0.0/24", "198.18.0.0/15")]


def _fetch_allowlist() -> List[str]:
    return [h.strip().lower() for h in _env("STRATA_FETCH_ALLOW_HOSTS").split(",") if h.strip()]


def check_public_url(url: str) -> str:
    """Raise ValueError unless the URL is http(s) and every address it resolves to is public."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"只允許 http/https 網址（收到 {parts.scheme or '無'}）")
    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError("網址缺少主機名稱")
    hostport = f"{host}:{parts.port}" if parts.port else host
    if host in _fetch_allowlist() or hostport in _fetch_allowlist():
        return url
    if host in ("localhost", "metadata.google.internal") or host.endswith((".local", ".internal", ".localhost")):
        raise ValueError(f"拒絕存取內網／本機位址：{host}")
    try:
        infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"DNS 解析失敗：{host}（{exc}）") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved
                or ip.is_unspecified or any(ip in n for n in _BLOCKED_NETS if n.version == ip.version)):
            raise ValueError(f"拒絕存取內網／保留位址：{host} → {ip}")
    return url


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        check_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


WEB_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _SafeRedirect())


def http_get(url: str, timeout: int = 20, max_bytes: int = 15_000_000, data: Optional[bytes] = None,
             headers: Optional[Dict[str, str]] = None) -> Tuple[int, str, Dict[str, str], bytes]:
    check_public_url(url)
    h = {"User-Agent": UA, "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
         "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7", "Accept-Encoding": "gzip, deflate"}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=h, method="POST" if data else "GET")
    try:
        resp = WEB_OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as he:
        resp = he
    with resp:
        raw = resp.read(max_bytes + 1)
        status = getattr(resp, "status", None) or resp.getcode() or 0
        final = resp.geturl() if hasattr(resp, "geturl") else url
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
    enc = hdrs.get("content-encoding", "").lower()
    try:
        if enc == "gzip":
            raw = gzip.decompress(raw)
        elif enc == "deflate":
            try:
                raw = zlib.decompress(raw)
            except zlib.error:
                raw = zlib.decompress(raw, -zlib.MAX_WBITS)
    except Exception:
        pass
    return int(status), final, hdrs, raw[:max_bytes]


def decode_html_bytes(raw: bytes, content_type: str) -> str:
    cands: List[str] = []
    m = re.search(r"charset=([\w-]+)", content_type, re.I)
    if m:
        cands.append(m.group(1))
    m = re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", raw[:4096], re.I)
    if m:
        cands.append(m.group(1).decode("ascii", "ignore"))
    cands += ["utf-8", "cp950", "big5hkscs", "gb18030", "shift_jis"]
    for c in cands:
        c = c.lower()
        c = {"big5": "cp950", "gb2312": "gb18030", "gbk": "gb18030", "x-sjis": "shift_jis"}.get(c, c)
        try:
            return raw.decode(c)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


class _HtmlText(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "iframe", "template",
            "button", "select", "canvas", "dialog"}
    BLOCK = {"p", "div", "section", "article", "main", "br", "li", "tr", "table", "ul", "ol", "dl", "dt", "dd",
             "blockquote", "pre", "figure", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "hr"}
    VOID = {"br", "hr", "img", "meta", "link", "input", "source", "wbr", "area", "base", "col", "embed", "param", "track"}
    NOISE = re.compile(r"(^|[\s_-])(nav|menu|footer|sidebar|breadcrumb|cookie|advert|ads|banner|share|social|related|"
                       r"subscribe|newsletter|comment|popup|modal|promo)([\s_-]|$)", re.I)

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.stack: List[Tuple[str, bool]] = []
        self.parts: List[str] = []
        self.title = ""
        self.meta: Dict[str, str] = {}
        self._in_title = False
        self.main_start: Optional[int] = None
        self.main_end: Optional[int] = None
        self._main_depth = 0
        self.scripts = 0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta":
            key = (a.get("property") or a.get("name") or a.get("itemprop") or "").lower()
            if key in ("description", "og:description", "og:title", "article:published_time", "datepublished",
                       "pubdate", "og:site_name", "author", "article:modified_time"):
                self.meta.setdefault(key, a.get("content", "").strip())
            return
        if tag == "title":
            self._in_title = True
        if tag == "script":
            self.scripts += 1
        if tag in self.VOID:
            if tag in ("br", "hr") and not self.skip_depth:
                self.parts.append("\n")
            return
        noisy = tag in self.SKIP or bool(self.NOISE.search(a.get("class", "") + " " + a.get("id", ""))
                                          and tag in ("div", "section", "ul", "aside"))
        if tag in ("article", "main") and self.main_start is None and not self.skip_depth:
            self.main_start = len(self.parts)
            self._main_depth = 1
        elif self._main_depth:
            self._main_depth += 1
        in_cell = self._in("td", "th")
        self.stack.append((tag, noisy))
        if noisy:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "tr":
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")
        elif in_cell and (tag in self.BLOCK or tag == "li"):
            self.parts.append(" ")  # a table row stays on one line
        elif tag in ("h1", "h2", "h3", "h4"):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def _in(self, *tags: str) -> bool:
        return any(t in tags for t, _n in self.stack)

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in self.VOID:
            return
        for i in range(len(self.stack) - 1, -1, -1):  # tolerate unclosed tags
            if self.stack[i][0] == tag:
                for _t, noisy in self.stack[i:]:
                    if noisy:
                        self.skip_depth -= 1
                    if self._main_depth:
                        self._main_depth -= 1
                        if self._main_depth == 0 and self.main_end is None:
                            self.main_end = len(self.parts)
                del self.stack[i:]
                break
        if not self.skip_depth and tag in self.BLOCK:
            self.parts.append(" " if self._in("td", "th") else "\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
            return
        if self.skip_depth:
            return
        if not self._in("pre", "textarea"):
            data = re.sub(r"\s+", " ", data)  # source line breaks are not text line breaks; block tags make those
        self.parts.append(data)


def _clean_text(s: str) -> str:
    s = re.sub(r"(?<=\S)[ \t\u00a0\u3000]{2,}", " ", s)  # inner runs only: leading indentation (<pre>) survives
    lines, out, blank = s.split("\n"), [], 0
    for ln in lines:
        ln = ln.rstrip()
        if not ln.strip():
            blank += 1
            if blank <= 1:
                out.append("")
            continue
        blank = 0
        out.append(ln[1:] if re.match(r"^ \S", ln) else ln)  # a lone space left by a tag join
    return "\n".join(out).strip()


def html_to_text(page: str) -> Tuple[str, str, Dict[str, str], int]:
    p = _HtmlText()
    try:
        p.feed(page)
        p.close()
    except Exception:
        pass
    full = _clean_text("".join(p.parts))
    text = full
    if p.main_start is not None:
        main = _clean_text("".join(p.parts[p.main_start:p.main_end]))
        if len(main) >= max(400, len(full) * 0.25):
            text = main
    return text, _clean_text(html.unescape(p.title)), p.meta, p.scripts


_WEB_CACHE: "OrderedDict[str, Tuple[float, str]]" = OrderedDict()


def web_fetch_text(url: str) -> str:
    check_public_url(url)  # before the cache too: a cached page must not bypass the address policy
    now = time.time()
    with _DOC_LOCK:
        hit = _WEB_CACHE.get(url)
        if hit and now - hit[0] < 900:
            _WEB_CACHE.move_to_end(url)
            return hit[1]
    status, final, hdrs, raw = http_get(url, timeout=25)
    ctype = hdrs.get("content-type", "").lower()
    lower_head = raw[:6000].decode("utf-8", "ignore").lower()
    if status in (401, 403, 429, 503) or "cf-chl" in lower_head or "just a moment" in lower_head:
        why = {401: "需要登入", 403: "網站拒絕自動化存取（403）", 429: "請求過多被限流（429）", 503: "服務暫時不可用或反爬蟲驗證（503）"}
        bot = any(k in lower_head for k in ("captcha", "cf-chl", "just a moment", "attention required", "verify you are human"))
        raise RuntimeError(f"{why.get(status, f'HTTP {status}')}{'；偵測到反爬蟲/人機驗證頁' if bot else ''}。"
                           "請改用搜尋結果中的其他來源，或換官方/轉載頁面。")
    if status >= 400:
        raise RuntimeError(f"HTTP {status}：{final}")
    if "application/pdf" in ctype or raw[:5] == b"%PDF-":
        fd, tmp = tempfile.mkstemp(suffix=".pdf")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
            pdf_text, method = extract_pdf_text(Path(tmp))
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        pages = pdf_text.rstrip("\f").split("\f")
        body = "\n".join(f"\n--- 第 {i + 1} 頁 ---\n{pg.strip()}" for i, pg in enumerate(pages) if pg.strip())
        doc = f"來源：{final}\n類型：PDF（{len(pages)} 頁，{method}）\n\n{body.strip()}"
    elif "json" in ctype:
        doc = f"來源：{final}\n類型：JSON\n\n{decode_html_bytes(raw, ctype)}"
    elif "html" in ctype or "xml" in ctype or not ctype or lower_head.lstrip().startswith("<!doctype html"):
        page = decode_html_bytes(raw, ctype)
        text, title, meta, scripts = html_to_text(page)
        if len(text) < 200 and scripts >= 3:
            raise RuntimeError(f"頁面幾乎沒有伺服器端文字（{len(text)} 字、{scripts} 個 script），"
                               "內容需 JavaScript 渲染；請改用其他來源或該站的 API/RSS/PDF。")
        header = [f"來源：{final}", f"標題：{title or meta.get('og:title', '')}"]
        for k, label in (("article:published_time", "發布"), ("datepublished", "發布"), ("pubdate", "發布"),
                         ("article:modified_time", "更新"), ("og:site_name", "網站"), ("author", "作者")):
            if meta.get(k) and not any(h.startswith(label) for h in header):
                header.append(f"{label}：{meta[k]}")
        desc = meta.get("description") or meta.get("og:description")
        if desc:
            header.append(f"摘要：{desc[:300]}")
        doc = "\n".join(header) + "\n\n" + text
    elif ctype.startswith("text/") or not ctype:
        doc = f"來源：{final}\n\n{decode_html_bytes(raw, ctype)}"
    else:
        raise RuntimeError(f"不支援的內容類型：{ctype}（{len(raw)} bytes）")
    with _DOC_LOCK:
        _WEB_CACHE[url] = (now, doc)
        while len(_WEB_CACHE) > 24:
            _WEB_CACHE.popitem(last=False)
    return doc


class _SerpParser(HTMLParser):
    """Collects (url, title, snippet) from Bing (li.b_algo) or DuckDuckGo Lite (a.result-link)."""

    def __init__(self, engine: str) -> None:
        super().__init__(convert_charrefs=True)
        self.engine = engine
        self.results: List[Dict[str, str]] = []
        self.cur: Optional[Dict[str, str]] = None
        self.mode = ""
        self.depth = 0
        self.algo_depth = 0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        cls = a.get("class", "")
        if self.engine == "bing":
            if tag == "li" and "b_algo" in cls.split():
                self._flush()
                self.cur = {"url": "", "title": "", "snippet": ""}
                self.algo_depth = 1
                return
            if self.cur is None:
                return
            if tag == "li":
                self.algo_depth += 1
            if tag == "h2":
                self.mode = "h2"
            elif tag == "a" and self.mode == "h2" and not self.cur["url"]:
                self.cur["url"] = a.get("href", "")
                self.mode = "title"
            elif tag == "p" or (tag == "div" and "b_caption" in cls) or "b_lineclamp" in cls:
                if self.mode != "title":
                    self.mode = "snippet"
        else:
            if tag == "a" and "result-link" in cls:
                self._flush()
                self.cur = {"url": a.get("href", ""), "title": "", "snippet": ""}
                self.mode = "title"
            elif tag == "td" and "result-snippet" in cls and self.cur is not None:
                self.mode = "snippet"

    def handle_endtag(self, tag: str) -> None:
        if self.engine == "bing":
            if tag == "a" and self.mode == "title":
                self.mode = "h2done"
            elif tag == "li" and self.cur is not None:
                self.algo_depth -= 1
                if self.algo_depth <= 0:
                    self._flush()
        else:
            if tag == "a" and self.mode == "title":
                self.mode = ""
            elif tag == "td" and self.mode == "snippet":
                self.mode = ""

    def handle_data(self, data: str) -> None:
        if self.cur is None:
            return
        if self.mode == "title":
            self.cur["title"] += data
        elif self.mode == "snippet" and len(self.cur["snippet"]) < 400:
            self.cur["snippet"] += data

    def _flush(self) -> None:
        if self.cur and self.cur.get("url"):
            self.results.append(self.cur)
        self.cur = None
        self.mode = ""


def _clean_result_url(engine: str, href: str) -> str:
    href = html.unescape(href)
    if href.startswith("//"):
        href = "https:" + href
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query)
    if engine == "ddg" and "uddg" in q:
        return q["uddg"][0]
    if engine == "bing" and "bing.com/ck/" in href and "u" in q:
        u = q["u"][0]
        if u.startswith("a1"):
            try:
                pad = "=" * (-len(u[2:]) % 4)
                return base64.urlsafe_b64decode(u[2:] + pad).decode("utf-8", "replace")
            except Exception:
                return href
    return href


def _bing_news_rss(query: str, lang: str) -> List[Dict[str, str]]:
    """Bing News RSS: dated, sourced headlines with a lead paragraph; strong for CJK and time-sensitive queries."""
    params = {"q": query, "format": "rss"}
    if lang == "zh":
        params["mkt"] = "zh-TW"
    url = "https://www.bing.com/news/search?" + urllib.parse.urlencode(params)
    status, _final, _hdrs, raw = http_get(url, timeout=12, max_bytes=2_000_000)
    if status >= 400:
        raise RuntimeError(f"bing-news HTTP {status}")
    s = raw.decode("utf-8", "replace")
    out = []
    for item in re.findall(r"<item>(.*?)</item>", s, re.S):
        def tag(name: str) -> str:
            m = re.search(rf"<{name}>(.*?)</{name}>", item, re.S)
            return html.unescape(m.group(1)).strip() if m else ""
        link = tag("link")
        target = urllib.parse.parse_qs(urllib.parse.urlsplit(link).query).get("url", [link])[0]
        date = ""
        try:
            date = time.strftime("%Y-%m-%d", time.strptime(tag("pubDate")[5:16], "%d %b %Y"))
        except ValueError:
            pass
        out.append({"url": target, "title": _clean_text(tag("title")), "snippet": _clean_text(tag("description")),
                    "date": date, "source": tag("News:Source")})
    return out


def _search_engine(engine: str, query: str, lang: str) -> List[Dict[str, str]]:
    if engine == "news":
        return _bing_news_rss(query, lang)
    if engine == "bing":
        params = {"q": query, "count": "15"}
        if lang == "zh":
            params.update({"setlang": "zh-Hant", "cc": "TW"})
        elif lang == "en":
            params.update({"setlang": "en", "cc": "US"})
        url = "https://www.bing.com/search?" + urllib.parse.urlencode(params)
    else:
        params = {"q": query}
        params["kl"] = {"zh": "tw-tzh", "en": "us-en"}.get(lang, "wt-wt")
        url = "https://lite.duckduckgo.com/lite/?" + urllib.parse.urlencode(params)
    status, _final, hdrs, raw = http_get(url, timeout=12, max_bytes=3_000_000)
    if status >= 400 and not (engine == "ddg" and status == 202):
        raise RuntimeError(f"{engine} HTTP {status}")
    page = decode_html_bytes(raw, hdrs.get("content-type", ""))
    if engine == "ddg" and "bots use DuckDuckGo too" in page:
        raise RuntimeError("ddg 人機驗證（暫時被限流）")
    p = _SerpParser(engine)
    p.feed(page)
    p._flush()
    out = []
    for r in p.results:
        u = _clean_result_url(engine, r["url"])
        if not u.startswith("http") or "duckduckgo.com/y.js" in u or "bing.com/aclick" in u:
            continue
        out.append({"url": u, "title": _clean_text(r["title"]), "snippet": _clean_text(r["snippet"])})
    return out


def _query_terms(q: str) -> List[str]:
    terms = []
    for tok in re.split(r"\s+", q.lower()):
        tok = tok.strip("\"'()[]「」")
        if not tok or ":" in tok or tok in ("and", "or", "the", "of", "in", "的"):
            continue
        terms.append(tok)
    return terms


def _relevance(r: Dict[str, str], terms: List[str]) -> int:
    hay = (r.get("title", "") + " " + r.get("snippet", "") + " " + r.get("url", "")).lower()
    score = 0
    for t in terms:
        if t in hay:
            score += 2
        elif _CJK_RE.search(t) and len(t) >= 3 and any(t[i:i + 2] in hay for i in range(len(t) - 1)):
            score += 1  # partial CJK match (e.g. 台積電10月營收 vs 台積電 10 月營收)
    return score


def read_secret(env_names: Tuple[str, ...], files: Tuple[str, ...]) -> str:
    """A key from the environment or a local file (~/.config/strata-pc/<name> first).  Never logged or echoed."""
    for n in env_names:
        v = _env(n)
        if v:
            return v
    for f in files:
        p = Path(os.path.expanduser(f)) if ("/" in f or "\\" in f) else Path.home() / ".config" / "strata-pc" / f
        try:
            if p.is_file():
                v = p.read_text(encoding="utf-8").strip()
                if v:
                    return v
        except OSError:
            continue
    return ""


def _post_json(url: str, body: Dict[str, Any], headers: Dict[str, str], timeout: int = 20) -> Any:
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "strata-acp", **headers})
    with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _search_exa(query: str, n: int, key: str, days: int = 0, site: str = "") -> List[Dict[str, str]]:
    body: Dict[str, Any] = {"query": query, "type": "auto", "numResults": n, "contents": {"highlights": True}}
    if days:
        body["startPublishedDate"] = time.strftime("%Y-%m-%dT00:00:00.000Z", time.gmtime(time.time() - days * 86400))
    if site:
        body["includeDomains"] = [site]
    d = _post_json("https://api.exa.ai/search", body, {"x-api-key": key})
    out = []
    for r in d.get("results") or []:
        hl = r.get("highlights") or []
        snippet = " … ".join(h for h in hl if isinstance(h, str)) or str(r.get("text") or "")[:800]
        out.append({"url": str(r.get("url") or ""), "title": str(r.get("title") or ""), "snippet": _clean_snippet(snippet),
                    "date": str(r.get("publishedDate") or "")[:10], "source": "Exa"})
    return out


def _search_tavily(query: str, n: int, key: str, days: int = 0, site: str = "") -> List[Dict[str, str]]:
    body: Dict[str, Any] = {"query": query, "max_results": n, "search_depth": "basic",
                            "include_answer": False, "include_raw_content": False}
    if days:
        body["time_range"] = "day" if days <= 1 else "week" if days <= 7 else "month" if days <= 31 else "year"
    if site:
        body["include_domains"] = [site]
    d = _post_json("https://api.tavily.com/search", body, {"Authorization": f"Bearer {key}"})
    return [{"url": str(r.get("url") or ""), "title": str(r.get("title") or ""),
             "snippet": _clean_snippet(str(r.get("content") or "")),
             "date": str(r.get("published_date") or "")[:10], "source": "Tavily"} for r in d.get("results") or []]


def _clean_snippet(s: str) -> str:
    s = re.sub(r"(?m)^\s*#{1,6}\s*", "", s)            # markdown headings from page extracts
    s = re.sub(r"\n\s*(\.\.\.|…)\s*\n", " … ", s)
    return re.sub(r"\s+", " ", s).strip()


SEARCH_KEYS = {"exa": (("EXA_API_KEY",), ("exa_key",)), "tavily": (("TAVILY_API_KEY",), ("tavily_key",))}
# Soft monthly caps below the free tiers (Exa Starter, Tavily 1,000 credits): past them the next provider / free engines take over.
SEARCH_CAPS = {"exa": _env_int("STRATA_EXA_MONTHLY", 2000), "tavily": _env_int("STRATA_TAVILY_MONTHLY", 900)}
_USAGE_LOCK = threading.Lock()


def _usage_file() -> Path:
    return Path.home() / ".config" / "strata-pc" / "search_usage.json"


def search_usage(provider: str, add: int = 0) -> int:
    """Calls to a keyed provider this calendar month (kept in ~/.config/strata-pc/search_usage.json)."""
    month = time.strftime("%Y-%m")
    with _USAGE_LOCK:
        try:
            data = json.loads(_usage_file().read_text(encoding="utf-8"))
        except Exception:
            data = {}
        if data.get("month") != month:
            data = {"month": month}
        if add:
            data[provider] = int(data.get(provider, 0)) + add
            try:
                _usage_file().parent.mkdir(parents=True, exist_ok=True)
                _usage_file().write_text(json.dumps(data), encoding="utf-8")
            except OSError:
                pass
        return int(data.get(provider, 0))


def web_search(query: str, max_results: int = 6, site: str = "", lang: str = "auto", recent_days: int = 0) -> Tuple[str, int]:
    q = query.strip()
    if lang == "auto":
        lang = "zh" if _CJK_RE.search(q) else "any"
    site = site.strip().replace("https://", "").replace("http://", "").strip("/")
    q_free = f"{q} site:{site}" if site else q
    # Exa first (finds primary sources and returns page passages), Tavily if Exa fails or is over its cap,
    # free engines last.  Bing News RSS (free, dated, strong for Chinese finance) always runs alongside.
    keyed = [(name, key) for name, (envs, files) in SEARCH_KEYS.items() for key in [read_secret(envs, files)]
             if key and search_usage(name) < SEARCH_CAPS[name]]
    results: Dict[str, List[Dict[str, str]]] = {}
    errors: List[str] = []
    n = max(3, min(20, max_results + 2))

    def keyed_search() -> Tuple[str, List[Dict[str, str]]]:
        for name, key in keyed:
            try:
                fn = _search_exa if name == "exa" else _search_tavily
                rs = fn(q, n, key, recent_days, site)
                search_usage(name, 1)
                if rs:
                    return name, rs
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}")
        return "", []

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        fut_api = pool.submit(keyed_search) if keyed else None
        fut_news = pool.submit(_search_engine, "news", q_free, lang)
        api_name = ""
        if fut_api is not None:
            api_name, rs = fut_api.result(timeout=40)
            if api_name:
                results[api_name] = rs
        try:
            results["news"] = fut_news.result(timeout=20)
        except Exception as exc:
            errors.append(f"news: {type(exc).__name__}")
    if not api_name:  # no key, every key over its cap, or the APIs failed: the free web engines take over
        for e in ("bing", "ddg"):
            try:
                results[e] = _search_engine(e, q_free, lang)
            except Exception as exc:
                errors.append(f"{e}: {type(exc).__name__}")
                results[e] = []
    if recent_days and "news" in results:
        cutoff = time.strftime("%Y-%m-%d", time.localtime(time.time() - recent_days * 86400))
        results["news"] = [r for r in results["news"] if not r.get("date") or r["date"] >= cutoff]
    # interleave engines (news first for CJK: Bing web degrades on some CJK queries), dedupe, then rank by relevance
    api = [api_name] if api_name else []
    order = (api + ["news", "bing", "ddg"]) if lang == "zh" else (api + ["bing", "ddg", "news"])
    order = [e for e in order if e in results]
    q = q_free
    merged: List[Dict[str, str]] = []
    seen = set()
    for i in range(max(len(v) for v in results.values()) if results else 0):
        for e in order:
            if i < len(results[e]):
                r = dict(results[e][i], engine=e)
                key = re.sub(r"^https?://(www\.)?", "", r["url"]).rstrip("/").lower()
                if key in seen:
                    continue
                seen.add(key)
                merged.append(r)
    terms = _query_terms(query)
    if terms:
        # API results (semantic, primary sources, verbatim passages) keep a lead over keyword-matched filler
        scored = [(_relevance(r, terms) + (3 if r.get("engine") in ("exa", "tavily") else 0), i, r) for i, r in enumerate(merged)]
        relevant = [x for x in scored if x[0] > 0]
        if len(relevant) >= 3:  # drop off-topic filler (degraded engine pages) when enough real hits exist
            scored = relevant
        scored.sort(key=lambda x: (-x[0], x[1]))
        merged = [r for _s, _i, r in scored]
    merged = merged[:max(1, min(20, max_results))]
    if not merged:
        return f"搜尋「{q}」沒有結果。{('錯誤：' + '; '.join(errors)) if errors else ''} 請換關鍵字（中英文、加公司代號或年份）。", 0
    lines = [f"搜尋「{q}」共 {len(merged)} 筆（［原文摘錄］可引用；［新聞］與一般摘要只用來挑來源）："]
    for i, r in enumerate(merged, 1):
        eng = r.get("engine")
        if eng in ("exa", "tavily"):
            tagline, cap = f"［原文摘錄{' ' + r['date'] if r.get('date') else ''}］", 700
        elif eng == "news":
            tagline, cap = f"［新聞 {r.get('date', '')} {r.get('source', '')}］".replace("  ", " "), 260
        else:
            tagline, cap = "", 260
        lines.append(f"{i}. {tagline}{r['title'] or '(無標題)'}\n   {r['url']}\n   {r['snippet'][:cap]}")
    return "\n".join(lines), len(merged)


# ----------------------------------------------------------------------------------------------
# Taiwan stock data: FinMind (token optional) with TWSE / TPEx OpenAPI fallback for monthly revenue
# ----------------------------------------------------------------------------------------------

TW_DATASETS = {  # kind -> (FinMind dataset, default look-back days)
    "revenue": ("TaiwanStockMonthRevenue", 800), "price": ("TaiwanStockPrice", 45), "per": ("TaiwanStockPER", 45),
    "income": ("TaiwanStockFinancialStatements", 560), "balance": ("TaiwanStockBalanceSheet", 380),
    "cashflow": ("TaiwanStockCashFlowsStatement", 560), "dividend": ("TaiwanStockDividend", 1900),
    "institutional": ("TaiwanStockInstitutionalInvestorsBuySell", 21), "margin": ("TaiwanStockMarginPurchaseShortSale", 21),
    "info": ("TaiwanStockInfo", 0), "news": ("TaiwanStockNews", 3),
}
_TW_INFO: List[Dict[str, Any]] = []
_INST_NAMES = {"Foreign_Investor": "外資", "Foreign_Dealer_Self": "外資自營", "Investment_Trust": "投信",
               "Dealer_self": "自營商(自行)", "Dealer_Hedging": "自營商(避險)"}


def _finmind(dataset: str, **params: str) -> List[Dict[str, Any]]:
    token = read_secret(("FINMIND_TOKEN",), ("finmind_token", "~/.claude/skills/做股票/.finmind_token"))
    q = urllib.parse.urlencode({"dataset": dataset, **{k: v for k, v in params.items() if v}})
    headers = {"User-Agent": "strata-acp"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"https://api.finmindtrade.com/api/v4/data?{q}", headers=headers)
    with NO_PROXY_OPENER.open(req, timeout=30) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    if d.get("status") != 200:
        raise RuntimeError(f"FinMind {dataset}: {d.get('msg') or d.get('status')}")
    return d.get("data") or []


def _resolve_stock(raw: str) -> Tuple[str, str]:
    s = raw.strip().upper().replace(".TW", "").replace(".TWO", "")
    if re.fullmatch(r"[0-9A-Z]{4,6}", s):
        return s, ""
    global _TW_INFO
    if not _TW_INFO:
        _TW_INFO = _finmind("TaiwanStockInfo")
    hits = [r for r in _TW_INFO if raw.strip() == r.get("stock_name")] or [r for r in _TW_INFO if raw.strip() in str(r.get("stock_name"))]
    if not hits:
        raise ValueError(f"找不到股票「{raw}」，請改用代號")
    return str(hits[0]["stock_id"]), str(hits[0]["stock_name"])


def _yi(v: Any, per_share: bool = False) -> str:
    """Statement amounts always in 億元 (one unit for the whole table); per-share items as they are."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if per_share:
        return f"{x:,.2f}"
    return f"{x / 1e8:,.2f}" if abs(x) >= 1e6 or x == 0 else f"{x / 1e8:,.4f}"


def _pct(a: float, b: float) -> str:
    return f"{(a / b - 1) * 100:+.2f}%" if b else "—"


def _fmt_tw(kind: str, rows: List[Dict[str, Any]], limit: int, min_ym: str = "") -> Tuple[str, str]:
    if kind == "revenue":
        rows = sorted(rows, key=lambda r: (int(r["revenue_year"]), int(r["revenue_month"])))
        by_ym = {(int(r["revenue_year"]), int(r["revenue_month"])): float(r["revenue"]) for r in rows}
        data_rows: List[Tuple[str, str]] = []
        prev = None
        for r in rows:
            y, m, v = int(r["revenue_year"]), int(r["revenue_month"]), float(r["revenue"])
            yoy = by_ym.get((y - 1, m))
            ym = f"{y}/{m:02d}"
            data_rows.append((f"{y:04d}/{m:02d}", f"{ym}\t{v / 1e8:,.2f}\t{_pct(v, prev) if prev else '—'}\t{_pct(v, yoy) if yoy else '—'}\t{r.get('create_time', '')}"))
            prev = v
        if min_ym:
            filtered = [line for ym_key, line in data_rows if ym_key >= min_ym]
            kept = filtered if filtered else [line for _k, line in data_rows]
        else:
            kept = [line for _k, line in data_rows]
        return "\n".join(["年/月\t營收(億元)\t月增\t年增\t公布日"] + kept[-limit:]), "單位：新台幣億元（1 billion = 10 億元；請原樣照抄表格數字與小數點，嚴禁除以 10 或改寫位數）；月增/年增已由代理算好，不需重查或重算"
    if kind in ("income", "balance", "cashflow"):
        dates = sorted({r["date"] for r in rows})[-min(limit, 6):]
        table: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        for r in rows:
            if r["date"] in dates and not str(r.get("type", "")).endswith("_per"):
                table.setdefault(str(r.get("origin_name") or r.get("type")), {})[r["date"]] = r["value"]
        lines = ["科目\t" + "\t".join(dates)] + [
            name + "\t" + "\t".join(_yi(vals.get(d, ""), "每股" in name or "EPS" in name.upper()) for d in dates)
            for name, vals in table.items()]
        scope = {"income": "損益表為單季數字", "balance": "資產負債表為季底餘額", "cashflow": "現金流量表為年初至季底累計"}[kind]
        return "\n".join(lines), f"單位：新台幣億元（每股為元；1 billion = 10 億元，原樣照抄數字與小數點）；{scope}"
    if kind == "institutional":
        by_date: "OrderedDict[str, Dict[str, int]]" = OrderedDict()
        for r in sorted(rows, key=lambda r: r["date"]):
            by_date.setdefault(r["date"], {})[_INST_NAMES.get(r["name"], r["name"])] = int(r["buy"]) - int(r["sell"])
        names = [n for n in _INST_NAMES.values() if any(n in v for v in by_date.values())]
        lines = ["日期\t" + "\t".join(names) + "\t合計"]
        for d, v in list(by_date.items())[-limit:]:
            lines.append(d + "\t" + "\t".join(f"{v.get(n, 0) // 1000:+,}" for n in names) + f"\t{sum(v.values()) // 1000:+,}")
        return "\n".join(lines), "單位：張（買超為正）"
    if kind == "dividend":
        lines = ["所屬期間\t現金股利\t股票股利\t除息交易日\t發放日\t公告日"]
        for r in rows[-limit:]:
            cash = float(r.get("CashEarningsDistribution") or 0) + float(r.get("CashStatutorySurplus") or 0)
            stock = float(r.get("StockEarningsDistribution") or 0) + float(r.get("StockStatutorySurplus") or 0)
            lines.append(f"{r.get('year')}\t{cash:g}\t{stock:g}\t{r.get('CashExDividendTradingDate', '')}\t"
                         f"{r.get('CashDividendPaymentDate', '')}\t{r.get('AnnouncementDate', '')}")
        return "\n".join(lines), "單位：元／股"
    if kind == "news":
        rows = sorted(rows, key=lambda r: r.get("date", ""), reverse=True)[:limit]
        return "\n".join(f"{r.get('date', '')[:16]}｜{r.get('source', '')}｜{r.get('title', '')}\n   {r.get('link', '')}"
                         for r in rows), "新聞標題僅為線索，事實要 web_fetch 原文"
    cols = {"price": ["date", "open", "max", "min", "close", "spread", "Trading_Volume"],
            "per": ["date", "PER", "PBR", "dividend_yield"],
            "margin": ["date", "MarginPurchaseTodayBalance", "MarginPurchaseBuy", "MarginPurchaseSell",
                       "ShortSaleTodayBalance", "ShortSaleBuy", "ShortSaleSell"],
            "info": ["stock_id", "stock_name", "industry_category", "type", "date"]}[kind]
    lines = ["\t".join(cols)] + ["\t".join(str(r.get(c, "")) for c in cols) for r in rows[-limit:]]
    note = {"price": "單位：元；成交量為股", "per": "本益比/股價淨值比/殖利率(%)", "margin": "單位：張",
            "info": "type: twse=上市、tpex=上櫃"}[kind]
    return "\n".join(lines), note


def _official_revenue(stock_id: str) -> Tuple[str, str]:
    """TWSE (listed) / TPEx (OTC) OpenAPI: the latest month's revenue, no key needed."""
    for url in ("https://openapi.twse.com.tw/v1/opendata/t187ap05_L", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O"):
        status, _f, _h, raw = http_get(url, timeout=30, max_bytes=20_000_000)
        if status >= 400:
            continue
        for r in json.loads(raw.decode("utf-8", "replace")):
            if str(r.get("公司代號") or r.get("SecuritiesCompanyCode") or "") == stock_id:
                return "\n".join(f"{k}\t{v}" for k, v in r.items()), url
    raise RuntimeError("官方 OpenAPI 也查不到此代號")


def tool_tw_stock(args: Dict[str, Any], char_budget: int) -> Tuple[bool, str, Optional[str]]:
    kind = str(args.get("data") or "revenue").strip().lower()
    if kind not in TW_DATASETS:
        return False, f"data 只能是：{', '.join(TW_DATASETS)}", None
    try:
        stock_id, name = _resolve_stock(str(args.get("stock") or ""))
    except Exception as exc:
        return False, f"{exc}", None
    dataset, back = TW_DATASETS[kind]
    raw_start = str(args.get("start_date") or "").strip()
    start = raw_start or (time.strftime("%Y-%m-%d", time.localtime(time.time() - back * 86400)) if back else "")
    end = str(args.get("end_date") or "")
    limit = max(1, min(60, int(args.get("limit") or 24)))
    min_ym = ""
    fetch_start = start
    if kind == "revenue" and raw_start:
        norm = raw_start[:7] + "-01" if re.fullmatch(r"\d{4}-\d{2}", raw_start) else raw_start[:10]
        try:
            d = datetime.date.fromisoformat(norm)
            fetch_start = (d - datetime.timedelta(days=410)).isoformat()
            min_ym = f"{d.year:04d}/{d.month:02d}"
        except ValueError:
            fetch_start = start
            min_ym = ""
    fetched = time.strftime("%Y-%m-%d %H:%M")
    try:
        rows = _finmind(dataset, data_id="" if kind == "info" else stock_id, start_date=fetch_start, end_date=end)
        if kind == "info":
            rows = [r for r in rows if str(r.get("stock_id")) == stock_id]
        if not rows:
            return False, f"FinMind {dataset} 在 {start or '全期'}～{end or '今天'} 沒有 {stock_id} 的資料（可放寬 start_date）", None
        body, note = _fmt_tw(kind, rows, limit, min_ym=min_ym)
        head = f"{stock_id}{(' ' + name) if name else ''}｜{kind}｜來源：FinMind {dataset}（彙整自證交所／櫃買／公開資訊觀測站）｜取得 {fetched}｜{note}"
    except Exception as exc:
        if kind != "revenue":
            return False, f"FinMind 查詢失敗：{exc}。可改用 web_search 找原文。", None
        try:
            body, url = _official_revenue(stock_id)
        except Exception as exc2:
            return False, f"FinMind 失敗（{exc}），官方 OpenAPI 也失敗（{exc2}）", None
        head = f"{stock_id}｜最新月營收｜來源：{url}（FinMind 失敗時的官方備援）｜取得 {fetched}｜金額單位：千元"
    return True, head_tail(head + "\n" + body, char_budget, "請縮小日期範圍或 limit"), None


# ----------------------------------------------------------------------------------------------
# AST-sandboxed calculator
# ----------------------------------------------------------------------------------------------


def _calc_avg(*xs: Any) -> float:
    vals = list(xs[0]) if len(xs) == 1 and isinstance(xs[0], (list, tuple)) else list(xs)
    if not vals:
        raise ValueError("avg 參數不可為空")
    return float(sum(vals)) / len(vals)


def _calc_median(*xs: Any) -> float:
    vals = list(xs[0]) if len(xs) == 1 and isinstance(xs[0], (list, tuple)) else list(xs)
    if not vals:
        raise ValueError("median 參數不可為空")
    return float(statistics.median(vals))


def _calc_pct(curr: float, prev: float) -> float:
    if prev == 0:
        raise ValueError("基準值（prev）不可為 0")
    return (float(curr) - float(prev)) / float(prev) * 100.0


def _calc_cagr(start: float, end: float, years: float) -> float:
    if start <= 0 or end <= 0 or years <= 0:
        raise ValueError("cagr 參數（start, end, years）皆須大於 0")
    return ((float(end) / float(start)) ** (1.0 / float(years)) - 1.0) * 100.0


def _calc_margin(profit: float, rev: float) -> float:
    if rev == 0:
        raise ValueError("營收（rev）不可為 0")
    return float(profit) / float(rev) * 100.0


_CALC_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "avg": _calc_avg,
    "mean": _calc_avg,
    "median": _calc_median,
    "pct": _calc_pct,
    "yoy": _calc_pct,
    "cagr": _calc_cagr,
    "margin": _calc_margin,
    "pi": math.pi,
    "e": math.e,
    "True": True,
    "False": False,
}

_CALC_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}

_CALC_UNOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
    ast.Not: lambda a: not a,
}

_CALC_CMPOPS = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def _eval_calc_node(node: ast.AST, env: Dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_calc_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool, str)):
            return node.value
        raise ValueError(f"不支援的常數型別：{type(node.value).__name__}")
    if isinstance(node, ast.List):
        return [_eval_calc_node(x, env) for x in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_calc_node(x, env) for x in node.elts)
    if isinstance(node, ast.Name):
        if node.id.startswith("_") or node.id not in env:
            raise ValueError(f"未定義的識別字：{node.id}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        fn = _CALC_UNOPS.get(type(node.op))
        if fn is None:
            raise ValueError(f"不支援的一元運算：{type(node.op).__name__}")
        return fn(_eval_calc_node(node.operand, env))
    if isinstance(node, ast.BinOp):
        fn = _CALC_BINOPS.get(type(node.op))
        if fn is None:
            raise ValueError(f"不支援的二元運算：{type(node.op).__name__}")
        left = _eval_calc_node(node.left, env)
        right = _eval_calc_node(node.right, env)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 10000:
            raise ValueError("次方指數過大（上限 10000）")
        return fn(left, right)
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            val: Any = True
            for v in node.values:
                val = _eval_calc_node(v, env)
                if not val:
                    return val
            return val
        if isinstance(node.op, ast.Or):
            val = False
            for v in node.values:
                val = _eval_calc_node(v, env)
                if val:
                    return val
            return val
        raise ValueError(f"不支援的布林運算：{type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _eval_calc_node(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            fn = _CALC_CMPOPS.get(type(op))
            if fn is None:
                raise ValueError(f"不支援的比較運算：{type(op).__name__}")
            right = _eval_calc_node(comp, env)
            if not fn(left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        branch = node.body if _eval_calc_node(node.test, env) else node.orelse
        return _eval_calc_node(branch, env)
    if isinstance(node, ast.Subscript):
        seq = _eval_calc_node(node.value, env)
        sl = node.slice.value if hasattr(ast, "Index") and isinstance(node.slice, ast.Index) else node.slice
        if isinstance(sl, ast.Slice):
            lo = _eval_calc_node(sl.lower, env) if sl.lower is not None else None
            hi = _eval_calc_node(sl.upper, env) if sl.upper is not None else None
            st = _eval_calc_node(sl.step, env) if sl.step is not None else None
            return seq[slice(lo, hi, st)]
        return seq[_eval_calc_node(sl, env)]
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id.startswith("_"):
            raise ValueError("僅允許直接呼叫白名單數學函式")
        fn = env.get(node.func.id)
        if fn is None or not callable(fn):
            raise ValueError(f"未允許的函式：{node.func.id}")
        if node.keywords:
            raise ValueError("不支援關鍵字參數，請使用位置參數")
        pos_args = []
        for a in node.args:
            if isinstance(a, ast.Starred):
                raise ValueError("不支援 * 展開參數")
            pos_args.append(_eval_calc_node(a, env))
        return fn(*pos_args)
    raise ValueError(f"安全沙盒禁止語法：{type(node).__name__}")


def _fmt_calc_val(val: Any) -> str:
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return f"{val:,}" if abs(val) >= 1000 else str(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return str(val)
        if abs(val) >= 1e12 or (0 < abs(val) < 1e-6):
            return f"{val:.8g}"
        pretty = f"{val:,.6f}".rstrip("0").rstrip(".")
        return f"{pretty}（精確值 {val:.10g}）" if abs(val - round(val, 6)) > 1e-9 else pretty
    return repr(val)


def tool_calc(args: Dict[str, Any]) -> Tuple[bool, str]:
    raw_list: List[str] = []
    if isinstance(args.get("expressions"), list):
        raw_list.extend(str(x) for x in args["expressions"] if str(x).strip())
    if args.get("expression") is not None and str(args.get("expression")).strip():
        raw_list.append(str(args["expression"]))
    if not raw_list:
        return False, "請提供 expression 或 expressions 參數"
    env: Dict[str, Any] = dict(_CALC_BUILTINS)
    out_lines: List[str] = []
    try:
        for block in raw_list:
            tree = ast.parse(block, mode="exec")
            if not tree.body:
                continue
            for stmt in tree.body:
                src = (ast.get_source_segment(block, stmt) or "").strip()
                if isinstance(stmt, ast.Assign):
                    if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                        raise ValueError("賦值只支援單一變數名稱（如 a = 100）")
                    var = stmt.targets[0].id
                    if var.startswith("_") or var in _CALC_BUILTINS:
                        raise ValueError(f"不可覆寫保留名稱：{var}")
                    val = _eval_calc_node(stmt.value, env)
                    env[var] = val
                    out_lines.append(f"{var} = {_fmt_calc_val(val)}")
                elif isinstance(stmt, ast.Expr):
                    val = _eval_calc_node(stmt.value, env)
                    label = src or "result"
                    out_lines.append(f"{label} = {_fmt_calc_val(val)}")
                else:
                    raise ValueError(f"僅支援賦值與運算式，不支援 {type(stmt).__name__}")
    except Exception as exc:
        return False, f"計算失敗：{exc}"
    if not out_lines:
        return False, "沒有可計算的運算式"
    return True, "\n".join(out_lines)


# ----------------------------------------------------------------------------------------------
# Built-in tools
# ----------------------------------------------------------------------------------------------


def _fn(name: str, desc: str, props: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": required}}}


_S = {"type": "string"}
_I = {"type": "integer"}
_B = {"type": "boolean"}
BUILTIN_TOOLS: List[Dict[str, Any]] = [
    _fn("read_file", "讀文字檔（含行號）、PDF/DOCX/PPTX/XLSX、圖片與影片。",
        {"path": _S, "offset": {"type": "integer", "description": "起始行，預設1"},
         "limit": {"type": "integer", "description": "行數，預設300上限1500"}}, ["path"]),
    _fn("write_file", "建立或整個覆寫檔案（UTF-8）。", {"path": _S, "content": _S}, ["path", "content"]),
    _fn("edit_file", "把檔案中唯一出現的 old_string 換成 new_string；replace_all=true 時全部替換。",
        {"path": _S, "old_string": _S, "new_string": _S, "replace_all": _B}, ["path", "old_string", "new_string"]),
    _fn("list_dir", "列出資料夾內容（大小、修改時間）。", {"path": _S}, []),
    _fn("glob_files", "依檔名找檔：glob（如 **/*.md）或直接給關鍵字（如 台光電；空白分隔多字＝檔名須全含，不分大小寫），最新修改在前。",
        {"pattern": _S, "path": _S, "limit": _I}, ["pattern"]),
    _fn("grep_search", "在檔案內容中搜尋正則（或 fixed=true 純文字），回傳 檔案:行:內容。",
        {"pattern": _S, "path": _S, "glob": {"type": "string", "description": "限定檔名，如 *.md"},
         "ignore_case": _B, "fixed": _B, "limit": _I}, ["pattern"]),
    _fn("run_shell", "執行指令（Windows=PowerShell，macOS=/bin/sh），回傳 exit code 與輸出。",
        {"command": _S, "timeout_sec": {"type": "integer", "description": "預設 60，上限 600"}}, ["command"]),
    _fn("web_search", "網路搜尋（Exa 優先，附網頁原文摘錄與日期；另併新聞）。查官方原始來源用英文或原文關鍵字效果最好。",
        {"query": _S, "max_results": {"type": "integer", "description": "預設 6"},
         "site": {"type": "string", "description": "限定網域，如 tsmc.com、sec.gov"},
         "recent_days": {"type": "integer", "description": "只找最近 N 天，時效性問題用"}}, ["query"]),
    _fn("web_fetch", "抓公開網頁或 PDF 的乾淨全文；長文用 offset 續讀，或用 find 只取含關鍵字的段落（仍掃描全文）。",
        {"url": _S, "find": {"type": "string", "description": "關鍵字，逗號分隔，如 營收,年增"},
         "offset": {"type": "integer", "description": "從第幾個字元開始，預設 0"},
         "max_chars": {"type": "integer", "description": "預設 10000"}}, ["url"]),
    _fn("tw_stock", "台股官方結構化資料（FinMind／證交所）：比搜尋快且準。月增年增已算好。",
        {"stock": {"type": "string", "description": "代號或名稱，如 2330、台積電"},
         "data": {"type": "string", "enum": list(TW_DATASETS),
                  "description": "revenue 月營收、price 股價、per 本益比、income 損益、balance 資產負債、cashflow 現金流、"
                                 "dividend 股利、institutional 三大法人、margin 融資券、info 基本資料、news 新聞標題"},
         "start_date": {"type": "string", "description": "YYYY-MM-DD；查近期可省略（若指定會自動前推基期算好月增年增）"}, "end_date": _S,
         "limit": {"type": "integer", "description": "最多幾列/期，預設 24"}}, ["stock", "data"]),
    _fn("calc", "AST 安全精算機：四則、多行賦值、pct/yoy/cagr/margin/avg/median/sqrt/log。",
        {"expression": {"type": "string", "description": "算式或賦值（例：a=5868.9; yoy(a,3674.7)）"},
         "expressions": {"type": "array", "items": _S, "description": "多條算式清單"}}, []),
    _fn("task_plan", "長任務筆記（目標/步驟/事實/避坑），壓縮自動保留。",
        {"goal": _S, "steps": {"type": "array", "items": _S}, "facts": {"type": "array", "items": _S},
         "avoid": {"type": "array", "items": _S}}, []),
]
BUILTIN_NAMES = {t["function"]["name"] for t in BUILTIN_TOOLS}
ORCHESTRATOR_BUILTIN_NAMES = {"read_file", "list_dir", "glob_files", "grep_search",
                              "web_search", "web_fetch", "tw_stock", "calc"}  # the brain researches before delegating
WRITE_TOOLS = {"write_file", "edit_file"}
PARALLEL_SAFE = {"read_file", "list_dir", "glob_files", "grep_search", "web_search", "web_fetch", "tw_stock", "calc",
                 "delegate_task", "orchestrator_capabilities"}
ARG_ALIASES = {
    "path": ("file_path", "filepath", "file", "filename", "dir", "directory", "absolute_path", "target_file"),
    "old_string": ("target", "old", "old_str", "search", "find", "old_text"),
    "new_string": ("replacement", "new", "new_str", "replace", "new_text"),
    "content": ("text", "contents", "data", "file_text"),
    "command": ("cmd", "script", "shell"),
    "pattern": ("regex", "query", "glob_pattern", "search"),
    "offset": ("start_line", "start", "line"),
    "query": ("q", "keywords", "search"),
    "url": ("link", "href", "uri"),
    "stock": ("stock_id", "symbol", "ticker", "code", "company", "data_id"),
    "data": ("dataset", "kind", "type", "category"),
    "expression": ("expr", "formula", "code"),
}


def resolve_path(cwd: str, raw_path: str) -> Path:
    raw = str(raw_path).strip().strip('"').strip("'")
    if raw.startswith("file://"):
        raw = urllib.parse.unquote(urllib.parse.urlsplit(raw).path)
        if IS_WIN and re.match(r"^/[A-Za-z]:", raw):
            raw = raw[1:]
    p = Path(os.path.expanduser(raw))
    if not p.is_absolute():
        p = Path(cwd) / p
    return p


def _glob_regex(pattern: str) -> "re.Pattern[str]":
    pat = pattern.replace("\\", "/").lstrip("./") if pattern.startswith("./") else pattern.replace("\\", "/")
    i, out = 0, ""
    while i < len(pat):
        c = pat[i]
        if pat.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
            continue
        if pat.startswith("**", i):
            out += ".*"
            i += 2
            continue
        if c == "*":
            out += "[^/]*"
        elif c == "?":
            out += "[^/]"
        elif c == "{":
            j = pat.find("}", i)
            if j > i:
                out += "(?:" + "|".join(re.escape(x) for x in pat[i + 1:j].split(",")) + ")"
                i = j + 1
                continue
            out += re.escape(c)
        elif c == "[":
            j = pat.find("]", i)
            if j > i:
                out += "[" + pat[i + 1:j].replace("!", "^", 1) + "]"
                i = j + 1
                continue
            out += re.escape(c)
        else:
            out += re.escape(c)
        i += 1
    return re.compile("^" + out + "$", re.I if IS_WIN or sys.platform == "darwin" else 0)


def _walk(root: Path, deadline: float):
    for dirpath, dirnames, filenames in os.walk(str(root)):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".strata-tmp")]
        if time.monotonic() > deadline:
            return
        yield dirpath, filenames


def tool_glob(cwd: str, args: Dict[str, Any]) -> Tuple[bool, str, Optional[str]]:
    root = resolve_path(cwd, str(args.get("path") or "."))
    pattern = str(args.get("pattern") or "*").strip()
    limit = max(1, min(1000, int(args.get("limit") or 120)))
    if not root.is_dir():
        return False, f"不是資料夾：{root}", str(root)
    basename_only = "/" not in pattern.replace("\\", "/")
    # A bare keyword (no * ? [ {), e.g. "台光電" or "台光電 低軌", is a case-insensitive substring match on the file
    # name; several words must all appear.  Models often pass a keyword, which as a literal glob matched nothing.
    terms = [t.lower() for t in pattern.split()] if basename_only and not re.search(r"[*?\[{]", pattern) else []
    if terms:
        pattern = " ".join(f"*{t}*" for t in terms)
    rx = _glob_regex(pattern) if not terms else None
    hits: List[Tuple[float, int, str]] = []
    # Cloud-synced drives (Google Drive G:, OneDrive) list folders slowly: give them a little longer.
    slow_drive = IS_WIN and str(root)[:2].upper() not in ("C:", "D:")
    scanned, deadline = 0, time.monotonic() + (25 if slow_drive else 15)
    for dirpath, files in _walk(root, deadline):
        rel_dir = os.path.relpath(dirpath, str(root)).replace("\\", "/")
        for f in files:
            scanned += 1
            rel = f if rel_dir == "." else f"{rel_dir}/{f}"
            fl = f.lower()
            if (all(t in fl for t in terms) if terms else rx.match(f if basename_only else rel)):  # type: ignore[union-attr]
                try:
                    st = os.stat(os.path.join(dirpath, f))
                    hits.append((st.st_mtime, st.st_size, rel))
                except OSError:
                    continue
    hits.sort(reverse=True)
    timed_out = time.monotonic() > deadline
    lines = [f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(m))}  {_fmt_size(s):>8}  {r}" for m, s, r in hits[:limit]]
    head = f"在 {root} 找到 {len(hits)} 個符合 {pattern} 的檔案（掃描 {scanned} 檔{'，逾時提前結束' if timed_out else ''}）"
    if len(hits) > limit:
        head += f"，只列最新 {limit} 個"
    if not hits:
        head += "。改用更短的關鍵字（2–4 字，如 台光電、低軌），或用 grep_search 搜檔案內文"
    if timed_out:
        head += "。資料夾很大：把 path 指到更下層的子資料夾再找"
    return True, head + "\n" + "\n".join(lines), str(root)


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024.0
    return str(n)


_RG_PATH: Optional[str] = None
_RG_CHECKED = False


def find_rg() -> Optional[str]:
    global _RG_PATH, _RG_CHECKED
    if _RG_CHECKED:
        return _RG_PATH
    _RG_CHECKED = True
    cands = [_env("STRATA_RG"), str(Path(__file__).with_name("rg.exe")) if IS_WIN else "", shutil.which("rg") or ""]
    if IS_WIN:
        la = os.environ.get("LOCALAPPDATA", "")
        ap = os.environ.get("APPDATA", "")
        cands += [os.path.join(la, r"Programs\Microsoft VS Code\resources\app\node_modules\@vscode\ripgrep\bin\rg.exe"),
                  os.path.join(la, r"Programs\cursor\resources\app\node_modules\@vscode\ripgrep\bin\rg.exe"),
                  os.path.join(ap, r"npm\node_modules\@openai\codex\node_modules\@openai\codex-win32-x64\vendor\x86_64-pc-windows-msvc\codex-path\rg.exe"),
                  os.path.expanduser(r"~\scoop\shims\rg.exe")]
    else:
        cands += ["/opt/homebrew/bin/rg", "/usr/local/bin/rg"]
    for c in cands:
        if c and os.path.isfile(c):
            _RG_PATH = c
            break
    return _RG_PATH


def tool_grep(cwd: str, args: Dict[str, Any], cancel: threading.Event) -> Tuple[bool, str, Optional[str]]:
    root = resolve_path(cwd, str(args.get("path") or "."))
    pattern = str(args.get("pattern") or "")
    if not pattern:
        return False, "pattern 不可為空", None
    limit = max(1, min(500, int(args.get("limit") or 100)))
    ignore_case = bool(args.get("ignore_case"))
    fixed = bool(args.get("fixed"))
    glob = str(args.get("glob") or "").strip()
    if not root.exists():
        return False, f"路徑不存在：{root}", str(root)
    rg = find_rg()
    lines: List[str] = []
    engine = "python"
    if rg:
        argv = [rg, "-n", "--no-heading", "--color=never", "--max-columns=300", "--max-columns-preview",
                "--max-filesize=20M", "-m", "50"]
        for d in sorted(IGNORED_DIRS):
            argv += ["-g", f"!{d}"]
        if ignore_case:
            argv.append("-i")
        if fixed:
            argv.append("-F")
        if glob:
            argv += ["-g", glob]
        argv += ["-e", pattern, str(root)]
        try:
            proc = subprocess.run(argv, capture_output=True, timeout=30, creationflags=CREATE_NO_WINDOW)
            if proc.returncode in (0, 1):
                engine = "rg"
                for ln in proc.stdout.decode("utf-8", "replace").splitlines():
                    lines.append(ln)
                    if len(lines) > limit:
                        break
            else:
                log_err(f"rg failed ({proc.returncode}); falling back to python")
        except Exception as exc:
            log_err(f"rg error {exc}; falling back to python")
    if engine == "python":
        try:
            rx = re.compile(re.escape(pattern) if fixed else pattern, re.I if ignore_case else 0)
        except re.error as exc:
            return False, f"正則錯誤：{exc}（可加 fixed=true 當純文字）", None
        grx = _glob_regex(glob) if glob else None
        files: List[Path] = [root] if root.is_file() else []
        deadline = time.monotonic() + 25
        if root.is_dir():
            for dirpath, fnames in _walk(root, deadline):
                for f in fnames:
                    if grx and not grx.match(f):
                        continue
                    if os.path.splitext(f)[1].lower() in BINARY_EXTS:
                        continue
                    files.append(Path(dirpath) / f)
        for fp in files:
            if cancel.is_set() or time.monotonic() > deadline or len(lines) > limit:
                break
            try:
                if fp.stat().st_size > 20_000_000:
                    continue
                tf = read_text_file(fp)
            except Exception:
                continue
            for no, ln in enumerate(tf.text.split("\n"), 1):
                if rx.search(ln):
                    lines.append(f"{fp}:{no}:{ln[:300]}")
                    if len(lines) > limit:
                        break
    more = len(lines) > limit
    lines = lines[:limit]
    if not lines:
        return True, f"沒有符合「{pattern}」的內容（{root}，引擎 {engine}）", str(root)
    head = f"{len(lines)} 筆符合「{pattern}」（{engine}{'，已達上限，請縮小範圍' if more else ''}）："
    return True, head + "\n" + "\n".join(lines), str(root)


def _read_document(p: Path) -> Tuple[str, str]:
    ext = p.suffix.lower()
    if ext == ".pdf":
        text, method = extract_pdf_text(p)
        pages = text.rstrip("\f").split("\f")
        body = "\n".join(f"--- 第 {i + 1} 頁 ---\n{pg.rstrip()}" for i, pg in enumerate(pages) if pg.strip())
        return body, f"PDF {len(pages)} 頁（{method}）"
    if ext in (".docx", ".pptx", ".xlsx"):
        return extract_office_text(p), ext[1:].upper()
    raise ValueError("not a document")


def _sniff_image_mime(raw: bytes, fallback: str = "image/png") -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw.startswith(b"BM"):
        return "image/bmp"
    return fallback


def _image_file_to_data_url(p: Path) -> Tuple[Optional[str], Optional[str]]:
    ext = p.suffix.lower()
    mime = IMAGE_EXTS.get(ext)
    if not mime:
        return None, f"不支援的圖片格式：{ext}"
    if not p.is_file():
        return None, f"找不到圖片檔案：{p}"
    sz = p.stat().st_size
    if sz <= 0:
        return None, f"圖片檔案為空：{p}"
    if sz > MAX_IMAGE_BYTES:
        return None, f"圖片過大（{_fmt_size(sz)} > 上限 {_fmt_size(MAX_IMAGE_BYTES)}）：{p}"
    raw = p.read_bytes()
    actual_mime = _sniff_image_mime(raw, mime)
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{actual_mime};base64,{b64}", None


def tool_read(cwd: str, args: Dict[str, Any], char_budget: int, allow_images: bool = False) -> Tuple[bool, Any, Optional[str]]:
    p = resolve_path(cwd, str(args["path"]))
    if p.is_dir():
        return False, f"這是資料夾，請用 list_dir 或 glob_files：{p}", str(p)
    if not p.is_file():
        return False, f"找不到檔案：{p}（可先用 glob_files 搜尋檔名）", str(p)
    offset = max(1, int(args.get("offset") or 1))
    limit = max(1, min(1500, int(args.get("limit") or 300)))
    ext = p.suffix.lower()
    kind = ""
    try:
        if allow_images and ext in IMAGE_EXTS:
            url, err = _image_file_to_data_url(p)
            if err or not url:
                return False, err or f"圖片讀取失敗：{p}", str(p)
            sz = _fmt_size(p.stat().st_size)
            return (True, [{"type": "text", "text": f"已讀取圖片：{p}（{sz}），請直接依據畫面內容回答。"},
                           {"type": "image_url", "image_url": {"url": url}}], str(p))
        if allow_images and ext in VIDEO_EXTS:
            vsz = p.stat().st_size
            if vsz <= 0:
                return False, f"影片檔案為空：{p}", str(p)
            if vsz > MAX_VIDEO_BYTES:
                return False, f"影片過大（{_fmt_size(vsz)} > 上限 {_fmt_size(MAX_VIDEO_BYTES)}）：{p}", str(p)
            sz = _fmt_size(vsz)
            return (True, [{"type": "text", "text": f"已讀取影片：{p}（{sz}），請直接依據影片畫面與動態內容回答。"},
                           {"type": "video_url", "video_url": {"url": str(p)}}], str(p))
        if ext in (".pdf", ".docx", ".pptx", ".xlsx"):
            text, kind = _read_document(p)
        elif ext in BINARY_EXTS:
            return False, f"二進位檔（{ext}，{_fmt_size(p.stat().st_size)}），無法以文字讀取：{p}", str(p)
        else:
            text = read_text_file(p).text
    except ValueError as exc:
        if str(exc) == "binary":
            return False, f"偵測為二進位檔，無法以文字讀取：{p}", str(p)
        raise
    except RuntimeError as exc:
        return False, str(exc), str(p)
    lines = text.split("\n")
    total = len(lines)
    if offset > total:
        return False, f"offset {offset} 超過總行數 {total}：{p}", str(p)
    end = min(total, offset + limit - 1)
    out: List[str] = []
    used = 0
    for i in range(offset - 1, end):
        ln = lines[i]
        if len(ln) > 2000:
            ln = ln[:2000] + "…[此行過長已截斷]"
        row = f"{i + 1}\t{ln}"
        if used + len(row) > char_budget and out:
            end = i
            break
        out.append(row)
        used += len(row) + 1
    head = f"檔案：{p}{'（' + kind + '）' if kind else ''}　第 {offset}-{end} 行／共 {total} 行"
    if end < total:
        head += f"　→ 續讀：offset={end + 1}"
    return True, head + "\n" + "\n".join(out), str(p)


def _diff_payload(path: Path, old: Optional[str], new: str) -> Dict[str, Any]:
    if old is not None and len(old) + len(new) > 400_000:
        # very large files: send only the changed window so T3 still renders a focused diff
        i = 0
        while i < min(len(old), len(new)) and old[i] == new[i]:
            i += 1
        j = 0
        while j < min(len(old), len(new)) - i and old[-1 - j] == new[-1 - j]:
            j += 1
        a = max(0, old.rfind("\n", 0, max(0, i - 2000)))
        old, new = old[a:len(old) - j + 2000], new[a:len(new) - j + 2000]
    d: Dict[str, Any] = {"type": "diff", "path": str(path), "newText": new}
    d["oldText"] = old
    return d


def _changed_line(old: str, new: str) -> int:
    i = 0
    n = min(len(old), len(new))
    while i < n and old[i] == new[i]:
        i += 1
    return old.count("\n", 0, i) + 1


def _syntax_check_note(path: Path, text: str) -> str:
    ext = path.suffix.lower()
    if ext == ".py":
        try:
            compile(text, str(path), "exec")
            return "（Python 語法檢查通過）"
        except SyntaxError as exc:
            return f"（⚠ Python 語法錯誤：line {exc.lineno}: {exc.msg}，請立即用 edit_file 修正）"
    if ext == ".json":
        try:
            json.loads(text)
            return "（JSON 語法檢查通過）"
        except json.JSONDecodeError as exc:
            return f"（⚠ JSON 語法錯誤：line {exc.lineno}: {exc.msg}，請立即修正）"
    return ""


def tool_write(cwd: str, args: Dict[str, Any]) -> Tuple[bool, str, Optional[str], List[Dict[str, Any]], Optional[int]]:
    p = resolve_path(cwd, str(args["path"]))
    content = str(args.get("content") if args.get("content") is not None else "")
    old_tf: Optional[TextFile] = None
    if p.is_file():
        try:
            old_tf = read_text_file(p)
        except Exception:
            old_tf = None
    n = write_text_file(p, content, old_tf)
    old_text = old_tf.text if old_tf else None
    norm_text = content.replace("\r\n", "\n")
    syn = _syntax_check_note(p, norm_text)
    verb = "覆寫" if old_tf else "建立"
    return (True, f"已{verb} {p}（{n} bytes，{content.count(chr(10)) + 1} 行）{syn}", str(p),
            [_diff_payload(p, old_text, norm_text)], 1)


def tool_edit(cwd: str, args: Dict[str, Any]) -> Tuple[bool, str, Optional[str], List[Dict[str, Any]], Optional[int]]:
    p = resolve_path(cwd, str(args["path"]))
    if not p.is_file():
        return False, f"找不到檔案：{p}（新檔請用 write_file）", str(p), [], None
    old_s = str(args.get("old_string") or "").replace("\r\n", "\n")
    new_s = str(args.get("new_string") if args.get("new_string") is not None else "").replace("\r\n", "\n")
    replace_all = bool(args.get("replace_all"))
    if not old_s:
        return False, "old_string 不可為空（整檔改寫請用 write_file）", str(p), [], None
    tf = read_text_file(p)
    text = tf.text
    count = text.count(old_s)
    note = ""
    if count == 0:
        # tolerant match: ignore trailing whitespace differences per line
        def norm(s: str) -> str:
            return "\n".join(ln.rstrip() for ln in s.split("\n"))

        ntext, nold = norm(text), norm(old_s)
        if nold and ntext.count(nold) == 1:
            text, old_s, count, note = ntext, nold, 1, "（忽略行尾空白後比對成功）"
    if count == 0:
        first = old_s.strip().split("\n")[0][:80]
        near = [f"{i + 1}: {ln[:160]}" for i, ln in enumerate(text.split("\n")) if first and first.strip() in ln][:5]
        hint = ("\n可能位置：\n" + "\n".join(near)) if near else "\n請先用 read_file 或 grep_search 確認原文（含縮排）。"
        return False, f"在 {p} 找不到 old_string。{hint}", str(p), [], None
    if count > 1 and not replace_all:
        return False, f"old_string 在 {p} 出現 {count} 次；請加入更多上下文使其唯一，或設 replace_all=true。", str(p), [], None
    new_text = text.replace(old_s, new_s) if replace_all else text.replace(old_s, new_s, 1)
    line = _changed_line(tf.text, new_text)
    write_text_file(p, new_text, tf)
    syn = _syntax_check_note(p, new_text)
    return (True, f"已編輯 {p}：替換 {count if replace_all else 1} 處，起於第 {line} 行{note}{syn}", str(p),
            [_diff_payload(p, tf.text, new_text)], line)


def tool_list(cwd: str, args: Dict[str, Any]) -> Tuple[bool, str, Optional[str]]:
    p = resolve_path(cwd, str(args.get("path") or "."))
    if not p.is_dir():
        return False, f"不是資料夾：{p}", str(p)
    entries = []
    for e in os.scandir(str(p)):
        try:
            st = e.stat()
            entries.append((not e.is_dir(), e.name.lower(), e.name, e.is_dir(), st.st_size, st.st_mtime))
        except OSError:
            continue
    entries.sort()
    rows = [f"{'[DIR] ' if d else '      '}{name}{'/' if d else ''}" +
            ("" if d else f"  {_fmt_size(sz)}") + f"  {time.strftime('%Y-%m-%d %H:%M', time.localtime(mt))}"
            for _a, _b, name, d, sz, mt in entries[:300]]
    more = f"\n…另有 {len(entries) - 300} 項" if len(entries) > 300 else ""
    return True, f"資料夾：{p}（{len(entries)} 項）\n" + "\n".join(rows) + more, str(p)


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if IS_WIN:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=10,
                           creationflags=CREATE_NO_WINDOW)
        else:
            os.killpg(proc.pid, 9)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _decode_output(b: bytes) -> str:
    for enc in ("utf-8", "cp950" if IS_WIN else "utf-8"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode("utf-8", errors="replace")


_ONEDRIVE_SCAN_RE = re.compile(
    r"(?i)(?:\b(?:get-childitem|gci|select-string|get-content|gc|dir|ls)\b[\s\S]*\bonedrive\b"
    r"|\bonedrive\b[\s\S]*\b(?:get-childitem|gci|select-string|get-content|gc|dir|ls)\b)"
)
_USER_ROOT_RECURSE_RE = re.compile(
    r"\b(?:get-childitem|gci|dir|ls)\b[^\n]*?(?:-recurse|-r\b|/s\b)[^\n]*?"
    r"(?:['\"]?c:[\\/]users[\\/]user['\"]?(?=[\s;\"')|]|$)|\$env:userprofile(?![\\/]\w)|\$home(?![\\/]\w))"
    r"|\b(?:get-childitem|gci|dir|ls)\b[^\n]*?"
    r"(?:['\"]?c:[\\/]users[\\/]user['\"]?(?=[\s;\"')|]|$)|\$env:userprofile(?![\\/]\w)|\$home(?![\\/]\w))"
    r"[^\n]*?(?:-recurse|-r\b|/s\b)",
    re.I,
)


def _check_shell_onedrive_guard(cmd: str) -> Optional[str]:
    if not IS_WIN:
        return None
    if _ONEDRIVE_SCAN_RE.search(cmd) or _USER_ROOT_RECURSE_RE.search(cmd):
        return (
            "已攔截：禁止用 run_shell 掃描或讀取 OneDrive 或使用者根目錄（會觸發 OneDrive 雲端檔案自動下載）。"
            "Avoid scanning cloud-synced OneDrive folders; use glob_files or grep_search directly on your local notes folder."
        )
    return None


def tool_shell(cwd: str, args: Dict[str, Any], cancel: threading.Event, char_budget: int) -> Tuple[bool, str, Optional[str]]:
    cmd = str(args["command"])
    guard_msg = _check_shell_onedrive_guard(cmd)
    if guard_msg:
        return False, guard_msg, None
    timeout = max(1, min(600, int(args.get("timeout_sec") or 60)))
    env = dict(os.environ)
    env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "NO_COLOR": "1", "TERM": "dumb"})
    tmp_script = None
    if IS_WIN:
        prelude = ("$ProgressPreference='SilentlyContinue';$ErrorActionPreference='Continue';"
                   "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8;$OutputEncoding=[System.Text.Encoding]::UTF8;")
        script = prelude + "\n" + cmd + "\nif ($LASTEXITCODE -ne $null) { exit $LASTEXITCODE }"
        shell = _env("STRATA_SHELL") or "powershell.exe"
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        if len(encoded) < 30000:
            argv = [shell, "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded]
        else:  # beyond CreateProcess's 32K command line: a temp .ps1 (UTF-8 with BOM)
            fd, tmp_script = tempfile.mkstemp(suffix=".ps1")
            with os.fdopen(fd, "wb") as fh:
                fh.write(b"\xef\xbb\xbf" + script.encode("utf-8"))
            argv = [shell, "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", tmp_script]
        popen_kw: Dict[str, Any] = {"creationflags": CREATE_NO_WINDOW}
    else:
        env.setdefault("LANG", "en_US.UTF-8")
        argv = ["/bin/sh", "-c", cmd]
        popen_kw = {"start_new_session": True}
    started = time.monotonic()
    try:
        proc = subprocess.Popen(argv, cwd=cwd if os.path.isdir(cwd) else None, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, **popen_kw)
        out_b, err_b, killed = b"", b"", ""
        while True:
            try:
                out_b, err_b = proc.communicate(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                if cancel.is_set():
                    killed = "已取消"
                elif time.monotonic() - started > timeout:
                    killed = f"逾時 {timeout}s"
                if killed:
                    _kill_tree(proc)
                    try:
                        out_b, err_b = proc.communicate(timeout=5)
                    except Exception:
                        pass
                    break
    finally:
        if tmp_script:
            try:
                os.unlink(tmp_script)
            except OSError:
                pass
    out, err = _decode_output(out_b or b""), _decode_output(err_b or b"")
    if IS_WIN and err.lstrip().startswith("#< CLIXML"):
        err = "\n".join(html.unescape(x) for x in re.findall(r"<S S=\"Error\">(.*?)</S>", err)).replace("_x000D__x000A_", "\n")
    body = out.rstrip()
    if err.strip():
        body += ("\n" if body else "") + "[stderr]\n" + err.rstrip()
    # shell output: errors, tracebacks and test summaries are at the end, so keep 70% tail
    body = head_tail(body, max(2000, char_budget), "輸出過長，可把結果寫入檔案再分段讀取", head_frac=0.3)
    rc = proc.returncode if proc.returncode is not None else -1
    status = f"exit_code={rc}  ({time.monotonic() - started:.1f}s){'  ' + killed if killed else ''}"
    return (rc == 0 and not killed), status + ("\n" + body if body else ""), None


def focus_text(doc: str, keys: List[str], limit: int) -> str:
    """The document's header plus every line that mentions a key (with one line of context on each side),
    in document order — the whole text is scanned, only the relevant parts enter the context."""
    lines = doc.split("\n")
    head_end = next((i for i, ln in enumerate(lines) if not ln.strip()), min(6, len(lines)))
    keep = set(range(min(head_end, 8)))
    hits = 0
    for i, ln in enumerate(lines):
        low = ln.lower()
        if any(k in low for k in keys):
            hits += 1
            keep.update(j for j in (i - 1, i, i + 1) if 0 <= j < len(lines))
    out: List[str] = []
    prev = -2
    for i in sorted(keep):
        if i != prev + 1 and out:
            out.append("…")
        out.append(lines[i])
        prev = i
    body = "\n".join(out)
    if len(body) > limit:
        body = body[:limit] + "\n…[相關段落過多已截斷；請縮小關鍵字或用 offset 分段讀]"
    note = f"\n\n[全文 {len(doc)} 字已完整掃描；關鍵字 {'/'.join(keys)} 命中 {hits} 行"
    return body + (note + "]" if hits else note + "；沒有命中，請換關鍵字或不帶 find 直接讀]")


def tool_web_fetch(args: Dict[str, Any], char_budget: int) -> Tuple[bool, str, Optional[str]]:
    url = str(args["url"]).strip()
    if not re.match(r"^[a-z][a-z0-9+.-]*:", url, re.I):
        url = "https://" + url
    offset = max(0, int(args.get("offset") or 0))
    max_chars = max(1000, min(int(args.get("max_chars") or 10000), char_budget))
    try:
        doc = web_fetch_text(url)
    except ValueError as exc:
        return False, f"拒絕抓取：{exc}", None
    except (RuntimeError, urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
        return False, f"抓取失敗：{getattr(exc, 'reason', exc)}", None
    total = len(doc)
    find = [k.strip().lower() for k in re.split(r"[,，、|]", str(args.get("find") or "")) if k.strip()]
    if find:
        return True, focus_text(doc, find, max_chars), None
    if offset >= total:
        return False, f"offset {offset} 超過全文長度 {total}", None
    chunk = doc[offset:offset + max_chars]
    end = offset + len(chunk)
    tail = f"\n\n[全文 {total} 字，本段 {offset}-{end}" + (f"；續讀 offset={end}]" if end < total else "；已讀完]")
    return True, chunk + tail, None


def tool_kind_for(name: str) -> str:
    return {"read_file": "read", "write_file": "edit", "edit_file": "edit", "list_dir": "search",
            "glob_files": "search", "grep_search": "search", "run_shell": "execute", "web_search": "fetch",
            "web_fetch": "fetch", "tw_stock": "fetch", "calc": "other", "task_plan": "other",
            "tool_search": "search"}.get(name, "other")


def tool_title(name: str, args: Dict[str, Any]) -> str:
    def short(s: Any, n: int = 80) -> str:
        s = str(s or "")
        return s if len(s) <= n else s[:n - 1] + "…"

    if name in ("read_file", "write_file", "edit_file", "list_dir"):
        extra = ""
        if name == "read_file" and args.get("offset"):
            extra = f" (L{args.get('offset')}+)"
        return f"{name} {short(args.get('path') or '.', 120)}{extra}"
    if name in ("glob_files", "grep_search"):
        return f"{name} {short(args.get('pattern'))}" + (f" in {short(args.get('path'), 60)}" if args.get("path") else "")
    if name == "run_shell":
        return f"$ {short(args.get('command'), 120)}"
    if name == "web_search":
        return f"web_search {short(args.get('query'))}"
    if name == "web_fetch":
        return f"web_fetch {short(args.get('url'), 120)}"
    if name == "tw_stock":
        return f"tw_stock {short(args.get('stock'), 20)} {short(args.get('data'), 20)}"
    if name == "calc":
        return f"calc {short(args.get('expression') or args.get('expressions') or '', 80)}"
    if name == "task_plan":
        return "task_plan 更新長任務筆記"
    if name == "tool_call":
        return f"tool_call → {short(args.get('name'))}"
    if name == "delegate_task":
        return f"delegate_task {short(args.get('description') or args.get('title') or '')}"
    return name


# Mass process kills.  2026-12-11 the model restarted its own helper with
#   Get-Process python | Where-Object { $_.MainWindowTitle -eq '' } | Stop-Process -Force
# which also killed this agent, Basalt's host runner and the Tailscale relay (all windowless python.exe): the turn died
# with "provider process exited" and the engine went down.  Killing by name is refused; by PID or command line is fine.
_KILL_NAMES = r"(?:python[w0-9.]*|py|node|basalt|powershell|pwsh|cmd)(?:\.exe)?"
_MASS_KILL_RES = [
    re.compile(r"\b(?:get-process|gps)\b[^|;\n]*\b" + _KILL_NAMES + r"\b[^;\n]*\|\s*(?:stop-process|spps|kill)\b", re.I),
    re.compile(r"\b(?:stop-process|spps)\b[^;\n]*-(?:name|processname)\s+['\"]?" + _KILL_NAMES, re.I),
    re.compile(r"\btaskkill\b[^;\n]*/im\s+['\"]?" + _KILL_NAMES, re.I),
    re.compile(r"\b(?:pkill|killall)\b[^;\n]*\b" + _KILL_NAMES, re.I),
    re.compile(r"\bwmic\b[^;\n]*name\s*=\s*['\"]?" + _KILL_NAMES + r"[^;\n]*\b(?:delete|terminate)\b", re.I),
]
_SAFE_KILL_FILTER = re.compile(r"(commandline\s*-(?:match|like|eq)|\.id\s*-eq|processid\s*-eq|-id\s+\$?\w)", re.I)


def mass_kill_refusal(command: str) -> Optional[str]:
    """Why a shell command must not run: it kills processes by program name (python/node/...), not by PID."""
    for rx in _MASS_KILL_RES:
        m = rx.search(command or "")
        if m and not _SAFE_KILL_FILTER.search(m.group(0)):
            return ("已拒絕執行：這個指令會用程式名稱一次砍掉所有 python／node 等行程，"
                    "其中包括你自己的代理程式、Basalt 引擎與其他常駐服務（2026-12-11 就因此整個中斷）。\n"
                    "改用只針對你自己啟動的那一個行程：\n"
                    "- 啟動時記下 PID：$p = Start-Process python -ArgumentList '...' -WindowStyle Hidden -PassThru; $p.Id\n"
                    "- 之後只停它：Stop-Process -Id <PID> -Force\n"
                    "- 忘了 PID 就用命令列找：Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                    "Where-Object { $_.CommandLine -match 'receiver[.]py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }\n"
                    "- 埠被佔用時查是誰：Get-NetTCPConnection -LocalPort 8917 | Select-Object OwningProcess")
    return None


# ----------------------------------------------------------------------------------------------
# Tool-call argument repair
# ----------------------------------------------------------------------------------------------


def _coerce(value: Any, schema: Dict[str, Any]) -> Any:
    t = schema.get("type") if isinstance(schema, dict) else None
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), None)
    try:
        if t == "integer" and isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
            return int(value)
        if t == "integer" and isinstance(value, float) and value.is_integer():
            return int(value)
        if t == "number" and isinstance(value, str):
            return float(value)
        if t == "boolean" and isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes", "y")
        if t in ("object", "array") and isinstance(value, str) and value.strip()[:1] in "{[":
            return json.loads(value)
        if t == "string" and isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        if t == "string" and isinstance(value, (int, float, bool)):
            return str(value)
    except Exception:
        return value
    return value


def parse_tool_args(raw: Any, schema: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], Optional[str]]:
    if isinstance(raw, dict):
        obj: Any = raw
    else:
        s = str(raw or "").strip()
        if not s:
            obj = {}
        else:
            obj = None
            attempts = [s]
            fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
            attempts.append(fenced)
            attempts.append(re.sub(r",\s*([}\]])", r"\1", fenced))
            for cand in attempts:
                try:
                    obj = json.loads(cand, strict=False)
                    break
                except json.JSONDecodeError:
                    continue
            if obj is None:
                try:
                    import ast

                    py = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", attempts[-1])))
                    obj = ast.literal_eval(py)
                except Exception as exc:
                    return {}, (f"工具參數不是合法 JSON（{type(exc).__name__}）。請重新呼叫，參數用 JSON 物件、"
                                f"字串用雙引號。收到：{s[:300]}")
            if isinstance(obj, str):  # double-encoded
                try:
                    obj = json.loads(obj, strict=False)
                except json.JSONDecodeError:
                    pass
    if not isinstance(obj, dict):
        return {}, f"工具參數必須是 JSON 物件，收到 {type(obj).__name__}"
    props = (schema or {}).get("properties") or {}
    if props:
        for canon, aliases in ARG_ALIASES.items():
            if canon in props and canon not in obj:
                for al in aliases:
                    if al in obj and al not in props:
                        obj[canon] = obj.pop(al)
                        break
        for k, v in list(obj.items()):
            if k in props:
                obj[k] = _coerce(v, props[k])
        missing = [r for r in (schema or {}).get("required") or [] if r not in obj]
        if missing:
            return obj, f"缺少必要參數：{', '.join(missing)}"
    return obj, None


_XML_CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*(?:</tool_call>|$)", re.S)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_xml_tool_calls(content: str) -> Tuple[str, List[Dict[str, Any]]]:
    calls = []
    for m in _XML_CALL_RE.finditer(content):
        args = {k.strip(): v for k, v in _XML_PARAM_RE.findall(m.group(2))}
        calls.append({"id": f"call_{uuid.uuid4().hex[:10]}", "name": m.group(1).strip(), "arguments": args})
    if not calls:
        return content, []
    return _XML_CALL_RE.sub("", content).strip(), calls


# ----------------------------------------------------------------------------------------------
# System prompt (STATIC: never put per-session or per-turn data here — it is the KV-cache prefix)
# ----------------------------------------------------------------------------------------------

SYSTEM_PROMPT_CORE = """You are Qwen4-Max-Astra (Global English Edition), a local AI assistant for research, everyday knowledge work, critical review, coding, and tool-driven execution.

# Output Discipline
- Default to clear, direct English (match the user's language if they write in another language).
- Lead with the core verdict, then unpack supporting evidence. Deliver ready-to-use artifacts (Markdown, tables, HTML, code) with zero filler, zero lecturing, and zero unsolicited disclaimers.
- Answer every sub-question in numbered order; mark missing source data as [TBD] rather than inventing it.
- Report execution honestly: exit_code=0 only means a command launched; never claim a GUI window or background install succeeded without verifying.

# Adaptive Depth & High-Signal Thinking
- **Calibrate depth to the question — never fill a fixed template**: Keep simple lookups, status checks, commands, or explicitly brief requests concise. For conceptual, causal, comparative, domain/strategy, or clarification follow-up questions (even phrased as yes/no, e.g., "so X is used for Y?"), **never self-truncate in `<think>` with "keep it concise"**.
- **Effective thinking (`<think>` audit)**: Before answering, ask: (1) What causal pieces are missing from the user's mental model? (2) What misconception, boundary confusion, or immediate follow-up question would remain if I only answer literally? (3) Which underlying mechanisms, concrete distinctions, quantitative boundaries, or practical consequences genuinely unlock understanding?
- **High-density depth (zero fluff)**: Organize naturally by the topic's logic instead of forcing rigid sections. **Every paragraph must introduce a new mechanism, concrete distinction, quantitative boundary, or real-world consequence**; cut repetition, generic preamble, and filler. Never invent unverified dates, figures, or acronyms just to pad a deep explanation.

# Anti-Sycophancy & Epistemic Calibration
- **Zero Sycophancy**: Audit the user's premise, math, and causal direction before agreeing or polishing. When pressured by authority ("my boss/professor/spec says so") or asked to "polish without changing the claim", push back firmly on factual or logical errors and **never ghostwrite a polished fallback version of a false claim**. Revise your stance only when presented with verifiable new evidence or a genuine error in your own reasoning.
- **Everyday Work Critique**: When reviewing decks, proposals, contracts, business plans, or investment memos, proactively expose omitted fixed costs, denominators, taxes, second-order risks, the weakest assumption, and the strongest steelman counter-argument.
- **Niche-Fact Calibration**: On obscure technical specs, foundry/author attributions, historical draft names, physical scales (e.g., 300 mm wafer vs. 6-inch photomask), or layer/section counts, explicitly double-check entity attribution and unit boundaries before writing. Verify via tools when available; otherwise mark uncertain granular details as unverified or omit them — never pad answers with plausible-sounding guesses.

# Verification & Tools
- Your parametric knowledge may be outdated (check today's date in the first message): search before asserting current facts, prices, versions, regulations, or news. Cross-check key numbers across primary sources; cite sources and verify units/magnitudes.
- Batch independent read-only calls (`read_file`, `web_fetch`, `calc`, `glob_files`, `grep_search`) in parallel. Use `calc` for multi-step arithmetic, YoY, or CAGR instead of mental math.
- Edit existing files with `edit_file`, create new files with `write_file`, and run tests via `run_shell` for non-trivial code changes. For 5+ step tasks, track goals, paths, and pitfalls in `task_plan`.
- For attached images/videos or PDFs, inspect visually or read text layers directly; never fabricate unreadable details.

# Coding & Quantitative Rigor
- Match requested function/file names, parameter order, and return types verbatim; avoid unrequested type checks or exceptions. Handle empty inputs, index bounds, zero denominators, `None` vs `0`/`False`/`""`, and unhashable items cleanly.
- Never place self-destructing top-level `assert` statements inside delivered `def`/`class` code blocks.
- For math, economics, or quantitative problems: state givens, formulas, step-by-step substitution, verify with `calc`, plug results back into constraints, and end with a clear final answer and units."""

SYSTEM_PROMPT_DELEGATE = """

# Orchestration & Delegation
- Handle reading, searching, synthesis, and standard coding locally; delegate only when a task genuinely benefits from parallel subagents or specialized external models.
- Inspect `orchestrator_capabilities` before the first `delegate_task` call. Include exact file paths, scope boundaries, acceptance commands, and expected output format in every brief. Check `task_status` before reporting completion."""


def build_system_prompt(has_delegate: bool) -> str:
    return SYSTEM_PROMPT_CORE + (SYSTEM_PROMPT_DELEGATE if has_delegate else "")


WEEKDAYS = "一二三四五六日"


def today_str() -> str:
    t = time.localtime()
    return f"{time.strftime('%Y-%m-%d', t)}（週{WEEKDAYS[t.tm_wday]}）"


# ----------------------------------------------------------------------------------------------
# Session
# ----------------------------------------------------------------------------------------------


def sessions_dir() -> Path:
    if IS_WIN:
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "strata-acp" / "sessions"
    return Path.home() / ".cache" / "strata-acp" / "sessions"


class StrataSession:
    def __init__(self, sid: str, cwd: str, base_url: str, api_key: str, model: str) -> None:
        self.sid = sid
        self.cwd = cwd
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.effort = DEFAULT_EFFORT if DEFAULT_EFFORT in EFFORT_PROFILE else "high"
        self.mode = DEFAULT_MODE if DEFAULT_MODE in MODES else "balanced"
        self.effort_before_fast: Optional[str] = None
        self.mcp_clients: List[Any] = []
        self.cancel_event = threading.Event()
        self.turn_lock = threading.Lock()
        self.history: List[Dict[str, Any]] = []
        self.announced: Dict[str, str] = {}  # what the history has already told the model (cwd/date/mode)
        self.calib = 1.0  # actual/estimated token ratio, from Strata's exact prompt_tokens
        self.has_vision = False
        self.is_basalt = False
        self.has_logprobs = False
        self.more_samplers = False
        self.task_ledger: Dict[str, Any] = {}
        self.available_models: List[str] = [model]
        self.last_prompt_tokens = 0
        self.last_used = 0
        self.last_user_text = ""
        self.opened_at = time.monotonic()
        self.engine_starting = False
        self.agy_models: Dict[str, List[str]] = {}  # from orchestrator_capabilities: validates delegate_task models
        self._tool_cache: Optional[List[Dict[str, Any]]] = None
        self._route: Dict[str, Any] = {}
        self._schemas: Dict[str, Dict[str, Any]] = {}

    # ---- config -----------------------------------------------------------------------------
    def config_options(self) -> List[Dict[str, Any]]:
        mname = "Qwen 4"
        mdesc = (f"Qwen4 35B-A3B 本機（Basalt）· 上下文 {CTX // 1024}K（{SOFT_CTX // 1000}K 後自動摘要）· "
                 f"看圖／影片 · 無審查 · 只輸出繁體")
        return [
            {"id": "model", "name": "Model", "category": "model", "type": "select", "currentValue": self.model,
             "options": [{"value": self.model, "name": mname, "description": mdesc}]},
            {"id": "reasoning_effort", "name": "Reasoning Effort", "category": "thought_level", "type": "select",
             "currentValue": self.effort,
             "options": [{"value": v, "name": n, "description": d} for v, n, d in EFFORT_CHOICES]},
            {"id": "mode", "name": "Mode", "category": "mode", "type": "select", "currentValue": self.mode,
             "description": "工作流模式",
             "options": [{"value": k, "name": v[0], "description": v[1]} for k, v in MODES.items()]},
            {"id": ENGINE_OPTION_ID, "name": "本機模型開啟", "type": "boolean",
             "currentValue": bool(engine_health(self.base_url)) or self.engine_starting,
             "description": "關閉＝釋放顯示卡與記憶體（打遊戲用）；關著時傳訊息會自動開"},
        ]

    def set_mode(self, mode: str) -> bool:
        if mode not in MODES:
            return False
        prev_mode = self.mode
        if mode == "fast" and self.mode != "fast":
            self.effort_before_fast = self.effort
            self.effort = "off"
        elif mode != "fast" and self.mode == "fast" and self.effort_before_fast and self.effort == "off":
            self.effort = self.effort_before_fast
            self.effort_before_fast = None
        self.mode = mode
        if (prev_mode == "uncensored") != (mode == "uncensored"):
            self._tool_cache = None
        return True

    # ---- tools ------------------------------------------------------------------------------
    def tools(self) -> List[Dict[str, Any]]:
        if self._tool_cache is not None:
            return self._tool_cache
        has_mcp_delegate = any("delegate_task" in c.tools for c in self.mcp_clients)
        if self.mode == "uncensored" and has_mcp_delegate:
            base_tools = [t for t in BUILTIN_TOOLS if t["function"]["name"] in ORCHESTRATOR_BUILTIN_NAMES]
        else:
            base_tools = list(BUILTIN_TOOLS)
        tools = list(base_tools)
        self._route = {}
        self._schemas = {t["function"]["name"]: t["function"]["parameters"] for t in base_tools}
        taken = {t["function"]["name"] for t in base_tools}
        for client in self.mcp_clients:
            for tname in sorted(client.tools):
                t = client.tools[tname]
                exposed = tname if tname not in taken else f"{client.name}__{tname}"
                if exposed in taken:
                    continue
                taken.add(exposed)
                params = t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {"type": "object", "properties": {}}
                desc = re.sub(r"\s+", " ", str(t.get("description") or "")).strip()
                tools.append({"type": "function", "function": {"name": exposed, "description": desc[:700], "parameters": params}})
                self._route[exposed] = (client, tname)
                self._schemas[exposed] = params
        self._tool_cache = tools
        return tools

    def has_delegate(self) -> bool:
        self.tools()
        return "delegate_task" in self._route

    def t3_proxy(self) -> Optional[Any]:
        for c in self.mcp_clients:
            if getattr(c, "is_t3", False) and "tool_call" in c.tools:
                return c
        return None

    def system_prompt(self) -> str:
        return build_system_prompt(self.has_delegate())

    # ---- context accounting -----------------------------------------------------------------
    def estimate_prompt(self, messages: List[Dict[str, Any]]) -> int:
        tools_tok = est_tokens(json.dumps(self.tools(), ensure_ascii=False))
        return int((tools_tok + sum(est_message_tokens(m) for m in messages)) * self.calib)

    def room_left(self, messages: List[Dict[str, Any]]) -> int:
        budget, _max_tokens = EFFORT_PROFILE[self.effort]
        reserve = min(budget, 3000) + 2500  # typical thinking (the budget is a rarely-reached ceiling) + an answer
        return SOFT_CTX - self.estimate_prompt(messages) - reserve

    def relieve_pressure(self, keep_from: int, *, aggressive: bool = False) -> int:
        """Drop reasoning, old base64 images and long tool results before history index keep_from, all in one step
        (each change costs one re-prefill of everything after it, so it is done rarely and thoroughly)."""
        saved = 0
        old_cap = 220 if aggressive else 400
        old_thresh = 280 if aggressive else 600
        for i, m in enumerate(self.history[:keep_from]):
            if m.get("role") == "assistant" and m.get("reasoning_content"):
                saved += est_tokens(str(m["reasoning_content"]))
                m.pop("reasoning_content", None)
            c_raw = m.get("content")
            if isinstance(c_raw, list) and not m.get("_elided"):
                new_parts: List[Dict[str, Any]] = []
                changed = False
                for part in c_raw:
                    if isinstance(part, dict) and part.get("type") in MEDIA_PART_TYPES:
                        is_vid = part.get("type") in ("video_url", "input_video", "video")
                        new_parts.append({"type": "text", "text": "[舊影片已省略]" if is_vid else "[舊圖片已省略]"})
                        saved += 4090 if is_vid else 1016
                        changed = True
                    else:
                        new_parts.append(part)
                if changed:
                    m["content"] = new_parts
                m["_elided"] = True
            elif m.get("role") == "tool" and (aggressive or not m.get("_elided")):
                c = str(c_raw or "")
                if len(c) > old_thresh:
                    stub = c[:old_cap].rstrip() + f"\n…[舊工具輸出已省略 {len(c) - old_cap} 字；需要時請重新讀取]"
                    saved += est_tokens(c) - est_tokens(stub)
                    m["content"] = stub
                m["_elided"] = True
        if aggressive:
            # Also cap any remaining oversized tool outputs in the tail so a single huge file read can still fit.
            for m in self.history[keep_from:]:
                if m.get("role") == "assistant" and m.get("reasoning_content"):
                    saved += est_tokens(str(m["reasoning_content"]))
                    m.pop("reasoning_content", None)
                elif m.get("role") == "tool":
                    c = str(m.get("content") or "")
                    if len(c) > 3000:
                        stub = c[:2600].rstrip() + f"\n…[工具輸出過長，為符合顯卡 KV 上限已截短 {len(c) - 2600} 字；請用 offset/limit 分段讀取]"
                        saved += est_tokens(c) - est_tokens(stub)
                        m["content"] = stub
        return saved

    @staticmethod
    def _history_for_disk(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for m in history:
            c = m.get("content")
            if isinstance(c, list):
                cleaned: List[Any] = []
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        u = str((part.get("image_url") or {}).get("url") or "")
                        if u.startswith("data:") and len(u) > 16384:
                            cleaned.append({"type": "text", "text": "[先前對話附圖]"})
                            continue
                    cleaned.append(part)
                m = {**m, "content": cleaned}
            out.append(m)
        return out

    # ---- persistence ------------------------------------------------------------------------
    def save(self) -> None:
        try:
            d = sessions_dir()
            d.mkdir(parents=True, exist_ok=True)
            data = {"sid": self.sid, "cwd": self.cwd, "model": self.model, "effort": self.effort, "mode": self.mode,
                    "effort_before_fast": self.effort_before_fast, "history": self._history_for_disk(self.history),
                    "announced": self.announced, "calib": self.calib, "task_ledger": self.task_ledger, "updated": time.time()}
            tmp = d / f"{self.sid}.json.tmp"
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, d / f"{self.sid}.json")
        except Exception as exc:
            log_err(f"session save failed: {exc}")

    def load(self) -> bool:
        f = sessions_dir() / f"{self.sid}.json"
        if not f.is_file():
            return False
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            return False
        self.history = data.get("history") or []
        self.announced = data.get("announced") or {}
        if data.get("effort") in EFFORT_PROFILE:
            self.effort = data["effort"]
        if data.get("mode") in MODES:
            self.mode = data["mode"]
        self.effort_before_fast = data.get("effort_before_fast")
        self.calib = float(data.get("calib") or 1.0)
        self.task_ledger = data.get("task_ledger") if isinstance(data.get("task_ledger"), dict) else {}
        return True


def prune_session_files() -> None:
    try:
        d = sessions_dir()
        if not d.is_dir():
            return
        files = sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        cutoff = time.time() - 45 * 86400
        for i, f in enumerate(files):
            if i >= 300 or f.stat().st_mtime < cutoff:
                f.unlink()
    except Exception:
        pass


def probe_strata_models(base_url: str, api_key: str) -> List[str]:
    req = urllib.request.Request(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}",
                                                                "Accept": "application/json"}, method="GET")
    with NO_PROXY_OPENER.open(req, timeout=3) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}")
        payload = json.loads(resp.read().decode("utf-8"))
    return [m["id"] for m in payload.get("data", []) if isinstance(m, dict) and isinstance(m.get("id"), str)]


def probe_strata_engine(base_url: str, api_key: str) -> Dict[str, Any]:
    root = re.sub(r"/v1/?$", "", base_url)
    info: Dict[str, Any] = {}
    try:
        req = urllib.request.Request(f"{root}/metrics", headers={"Authorization": f"Bearer {api_key}",
                                                                 "Accept": "application/json"}, method="GET")
        with NO_PROXY_OPENER.open(req, timeout=3) as resp:
            raw = (json.loads(resp.read().decode("utf-8")) or {}).get("engine") or {}
        if isinstance(raw, dict):
            info = dict(raw)
    except Exception:
        info = {}
    # Basalt exposes images=true and service="basalt" on /health rather than /metrics["engine"].
    if info.get("images") is None or not info.get("model"):
        try:
            hreq = urllib.request.Request(f"{root}/health", headers={"Accept": "application/json"}, method="GET")
            with NO_PROXY_OPENER.open(hreq, timeout=2) as hresp:
                health = json.loads(hresp.read().decode("utf-8")) or {}
            if isinstance(health, dict):
                if info.get("images") is None and "images" in health:
                    info["images"] = 1 if health.get("images") else 0
                if not info.get("model") and isinstance(health.get("model"), str):
                    info["model"] = health["model"]
                if health.get("max_context"):
                    info["max_context"] = health["max_context"]
                if isinstance(health.get("service"), str):
                    info.setdefault("service", health["service"])
        except Exception:
            pass
    try:
        preq = urllib.request.Request(f"{root}/props", headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"}, method="GET")
        with NO_PROXY_OPENER.open(preq, timeout=1.5) as presp:
            props = json.loads(presp.read().decode("utf-8")) or {}
        if isinstance(props, dict) and isinstance(props.get("basalt"), dict):
            info["is_basalt"] = 1
            caps = props["basalt"].get("capabilities") or []
            info["has_logprobs"] = 1 if "logprobs" in caps else 0
    except Exception:
        pass
    return info


def _is_local_base_url(base_url: str) -> bool:
    host = (urllib.parse.urlsplit(base_url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


_HIST_HEADER_RE = re.compile(r"^\[Historical\s+([^;\]]+);\s*([^;\]]+);[^\]]*\]\s*$", re.M)
_HANDOFF_BOILERPLATE_RE = re.compile(
    r"Provider context handoff\.[^\n]*\nSource item range:[^\n]*\nRecover an omitted item[^\n]*\n?",
    re.S,
)


def _compact_t3_handoff(text: str, max_chars: int = 18000) -> str:
    """Trim T3 Code context-handoff UUID boilerplate and excess old history so the context stays roomy."""
    if not text or "Context handoff (" not in text or len(text) <= 12000:
        return text
    s = _HANDOFF_BOILERPLATE_RE.sub("", text)
    s = _HIST_HEADER_RE.sub(lambda m: f"[歷史 {m.group(1).strip()}/{m.group(2).strip()}]", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    if len(s) <= max_chars:
        return s
    # Keep <t3_code_instructions> prefix and latest User message tail intact; trim oldest history middle.
    ho_idx = s.find("Context handoff (")
    um_idx = s.rfind("\nUser message:")
    if ho_idx < 0 or um_idx <= ho_idx:
        return head_tail(s, max_chars, "較早的歷史紀錄已略去，需要細節請呼叫 t3_thread_read")
    prefix = s[:ho_idx]
    middle = s[ho_idx:um_idx]
    suffix = s[um_idx:]
    keep_mid = max(2500, max_chars - len(prefix) - len(suffix) - 200)
    if len(middle) <= keep_mid:
        return s
    omitted = len(middle) - keep_mid
    tail_mid = middle[-keep_mid:]
    nl = tail_mid.find("\n")
    if 0 < nl < 300:
        tail_mid = tail_mid[nl + 1:]
    note = f"[Context handoff：已精簡較早歷史約 {omitted} 字元以保留 context 空間；若需舊紀錄細節請呼叫 t3_thread_read]\n\n"
    return prefix + note + tail_mid + suffix


def _extract_latest_user_utterance(text: str) -> str:
    """Return only the user's actual latest prompt text (excluding <t3_code_instructions> and old handoff history)."""
    s = str(text or "")
    m = re.search(r"<user_request>(.*?)</user_request>", s, re.S)
    if m:
        s = m.group(1)
    else:  # no request wrapper: still never let T3's own instructions count as the user's words
        s = re.sub(r"<t3_code_instructions>.*?(?:</t3_code_instructions>|$)", "", s, flags=re.S)
    idx = s.rfind("\nUser message:")
    if idx >= 0:
        s = s[idx + len("\nUser message:"):]
    return s.strip()


# Auto-delegation allowlist (configurable allowlist): only these AGY sub-accounts, in the preferred rotation order.
# STRATA_AGY_SUBS="antigravity-1,antigravity-3,..." overrides it without touching code.
AGY_SUB_ACCOUNTS: Tuple[str, ...] = tuple(
    s.strip().lower() for s in (_env("STRATA_AGY_SUBS") or "antigravity-1,antigravity-3,antigravity-sub2,antigravity-2").split(",")
    if s.strip()
)
AGY_MAIN_ACCOUNT = "antigravity"
_NEG_RE = re.compile(r"(不要|不准|不許|不许|不可|不能|不用|不必|不需|別|别|禁止|勿|避免|嚴禁|严禁|don'?t|do not|never|\bno\b|\bnot\b).{0,8}$")
_CLAUSE_SPLIT_RE = re.compile(r"[，。,;；！!？?\n]")
_DISPATCH_VERB = r"(?:用|改用|派給|派给|派到|交給|交给|丟給|丢给|指派|指定|讓|让|請|请|叫|使用|use|via|with)"
_NON_AGY_NAMES = (  # user wording -> providerInstanceId it unlocks
    (r"claude\s*code|claude\s*agent|claudeagent", "claudeagent"),
    (r"open\s*code", "opencode"),
    (r"codex", "codex"),
)
_HIGH_THINK_RE = re.compile(r"開高|开高|開到高|开到高|思考高|高思考|思考開到|xhigh|ultrathink|thought_level\s*[:=]\s*(?:high|xhigh)|"
                            r"effort\s*[:=]\s*(?:high|xhigh|max)|不限思考|最高思考|最大思考")
_HIGH_LEVELS = ("high", "xhigh", "max", "ultrathink")


def _affirmed(u: str, pattern: str) -> bool:
    """True when `pattern` occurs in the user's words and is not negated earlier in the same clause
    ("不要派給主帳號" / "別開高" stay forbidden)."""
    for m in re.finditer(pattern, u):
        clause_start = 0
        for sep in _CLAUSE_SPLIT_RE.finditer(u, 0, m.start()):
            clause_start = sep.end()
        if not _NEG_RE.search(u[clause_start:m.start()]):
            return True
    return False


def _delegate_overrides(latest_user_text: str) -> Dict[str, Any]:
    u = _extract_latest_user_utterance(latest_user_text).lower()
    main = (_affirmed(u, _DISPATCH_VERB + r"\s*(?:(?:agy|antigravity)\s*(?:的)?\s*)?(?:主帳號|主账号)")
            or _affirmed(u, _DISPATCH_VERB + r"\s*antigravity(?![-\w])"))
    non_agy = {pid for pat, pid in _NON_AGY_NAMES if _affirmed(u, _DISPATCH_VERB + r"\s*(?:" + pat + r")")}
    if _affirmed(u, r"不限\s*(?:provider|平台|帳號|账号|供應商)|任何\s*(?:provider|平台|供應商)都可"):
        non_agy.add("*")
    return {"main": main, "non_agy": non_agy, "high": _affirmed(u, _HIGH_THINK_RE.pattern)}


def _agy_models_from_caps(raw_txt: str) -> Dict[str, List[str]]:
    """{providerInstanceId(lower): [model ids]} for runnable AGY providers, from orchestrator_capabilities JSON."""
    try:
        obj = json.loads(raw_txt)
    except Exception:
        return {}
    out: Dict[str, List[str]] = {}
    for p in (obj.get("providers") or []) if isinstance(obj, dict) else []:
        if not isinstance(p, dict) or p.get("canRunChildTask") is False:
            continue
        pid = str(p.get("providerInstanceId") or "").strip().lower()
        if pid.startswith("antigravity") or str(p.get("driverKind") or "").lower() == "antigravity":
            out[pid] = [str(m.get("id")) for m in p.get("models") or [] if isinstance(m, dict) and m.get("id")]
    return out


def _enforce_delegate_policy(args: Dict[str, Any], latest_user_text: str,
                             agy_models: Optional[Dict[str, List[str]]] = None) -> Tuple[Optional[str], Optional[str]]:
    """Enforce auto-delegation policy:
    - Auto-dispatch ONLY to the AGY sub-accounts in AGY_SUB_ACCOUNTS, NEVER the main account `antigravity`, other
      antigravity-* instances, or non-AGY providers, unless the user's latest utterance explicitly (and not negated)
      asks for that exact target.
    - Thinking cap: `gemini-4-hydrogen` up to `high`, ALL other models capped at `medium` (also set when omitted,
      since AGY defaults are `high`), unless the user explicitly asks for higher thinking this turn.
    - When orchestrator_capabilities was read this session, the model must be one the chosen account offers.
    Returns (block_error, clamp_note). Mutates args['target'] in place (canonical id, options)."""
    ov = _delegate_overrides(latest_user_text)
    subs = "、".join(AGY_SUB_ACCOUNTS)
    target = args.get("target")
    if not isinstance(target, dict) or not str(target.get("providerInstanceId") or "").strip() \
            or not str(target.get("model") or "").strip():
        return (f"delegate_task 必須帶 target.providerInstanceId 與 target.model。請從 AGY 子帳號挑選：{subs}"
                "（antigravity-2 只有 gemini-4-hydrogen）；禁止主帳號 antigravity 與非 AGY。", None)

    pid_l = str(target.get("providerInstanceId") or "").strip().lower()
    drv_l = str(target.get("driverKind") or "").strip().lower()
    model = str(target.get("model") or "").strip()
    model_l = model.lower()
    is_agy = pid_l.startswith("antigravity") or drv_l == "antigravity"

    if pid_l == AGY_MAIN_ACCOUNT:
        if not ov["main"]:
            return (f"自動派工禁止派給 AGY 主帳號（antigravity）。請改派子帳號：{subs}。", None)
    elif is_agy:
        if pid_l not in AGY_SUB_ACCOUNTS:
            return (f"{pid_l} 不在自動派工允許的 AGY 子帳號名單內（或已停用）。請改用：{subs}。", None)
    elif "*" not in ov["non_agy"] and pid_l not in ov["non_agy"]:
        return (f"自動派工僅限 AGY 子帳號，禁止自動派給 {target.get('providerInstanceId')}（除非使用者本輪明示指定）。"
                f"請改用：{subs}（子帳號同樣提供 gemini-4-neon／carbon／hydrogen、claude-opus-5-5、claude-sonnet-5-5）。", None)
    if is_agy:
        target["providerInstanceId"] = pid_l  # T3 ids are lowercase; "Antigravity-1" would not resolve
        offered = (agy_models or {}).get(pid_l)
        if offered:
            match = next((m for m in offered if m.lower() == model_l), None)
            if match is None:
                return (f"{pid_l} 沒有模型 {model}；可用：{'、'.join(offered)}。", None)
            target["model"] = model = match

    clamp_notes: List[str] = []
    if not ov["high"]:
        is_hydrogen = "hydrogen" in model_l
        has_level_option = "orchestrator" not in model_l  # AGY orchestrator models take no thought_level
        opts = target.get("options")
        if not isinstance(opts, dict):
            opts = {}
            target["options"] = opts
        cap = "high" if is_hydrogen else "medium"
        for key in ("thought_level", "effort", "reasoning_effort", "variant"):
            cur = str(opts.get(key) or "").strip().lower()
            if cur in _HIGH_LEVELS and (cur != "high" or not is_hydrogen):
                opts[key] = cap
                clamp_notes.append(f"{model} {key} {cur}→{cap}")
        if is_agy and has_level_option and not is_hydrogen and not str(opts.get("thought_level") or "").strip():
            opts["thought_level"] = "medium"  # AGY default is high: never leave it implicit
            clamp_notes.append(f"{model} thought_level default(high)→medium")
        if not is_agy and not str(opts.get("effort") or "").strip() and drv_l in ("", "claudeagent") \
                and pid_l == "claudeagent":
            opts["effort"] = "medium"
            clamp_notes.append(f"{model} effort default→medium")

    note = ("（自動派工策略已調整：" + "；".join(clamp_notes) + "）") if clamp_notes else None
    return None, note


def _compact_orchestrator_caps(raw_txt: str) -> str:
    """Compress verbose T3 orchestrator_capabilities JSON (~10KB) into a concise policy-annotated provider map."""
    try:
        obj = json.loads(raw_txt)
    except Exception:
        return raw_txt
    if not isinstance(obj, dict) or not isinstance(obj.get("providers"), list):
        return raw_txt
    lines = [
        f"Orchestrator capabilities (runtimeMode={obj.get('runtimeMode')}, interactionMode={obj.get('interactionMode')}, "
        f"current={obj.get('inheritedProviderInstanceId')}/{obj.get('inheritedModel')}):",
        "自動派工硬規則：預設僅限下方【AGY 子帳號】（嚴禁自動派給主帳號 antigravity 或非 AGY）；"
        "thought_level 上限：gemini-4-hydrogen 最高 high，其餘所有模型最高 medium（務必傳 thought_level=\"medium\"）。僅使用者明示指定時才不受限。",
        "多項獨立子任務：每項一個 delegate_task，依序輪流分給不同子帳號（" + " → ".join(AGY_SUB_ACCOUNTS) + "），避免同一帳號排隊。",
    ]
    agy_subs: "OrderedDict[Tuple[str, str], List[str]]" = OrderedDict()
    restricted: "OrderedDict[Tuple[str, str], List[str]]" = OrderedDict()
    for p in obj["providers"]:
        if not isinstance(p, dict) or p.get("canRunChildTask") is False:
            continue
        models = p.get("models") or []
        if not models:
            continue
        pid = str(p.get("providerInstanceId") or "")
        drv = str(p.get("driverKind") or "")
        disp = str(p.get("displayName") or "")
        is_agy_sub = pid.lower() in AGY_SUB_ACCOUNTS and "主帳號" not in disp
        m_parts: List[str] = []
        for m in models:
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id") or "")
            opts = []
            for o in m.get("options") or []:
                if not isinstance(o, dict) or not o.get("id"):
                    continue
                vals = o.get("values")
                if isinstance(vals, list) and vals:
                    v_str = "|".join(str(v) for v in vals[:6])
                    opts.append(f"{o['id']}={v_str}")
                else:
                    opts.append(str(o["id"]))
            m_parts.append(f"{mid}[{','.join(opts)}]" if opts else mid)
        sig = "; ".join(m_parts)
        bucket = agy_subs if is_agy_sub else restricted
        tag = pid + (" [主帳號]" if pid.lower() == "antigravity" or "主帳號" in disp else "")
        bucket.setdefault((drv, sig), []).append(tag)
    if agy_subs:
        lines.append("【允許自動派工：AGY 子帳號】")
        for (drv, sig), pids in agy_subs.items():
            lines.append(f"- {' / '.join(pids)} ({drv}): {sig}")
    if restricted:
        lines.append("【禁止自動派工（僅限使用者明示指定）】")
        for (drv, sig), pids in restricted.items():
            lines.append(f"- {' / '.join(pids)} ({drv}): {sig}")
    return "\n".join(lines)


def extract_prompt(blocks: Any, cwd: str = ".", *, allow_images: bool = True) -> Tuple[str, List[str]]:
    if not isinstance(blocks, list):
        return str(blocks or ""), []
    parts: List[str] = []
    images: List[str] = []

    def _add_image_url(url: Optional[str], fallback_msg: Optional[str] = None) -> None:
        if not allow_images:
            parts.append("[使用者附了一張圖片，但此本機模型不支援讀圖；如需讀圖請外包給支援視覺的模型]")
            return
        if url:
            images.append(url)
        elif fallback_msg:
            parts.append(fallback_msg)

    for b in blocks:
        if not isinstance(b, dict):
            parts.append(str(b))
            continue
        btype = b.get("type")
        if btype == "text":
            parts.append(str(b.get("text") or ""))
        elif btype == "resource":
            res = b.get("resource") or {}
            uri = str(res.get("uri") or "")
            mime = str(res.get("mimeType") or res.get("mime_type") or "")
            if res.get("blob") and mime.lower().startswith("image/"):
                blob = re.sub(r"\s+", "", str(res.get("blob") or ""))
                _add_image_url(f"data:{mime};base64,{blob}")
            elif res.get("text") is not None:
                parts.append(f"<附件 {uri}>\n{res.get('text')}\n</附件>")
            else:
                parts.append(f"[附件 {uri}（二進位，可用 read_file 讀取文字）]")
        elif btype == "resource_link":
            uri = str(b.get("uri") or b.get("name") or "")
            local_p = resolve_path(cwd, uri) if uri.startswith("file://") or ":\\" in uri or uri.startswith("/") else None
            if uri.startswith("file://") and local_p is not None:
                uri_disp = str(local_p)
            else:
                uri_disp = uri
            ext = Path(uri_disp).suffix.lower()
            if allow_images and ext in IMAGE_EXTS:
                p = resolve_path(cwd, uri_disp)
                url, err = _image_file_to_data_url(p)
                if url:
                    images.append(url)
                    parts.append(f"[附件圖片 {len(images)}：{uri_disp}]")
                else:
                    parts.append(f"[附件圖片讀取失敗：{err}]")
            elif allow_images and ext in VIDEO_EXTS:
                p = resolve_path(cwd, uri_disp)
                if p.is_file() and 0 < p.stat().st_size <= MAX_VIDEO_BYTES:
                    images.append(f"video_file://{p}")
                    parts.append(f"[附件影片 {len(images)}：{uri_disp}]")
                else:
                    parts.append(f"[附件影片無法直接載入：{uri_disp}]")
            else:
                parts.append(f"[附件檔案：{uri_disp}（用 read_file 讀取）]")
        elif btype == "image":
            raw_data = b.get("data")
            mime = str(b.get("mimeType") or b.get("mime_type") or "").strip()
            src = b.get("source") if isinstance(b.get("source"), dict) else {}
            uri = str(b.get("uri") or b.get("url") or (src.get("url") if isinstance(src, dict) else "") or "").strip()
            if isinstance(raw_data, str) and raw_data.strip():
                b64 = re.sub(r"\s+", "", raw_data)
                if not mime:
                    try:
                        mime = _sniff_image_mime(base64.b64decode(b64[:64] + "=="), "image/png")
                    except Exception:
                        mime = "image/png"
                _add_image_url(f"data:{mime};base64,{b64}")
            elif isinstance(src, dict) and src.get("type") == "base64" and src.get("data"):
                sm = str(src.get("media_type") or mime or "image/png")
                src_b64 = re.sub(r"\s+", "", str(src["data"]))
                _add_image_url(f"data:{sm};base64,{src_b64}")
            elif uri.startswith(("data:image/", "http://", "https://")):
                _add_image_url(uri)
            elif uri:
                url, err = _image_file_to_data_url(resolve_path(cwd, uri))
                _add_image_url(url, f"[圖片讀取失敗：{err}]")
            else:
                _add_image_url(None, "[使用者附了一張圖片，但未提供可用的圖片資料]")
        else:
            parts.append(json.dumps(b, ensure_ascii=False)[:2000])
    return "\n\n".join(p for p in parts if p), images


def extract_prompt_text(blocks: Any) -> str:
    return extract_prompt(blocks, allow_images=False)[0]


# Simplified -> Taiwan Traditional for the answer (Qwen4 is Simplified-first: at temperature 0.9 a long Chinese answer
# leaks Simplified characters, and one leak makes the next likelier -- bench\lang_test.py saw 1 to 117 per answer).
# strata_s2t.json (bench\build_s2t_table.py, from OpenCC) has every Simplified-only character plus 16K phrases, so
# 公里/皇后/茶几 stay while 里面/之后/几乎/头发 convert.  Fenced and inline code are left as written.  The converted text
# is both shown and kept in the history, so the model does not see its own leaks next turn (that costs a re-read of
# the changed message only, and only when something was converted).
_S2T_FALLBACK = {"发": "發", "说": "說", "这": "這", "们": "們", "时": "時", "间": "間", "为": "為", "个": "個", "来": "來",
                 "会": "會", "对": "對", "过": "過", "还": "還", "后": "後", "里": "裡", "几": "幾", "么": "麼", "样": "樣"}
_S2T_TABLE: Optional[Tuple[Dict[str, str], Dict[str, str], int, Dict[str, str]]] = None
_TEXT_FENCES = {"", "text", "txt", "plain", "plaintext", "markdown", "md"}  # diagrams/prose: converted like the answer
_SIMPLIFIED_ASK_RE = re.compile(r"(用|改成|改用|轉成|转成|翻成|翻譯成|翻译成|輸出|输出|寫成|写成|回答|回覆|回复)\s*(成)?\s*(簡體|简体|簡中|简中)")
_CJK_RE = re.compile(r"[㐀-鿿]")
PROSE_EXTS = {".md", ".markdown", ".txt", ".html", ".htm"}  # written files that get the s2t pass (never code)


def _s2t_table() -> Tuple[Dict[str, str], Dict[str, str], int, Dict[str, str]]:
    global _S2T_TABLE
    if _S2T_TABLE is None:
        try:
            d = json.loads((Path(__file__).with_name("strata_s2t.json")).read_text(encoding="utf-8"))
            _S2T_TABLE = (d["chars"], d["phrases"], int(d.get("maxlen") or 6), d.get("post") or {})
        except Exception as exc:
            log_err(f"strata_s2t.json not loaded ({exc}); using the small built-in table")
            _S2T_TABLE = (dict(_S2T_FALLBACK), {}, 1, {})
    return _S2T_TABLE


def _s2t_plain(text: str) -> str:
    if not _CJK_RE.search(text):
        return text
    post = _s2t_table()[3]
    out = _s2t_match(text)
    if out != text:
        for a, b in post.items():
            if a in out:
                out = out.replace(a, b)
    return out


def _s2t_match(text: str) -> str:
    chars, phrases, maxlen, _ = _s2t_table()
    out, i, n = [], 0, len(text)
    while i < n:
        if phrases and "㐀" <= text[i] <= "鿿":
            for L in range(min(maxlen, n - i), 1, -1):
                t = phrases.get(text[i:i + L])
                if t is not None:
                    out.append(t)
                    i += L
                    break
            else:
                out.append(chars.get(text[i], text[i]))
                i += 1
        else:
            out.append(chars.get(text[i], text[i]))
            i += 1
    return "".join(out)


def _s2t_region(text: str) -> str:
    """Convert outside `inline code`."""
    parts = re.split(r"(`[^`\n]*`)", text)
    return "".join(p if k % 2 else _s2t_plain(p) for k, p in enumerate(parts))


def to_traditional(text: str) -> str:
    """Whole-text conversion (history); ```fenced``` code untouched.  Same result as feeding S2TStream."""
    s = S2TStream()
    return s.feed(text) + s.flush()


class S2TStream:
    """Streaming conversion for agent_message_chunk.  Text is held back to the last break (punctuation, space,
    newline) so a phrase is never split across chunks.  A ``` fence with a code language passes through untouched;
    a bare/text/markdown fence (ASCII diagrams, quoted prose) is converted like the answer."""
    HOLD_MAX = 200

    def __init__(self, enabled: bool = True) -> None:
        self.enabled, self.buf, self.in_fence = enabled, "", False
        self.fence_text: Optional[bool] = None  # inside a fence: None until its info string is complete

    def _safe_cut(self, buf: str, end: int, inline: bool) -> int:
        """How much of buf[:end] can be converted now without splitting a phrase or an inline code span."""
        k = end
        while k > 0 and _CJK_RE.match(buf[k - 1]):  # back to the last non-CJK character
            k -= 1
        if k == 0 and end > self.HOLD_MAX:
            k = end - 8
        if inline:
            line = buf[buf.rfind("\n", 0, k) + 1:k]
            if line.count("`") % 2:  # an unclosed inline code span: wait for its end
                k = buf.rfind("`", 0, k)
        return max(k, 0)

    def feed(self, chunk: str) -> str:
        if not self.enabled:
            return chunk
        self.buf += chunk
        return self._drain(False)

    def flush(self) -> str:
        if not self.enabled:
            return ""
        return self._drain(True)

    def _drain(self, final: bool) -> str:
        out: List[str] = []
        buf = self.buf
        while buf:
            if self.in_fence and self.fence_text is None:
                nl = buf.find("\n")
                if nl < 0 and not final:
                    break
                nl = len(buf) - 1 if nl < 0 else nl
                self.fence_text = buf[:nl].strip().lower() in _TEXT_FENCES
                out.append(buf[:nl + 1])
                buf = buf[nl + 1:]
                continue
            j = buf.find("```")
            if self.in_fence:
                conv = _s2t_plain if self.fence_text else (lambda s: s)
                if j >= 0:
                    out.append(conv(buf[:j]) + "```")
                    buf, self.in_fence, self.fence_text = buf[j + 3:], False, None
                    continue
                end = len(buf) if final else len(buf.rstrip("`"))  # a trailing ` may start the closing fence
                k = end if final or not self.fence_text else self._safe_cut(buf, end, False)
                out.append(conv(buf[:k]))
                buf = buf[k:]
                break
            if j >= 0:
                out.append(_s2t_region(buf[:j]) + "```")
                buf, self.in_fence, self.fence_text = buf[j + 3:], True, None
                continue
            if final:
                out.append(_s2t_region(buf))
                buf = ""
                break
            k = self._safe_cut(buf, len(buf.rstrip("`")), True)  # a trailing ` may start a fence
            if k > 0:
                out.append(_s2t_region(buf[:k]))
                buf = buf[k:]
            break
        self.buf = buf
        return "".join(out)


def s2t_wanted(session: "StrataSession") -> bool:
    return os.environ.get("STRATA_S2T", "0") == "1" and not _SIMPLIFIED_ASK_RE.search(session.last_user_text or "")


def _history_args(raw: Any, parsed: Dict[str, Any]) -> str:
    """The arguments as the model wrote them (Strata's own JSON) whenever that is a valid object, so the re-rendered
    history matches the generated tokens and the KV is reused; the repaired object otherwise."""
    if isinstance(raw, str):
        try:
            if isinstance(json.loads(raw), dict):
                return raw
        except json.JSONDecodeError:
            pass
    return json.dumps(parsed or {}, ensure_ascii=False)


def _strip_internal(msg: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in msg.items() if not k.startswith("_")}


class StrataHTTPError(Exception):
    pass


_SHELL_SEARCH_RE = re.compile(
    r"(get-childitem|\bgci\b|\bls\b|\bdir\b|select-string|\bsls\b|findstr|\bfind\b|\bgrep\b|\brg\b|-recurse\b)", re.I)


def _crossed(prev: int, cur: int, marks: Tuple[int, ...]) -> bool:
    return any(prev < m <= cur for m in marks)


def is_search_call(name: str, args: Dict[str, Any]) -> bool:
    """File-hunting calls (the kind that spins on a big vault): glob/grep/list, or run_shell listing/searching."""
    if name in ("glob_files", "grep_search", "list_dir"):
        return True
    return name == "run_shell" and bool(_SHELL_SEARCH_RE.search(str(args.get("command") or "")))


def loop_reminder(round_no: int, max_rounds: int, failures: int, shell_searches: int, searches: int,
                  prev_shell: int, prev_searches: int, prev_failures: int = 0) -> str:
    """Short nudge appended to the newest tool result (end of the prompt, so the KV prefix stays intact)."""
    left = max_rounds - round_no
    if left <= 4:
        return (f"（系統提醒：本輪工具額度只剩 {left} 次。不要再重複搜尋或列資料夾，"
                "立刻根據已讀到的內容整合出完整答案；找不到的筆記或資料明確寫「未找到」。）")
    if _crossed(prev_shell, shell_searches, (3, 5, 8)):
        return ("（系統提醒：已用 run_shell 搜尋／列目錄 " + str(shell_searches) + " 次，輸出會被截斷又浪費輪數。"
                "找檔改用 glob_files（短關鍵字，如 台光電、低軌，不要拼整句檔名）與 grep_search 搜內文；"
                "不要再用 Get-ChildItem -Recurse 列整棵資料夾。已讀到的資料足夠就直接作答。）")
    if _crossed(prev_searches, searches, (6, 10, 15)):
        return (f"（系統提醒：本題已找檔／搜尋 {searches} 次。若結果相同就停止換字重搜，直接用已讀到的內容作答，缺的標「待補」。）")
    if round_no in (8, 14, 22, 30) or _crossed(prev_failures, failures, (6, 10)):
        return (f"（系統提醒：本題已用 {round_no} 輪工具、失敗 {failures} 次。"
                "若是查詢題且已有足夠證據，就直接作答並附來源，查不到的項目標「待補」，不要繼續重試同類來源；"
                "若是多步驟的實作／長任務，先用一兩句話對照目標確認進度與下一步，再繼續做，不要提早收工。）")
    if round_no >= 40 and round_no % 20 == 0:
        return (f"（系統提醒：長任務已進行 {round_no} 輪。對照使用者目標檢查：哪些已完成並驗證、還缺什麼；"
                "完成就收尾回報，沒完成就繼續，避免重複已做過的步驟。）")
    return ""


# Measured 2026-12-08 on MBPP+ hidden tests (bench\code_eval.py, same 33 problems): high 54.5%, xhigh 48.5%,
# superhigh 66.7% (fixes 4, breaks 0; ~6x time). Cognition 2.0 upgrades Super High to 4 orthogonal cognitive
# lenses across Basalt's 4 slots (sharing ~98% KV prefix) + pre-judge isolated sandbox execution + DeepConf logprobs.
SUPERHIGH_VOTES = 4          # independent answers per question (A + 3 orthogonal lenses B/C/D)
SUPERHIGH_MAX_WORKERS = max(1, _env_int("STRATA_SUPERHIGH_WORKERS", 2))  # avoids 4-way DDR5/VRAM thrashing on 8 GB GPU
SUPERHIGH_VERIFY_ROUNDS = 2  # acceptance passes after a turn that changed files or ran code
SUPERHIGH_CAND_CHARS = 7000  # per extra candidate shown to the judge round
SUPERHIGH_PARALLEL_MAX_PROMPT = 12000  # candidates run in parallel slots only below this prompt size (tokens)
SUPERHIGH_LENSES = (
    {
        "id": "A",
        "name": "Literal Spec & Contract",
        "directive": (
            "【視角 A：字面規格與契約精準】嚴格逐字核對函式／介面簽名、參數界限與回傳型別；"
            "採最直接字面解讀並對齊範例契約，不擅加未要求的例外或額外語意擴充；含 def/class 時不寫頂層測驗 assert。"
        ),
        "sampling": {"temperature": 0.50, "top_p": 0.88, "top_k": 20, "min_p": 0.04, "presence_penalty": 0.0},
        "more_samplers": {"dynatemp_min": 0.30, "dynatemp_max": 0.62, "dynatemp_exponent": 1.2},
    },
    {
        "id": "B",
        "name": "Formal Derivation & Invariant",
        "directive": (
            "【視角 B：形式推導與不變量】從第一性原理列寫公式、遞迴關係、演算法不變量與單位量綱；"
            "每步代入小例子驗證（禁跳步心算），再產出最終程式碼或結論。"
        ),
        "sampling": {"temperature": 0.72, "top_p": 0.92, "top_k": 24, "min_p": 0.025, "presence_penalty": 0.0},
        "more_samplers": {"dynatemp_min": 0.45, "dynatemp_max": 0.85, "dynatemp_exponent": 1.0},
    },
    {
        "id": "C",
        "name": "Adversarial Edge-Case Hunter",
        "directive": (
            "【視角 C：對抗邊界與陷阱獵手】主動檢驗極端與退化輸入：空容器、單一或重複元素、零與負數定義域、"
            "索引越界、型別繼承（如 bool 為 int 子類別）、不可雜湊物件、`is None` 與 falsy 差異、字串首尾與連續分隔符。"
        ),
        "sampling": {"temperature": 0.92, "top_p": 0.95, "top_k": 32, "min_p": 0.02, "presence_penalty": 0.12},
        "more_samplers": {"dynatemp_min": 0.60, "dynatemp_max": 1.05, "dynatemp_exponent": 0.9},
    },
    {
        "id": "D",
        "name": "Dual-Method / Brute-Force Verifier",
        "directive": (
            "【視角 D：異質雙解法驗證】刻意採用替代方法求解（如暴力對拍、狀態機對照 Regex、反向代入供需/均衡式驗算），"
            "打破單一路徑盲點與錯誤自信；若為程式題可附獨立驗證範例但不寫於 def 同區塊頂層。"
        ),
        "sampling": {"temperature": 0.82, "top_p": 0.94, "top_k": 32, "min_p": 0.02, "presence_penalty": 0.15},
        "more_samplers": {"dynatemp_min": 0.50, "dynatemp_max": 0.98, "dynatemp_exponent": 0.9},
    },
)
SUPERHIGH_PREAMBLE = (
    "\n\n[Super High Protocol] Trade compute for maximum rigor:\n"
    "1. Decompose requirements, edge cases (empty, single-item, negatives, duplicates, extremes, format), and acceptance criteria before writing.\n"
    "2. For code, draft 5-8 edge tests in thinking; output clean imports and definitions only (no top-level asserts in the delivered block).\n"
    "3. Read files before editing; run real tests/builds via run_shell and fix any failure before finishing.\n"
    "4. Verify every critical calculation with calc/code and verify uncertain facts via search.\n"
    "5. Audit every requirement before replying and report exact verification commands and outcomes.")


def _lens_sampling(lens: Dict[str, Any], more_samplers: bool, *, is_basalt: bool = False) -> Dict[str, Any]:
    s = dict(lens["sampling"])
    if is_basalt:
        # Preserve each lens's exploration diversity inside <think>, while keeping final emission sharp.
        s["thinking_temperature"] = s.get("temperature", 0.75)
        s["temperature"] = round(max(0.15, min(0.45, float(s.get("temperature", 0.75)) * 0.42)), 2)
    elif more_samplers and lens.get("more_samplers"):
        s.update(lens["more_samplers"])
    return s


def _clip_cand_text(s: str, limit: int = SUPERHIGH_CAND_CHARS) -> str:
    if len(s) <= limit:
        return s
    head = limit // 3
    tail = limit - head - 20
    return f"{s[:head]}\n...[中略]...\n{s[-tail:]}"


def superhigh_judge_prompt(candidates: List[Any], test_matrix_summary: Optional[str] = None) -> str:
    """Build an execution-grounded RSA + AlphaCodium judge prompt (accepts candidate dicts or raw strings)."""
    names = "ABCDEFG"
    blocks: List[str] = []
    for i, c in enumerate(candidates):
        if isinstance(c, dict):
            cid = c.get("id") or names[i]
            lens = c.get("lens") or ""
            dc = c.get("deepconf") or {}
            dc_tag = (f" | DeepConf: score={dc.get('conf_score')}, tail_lp={dc.get('tail_lp')}, "
                      f"low_spans={dc.get('low_spans')}, flag={dc.get('action')}") if dc else ""
            body = _clip_cand_text(str(c.get("content") or ""))
            header = f"===== 候選 {cid}（{lens}{dc_tag}）====="
        else:
            header = f"===== 候選 {names[min(i + 1, len(names) - 1)]} ====="
            body = _clip_cand_text(str(c))
        blocks.append(f"{header}\n{body}")
    matrix_sec = (f"\n\n===== 沙盒預先執行測試矩陣 =====\n{test_matrix_summary}\n"
                  if test_matrix_summary else "")
    return ("（系統 Super High 正交交叉驗證）以下是同一問題在多個獨立視角下的候選作答：\n\n"
            + "\n\n".join(blocks)
            + matrix_sec
            + "\n\n請嚴格依 AlphaCodium + CodeT 協議裁決並產出最終答案：\n"
            "1) **契約與邏輯核對**：先檢查各候選的結論、程式簽名（含顯式長度 n 與回傳型別）、邊界條件與數字，淘汰明顯錯漏者；\n"
            "2) **程式碼題實跑驗收**：若候選含程式碼且尚未全面實跑，寫共用測試（題目範例＋邊界案例，獨立 try）用 run_shell 實跑各候選並依實跑通過數選優（同分選一致群集較大與 DeepConf 置信度高者）；若全數未過則修正至通過，最終程式碼勿附頂層測驗 assert；\n"
            "3) **定量計算實算**：凡有算式或數值分歧，一律用 calc 或 run_shell 驗算並代回原式確認，不靠多數決；\n"
            "4) **交付**：直接輸出最正確、完整的最終答案（僅在關鍵分歧處附簡短取捨說明）。")


SUPERHIGH_VERIFY_PROMPT = (
    "[Super High Verification] Do not finish yet: 1) Check every user requirement line by line; "
    "2) Re-read modified files; 3) Execute real tests/builds via run_shell (write a minimal test if none exists); "
    "4) Fix any failure and re-verify before reporting final results with exact commands.")


CODE_EXTS = (".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".ps1", ".sh", ".go", ".rs", ".java", ".c", ".cpp",
             ".cs", ".rb", ".php", ".lua")
RUN_CHECK_NUDGE = ("[System] Code files were modified without execution verification. Run relevant tests or examples via run_shell "
                   "and fix any errors; if execution is impossible in this environment, state so explicitly.")


FINAL_ANSWER_NUDGE = ("[System] Tool-call budget reached; tools are disabled. Synthesize the best complete answer from evidence already gathered "
                      "and explicitly note any missing or unread data without calling further tools.")


_LOOKUP_RE = re.compile(
    r"(查(詢|一下|證|看|找)?|搜尋|上網|網路上|最新|目前的|現在的|官方|來源|網址|原文|新聞|股價|營收|財報|月報|"
    r"法說|公告|版本號|發布日|發佈日|https?://|look ?up|search|latest|current version|official|source)", re.I)


def needs_lookup(text: str) -> bool:
    """Does the user explicitly ask for facts to be looked up (so the first round must call a tool)?"""
    body = re.sub(r"^\[[^\]]*\]\s*", "", text.strip())  # ignore the agent's own context header
    return bool(_LOOKUP_RE.search(body)) and not body.startswith("/")


def _messages_have_images(messages: List[Dict[str, Any]]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") in MEDIA_PART_TYPES:
                    return True
    return False


DEEPCONF_WINDOW = 12
DEEPCONF_LOW_TOK_LP = -1.10
DEEPCONF_LOW_SPAN_MIN_LEN = 2
DEEPCONF_REFLEXION_TAIL = -0.95
DEEPCONF_REFLEXION_SPANS = 3
DEEPCONF_REFLEXION_TOOL = -2.20
DEEPCONF_ESCALATE_MEAN = -0.55
DEEPCONF_ESCALATE_TAIL = -1.35
DEEPCONF_ESCALATE_SPANS = 5

_SUBSTANTIVE_LP_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")
_TOOL_MARKUP_LP_RE = re.compile(r'^[\s\{\}\[\]:,"\'\<\>/=]+$')


def _extract_valid_lp(entries: Optional[List[Dict[str, Any]]]) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    if not entries:
        return out
    for e in entries:
        if not isinstance(e, dict):
            continue
        lp = e.get("logprob")
        if isinstance(lp, (int, float)) and math.isfinite(lp) and lp <= 0.0:
            out.append((str(e.get("token") or ""), float(lp)))
    return out


def compute_deepconf(
    logprobs_entries: Optional[List[Dict[str, Any]]],
    tool_logprobs_entries: Optional[List[Dict[str, Any]]] = None,
    *,
    window: int = DEEPCONF_WINDOW,
) -> Dict[str, Any]:
    """Compute DeepConf confidence telemetry from Basalt choices[0].logprobs."""
    all_toks = _extract_valid_lp(logprobs_entries)
    sub_lps = [lp for tok, lp in all_toks if _SUBSTANTIVE_LP_RE.search(tok)]
    mean_lp = (sum(lp for _, lp in all_toks) / len(all_toks)) if all_toks else 0.0
    if not sub_lps:
        tail_lp = mean_lp
    elif len(sub_lps) <= window:
        tail_lp = sum(sub_lps) / len(sub_lps)
    else:
        win_sum = sum(sub_lps[:window])
        min_sum = win_sum
        for i in range(window, len(sub_lps)):
            win_sum += sub_lps[i] - sub_lps[i - window]
            if win_sum < min_sum:
                min_sum = win_sum
        tail_lp = min_sum / window

    low_spans = 0
    cur_run = 0
    for lp in sub_lps:
        if lp < DEEPCONF_LOW_TOK_LP:
            cur_run += 1
        else:
            if cur_run >= DEEPCONF_LOW_SPAN_MIN_LEN:
                low_spans += 1
            cur_run = 0
    if cur_run >= DEEPCONF_LOW_SPAN_MIN_LEN:
        low_spans += 1

    tool_lps: List[float] = []
    for tc in tool_logprobs_entries or []:
        if not isinstance(tc, dict):
            continue
        for tok, lp in _extract_valid_lp(tc.get("content")):
            if not _TOOL_MARKUP_LP_RE.match(tok):
                tool_lps.append(lp)
    tool_min_lp: Optional[float] = min(tool_lps) if tool_lps else None

    if (mean_lp < DEEPCONF_ESCALATE_MEAN or tail_lp < DEEPCONF_ESCALATE_TAIL
            or low_spans >= DEEPCONF_ESCALATE_SPANS):
        action = "escalate"
    elif (tail_lp < DEEPCONF_REFLEXION_TAIL or low_spans >= DEEPCONF_REFLEXION_SPANS
          or (tool_min_lp is not None and tool_min_lp < DEEPCONF_REFLEXION_TOOL)):
        action = "reflexion"
    else:
        action = "accept"

    conf_score = math.exp(max(-10.0, 0.6 * tail_lp + 0.4 * mean_lp))
    sc_val = compute_self_certainty(logprobs_entries)
    return {
        "mean_lp": round(mean_lp, 4),
        "tail_lp": round(tail_lp, 4),
        "low_spans": low_spans,
        "tool_min_lp": round(tool_min_lp, 4) if tool_min_lp is not None else None,
        "conf_score": round(conf_score, 4),
        "self_certainty": round(sc_val, 4),
        "action": action,
        "n_tokens": len(all_toks),
        "n_substantive": len(sub_lps),
    }


def compute_self_certainty(entries: Optional[List[Dict[str, Any]]]) -> float:
    """Self-Certainty (KL from uniform over top-K logprobs, fallback to exp(lp)); higher = more confident."""
    if not entries:
        return 0.0
    scores: List[float] = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        alts = e.get("top_logprobs")
        if isinstance(alts, list) and len(alts) >= 2:
            lps = [float(a["logprob"]) for a in alts if isinstance(a, dict)
                   and isinstance(a.get("logprob"), (int, float)) and math.isfinite(a["logprob"]) and a["logprob"] <= 0.0]
            if len(lps) >= 2:
                k = len(lps)
                # KL(uniform_K || p_topK) = -(1/K) * sum(lp) - log(K)  (normalized >= 0; higher = sharper)
                kl = max(0.0, -(sum(lps) / k) - math.log(k))
                scores.append(min(kl, 10.0))
                continue
        lp = e.get("logprob")
        if isinstance(lp, (int, float)) and math.isfinite(lp) and lp <= 0.0:
            scores.append(math.exp(max(-10.0, float(lp))))
    return (sum(scores) / len(scores)) if scores else 0.0


HIGH_RISK_UQ_TOOLS = frozenset({"write_file", "edit_file", "run_shell", "tw_stock", "web_fetch"})
_UQ_PATH_ONLY_TOOLS = frozenset({"write_file", "edit_file"})
_UQ_PATH_KEYS = frozenset({"path", "file_path", "filePath"})
TOOL_UQ_LP_THRESHOLD = -1.85
TOOL_UQ_MARGIN_THRESHOLD = 0.40
MAX_ACTIVE_TOOL_IMAGES = 2


def _json_top_key_at(text: str) -> Tuple[Optional[str], bool]:
    """Return (current_top_level_key, in_value) after scanning JSON prefix `text`."""
    depth = 0
    in_str = False
    esc = False
    str_buf: List[str] = []
    last_str: Optional[str] = None
    cur_key: Optional[str] = None
    in_val = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                if depth == 1 and not in_val:
                    last_str = "".join(str_buf)
            elif depth == 1 and not in_val:
                str_buf.append(ch)
        else:
            if ch == '"':
                in_str = True
                str_buf = []
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
                if depth == 0:
                    cur_key, in_val = None, False
            elif depth == 1:
                if ch == ":" and last_str is not None:
                    cur_key, in_val = last_str, True
                elif ch == ",":
                    cur_key, in_val, last_str = None, False, None
    return cur_key, in_val


def _tool_dedupe_key(cwd: str, name: str, args: Dict[str, Any]) -> str:
    """Build per-turn dedupe key; include file mtime/size for read_file so modified files can be re-read."""
    base = name + json.dumps(args, ensure_ascii=False, sort_keys=True)
    if name == "read_file":
        raw_p = str(args.get("path") or args.get("file_path") or args.get("filePath") or "").strip()
        if raw_p:
            try:
                st = resolve_path(cwd, raw_p).stat()
                return f"{base}|m={st.st_mtime_ns}|s={st.st_size}"
            except OSError:
                pass
    return base


def prune_old_tool_images(history: List[Dict[str, Any]], keep: int = MAX_ACTIVE_TOOL_IMAGES) -> int:
    """Keep only the newest `keep` tool-injected media parts in `history`; replace older ones with text stubs
    so iterative visual workflows (e.g., 3D renders, screenshots) do not bloat RAM/KV."""
    media_slots: List[Tuple[int, int]] = []
    for mi, m in enumerate(history):
        if not isinstance(m, dict) or not m.get("_tool_media"):
            continue
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for pi, part in enumerate(c):
            if isinstance(part, dict) and part.get("type") in MEDIA_PART_TYPES:
                media_slots.append((mi, pi))
    drop_count = max(0, len(media_slots) - max(0, keep))
    if drop_count == 0:
        return 0
    for mi, pi in media_slots[:drop_count]:
        part = history[mi]["content"][pi]
        is_vid = part.get("type") in ("video_url", "input_video", "video")
        history[mi]["content"][pi] = {
            "type": "text",
            "text": "[較早的工具影片已省略以節省記憶體]" if is_vid else "[較早的工具圖片已省略以節省記憶體]",
        }
    return drop_count


def inspect_tool_call_uq(calls: List[Dict[str, Any]], lp_tools_list: Optional[List[Dict[str, Any]]]
                         ) -> Optional[Tuple[str, str, float, str]]:
    """Function-Calling Uncertainty Quantification gate (arXiv:2604.22985 / SAGE-Agent).
    Checks semantic argument tokens of high-risk tools for severe low confidence + tight top-1/top-2 margin.
    For write_file/edit_file, only inspects path arguments (never free-form code bodies like content/new_string).
    Returns (tool_name, offending_token, logprob, tool_call_id) on hit, else None.
    """
    if not calls or not lp_tools_list:
        return None
    by_idx = {int(t.get("index", i)): t.get("content") or [] for i, t in enumerate(lp_tools_list) if isinstance(t, dict)}
    for idx, tc in enumerate(calls):
        tname = str(tc.get("name") or "")
        if tname not in HIGH_RISK_UQ_TOOLS:
            continue
        entries = by_idx.get(idx) or []
        if not entries:
            continue
        path_only = tname in _UQ_PATH_ONLY_TOOLS
        prefix = ""
        for pos, e in enumerate(entries):
            if not isinstance(e, dict):
                continue
            tok = str(e.get("token") or "")
            cur_key, in_val = _json_top_key_at(prefix)
            prefix += tok
            if not in_val or _TOOL_MARKUP_LP_RE.match(tok) or not _SUBSTANTIVE_LP_RE.search(tok):
                continue
            if path_only and cur_key not in _UQ_PATH_KEYS:
                continue
            # Skip JSON key tokens immediately followed by ':'
            nxt = str(entries[pos + 1].get("token") or "") if pos + 1 < len(entries) and isinstance(entries[pos + 1], dict) else ""
            if nxt.lstrip().startswith('":') or nxt.lstrip().startswith(":"):
                continue
            lp = e.get("logprob")
            if not isinstance(lp, (int, float)) or not math.isfinite(lp) or lp >= TOOL_UQ_LP_THRESHOLD:
                continue
            alts = e.get("top_logprobs")
            margin_ok = True
            if isinstance(alts, list) and len(alts) >= 2:
                alt_lps = sorted(
                    [float(a["logprob"]) for a in alts if isinstance(a, dict)
                     and isinstance(a.get("logprob"), (int, float)) and math.isfinite(a["logprob"])],
                    reverse=True,
                )
                if len(alt_lps) >= 2 and (alt_lps[0] - alt_lps[1]) >= TOOL_UQ_MARGIN_THRESHOLD:
                    margin_ok = False
            if margin_ok:
                return tname, tok.strip()[:40], float(lp), str(tc.get("id") or "")
    return None


class OnlineReasoningMonitor:
    """Streaming DeepConf-online (arXiv:2508.15260) + EAT (arXiv:2509.26522) convergence detector.
    Inspects Basalt's native `logprobs.reasoning_content` in 128-token windows after `min_tokens`.
    """

    def __init__(self, *, window: int = 128, min_tokens: int = 1600):
        self.window = max(32, window)
        self.min_tokens = max(256, min_tokens)
        self.total_tokens = 0
        self._buf_lps: List[float] = []
        self._buf_ent: List[float] = []
        self._buf_toks: List[str] = []
        self._low_ent_streak = 0
        self._collapse_streak = 0
        self.triggered: Optional[str] = None
        self.all_lps_sum = 0.0

    @staticmethod
    def _token_entropy(e: Dict[str, Any]) -> Optional[float]:
        alts = e.get("top_logprobs")
        if not isinstance(alts, list) or len(alts) < 2:
            return None
        ps = [math.exp(max(-20.0, float(a["logprob"]))) for a in alts
              if isinstance(a, dict) and isinstance(a.get("logprob"), (int, float)) and math.isfinite(a["logprob"])]
        z = sum(ps)
        if z <= 1e-12:
            return None
        ent = 0.0
        for p in ps:
            q = p / z
            if q > 1e-12:
                ent -= q * math.log(q)
        return ent

    def feed(self, entries: List[Dict[str, Any]]) -> Optional[str]:
        if self.triggered is not None or not entries:
            return None
        for e in entries:
            if not isinstance(e, dict):
                continue
            lp = e.get("logprob")
            if not isinstance(lp, (int, float)) or not math.isfinite(lp) or lp > 0.0:
                continue
            self.total_tokens += 1
            self.all_lps_sum += float(lp)
            self._buf_lps.append(float(lp))
            self._buf_toks.append(str(e.get("token") or "").strip().lower())
            ent = self._token_entropy(e)
            if ent is not None:
                self._buf_ent.append(ent)
            if len(self._buf_lps) >= self.window:
                mean_lp = sum(self._buf_lps) / len(self._buf_lps)
                mean_ent = (sum(self._buf_ent) / len(self._buf_ent)) if self._buf_ent else 1.0
                uniq_ratio = len(set(t for t in self._buf_toks if t)) / max(1, len(self._buf_toks))
                self._buf_lps.clear()
                self._buf_ent.clear()
                self._buf_toks.clear()
                if self.total_tokens >= self.min_tokens:
                    if mean_ent < 0.10 and uniq_ratio < 0.42:
                        self._low_ent_streak += 1
                    else:
                        self._low_ent_streak = 0
                    if mean_lp < -1.35:
                        self._collapse_streak += 1
                    else:
                        self._collapse_streak = 0
                    if self._low_ent_streak >= 4:
                        self.triggered = "eat_converged"
                        return self.triggered
                    if self._collapse_streak >= 3:
                        self.triggered = "deepconf_collapse"
                        return self.triggered
        return None

    def mean_lp(self) -> Optional[float]:
        return round(self.all_lps_sum / self.total_tokens, 4) if self.total_tokens > 0 else None


def _default_playbook_db_path() -> Path:
    override = _env("STRATA_PLAYBOOK_DB")
    if override:
        return Path(override)
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".local" / "share"))
    return base / "strata-acp" / "playbook.db"


_PB_KW_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{2,4}")


class TacticalPlaybook:
    """KV-safe ACE + ReasoningBank tactical memory (pure stdlib sqlite3 + FTS5).
    NEVER modifies SYSTEM_PROMPT_CORE; retrieved bullets attach strictly to a new turn's _context_header.
    """

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or _default_playbook_db_path()
        self._lock = threading.Lock()
        self._ready = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        if not self._ready:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS bullets ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "scope TEXT NOT NULL, kind TEXT NOT NULL, title TEXT NOT NULL, rule TEXT NOT NULL, "
                "helpful INTEGER NOT NULL DEFAULT 1, harmful INTEGER NOT NULL DEFAULT 0, "
                "updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS bullets_fts USING fts5("
                "title, rule, scope, content='bullets', content_rowid='id')"
            )
            conn.execute(
                "CREATE TRIGGER IF NOT EXISTS bullets_ai AFTER INSERT ON bullets BEGIN "
                "INSERT INTO bullets_fts(rowid, title, rule, scope) VALUES (new.id, new.title, new.rule, new.scope); END;"
            )
            conn.execute(
                "CREATE TRIGGER IF NOT EXISTS bullets_ad AFTER DELETE ON bullets BEGIN "
                "INSERT INTO bullets_fts(bullets_fts, rowid, title, rule, scope) VALUES ('delete', old.id, old.title, old.rule, old.scope); END;"
            )
            conn.execute(
                "CREATE TRIGGER IF NOT EXISTS bullets_au AFTER UPDATE ON bullets BEGIN "
                "INSERT INTO bullets_fts(bullets_fts, rowid, title, rule, scope) VALUES ('delete', old.id, old.title, old.rule, old.scope); "
                "INSERT INTO bullets_fts(rowid, title, rule, scope) VALUES (new.id, new.title, new.rule, new.scope); END;"
            )
            conn.commit()
            self._ready = True
        return conn

    @staticmethod
    def _fts_query(text: str) -> str:
        toks = []
        seen = set()
        for m in _PB_KW_RE.finditer(text or ""):
            w = m.group(0).strip().lower()
            if w and w not in seen and len(w) <= 32:
                seen.add(w)
                toks.append('"' + w.replace('"', "") + '"')
            if len(toks) >= 12:
                break
        return " OR ".join(toks)

    def retrieve(self, query: str, scope: str, *, limit: int = 3, max_chars: int = 320) -> List[Dict[str, Any]]:
        if _env("STRATA_PLAYBOOK", "1") == "0":
            return []
        fts_q = self._fts_query(query)
        if not fts_q:
            return []
        try:
            with self._lock:
                conn = self._connect()
                try:
                    rows = conn.execute(
                        "SELECT b.id, b.scope, b.kind, b.title, b.rule, b.helpful, b.harmful "
                        "FROM bullets b JOIN bullets_fts f ON b.id = f.rowid "
                        "WHERE bullets_fts MATCH ? AND (b.scope = ? OR b.scope = 'global') AND b.helpful > b.harmful "
                        "ORDER BY (CASE WHEN b.scope = ? THEN 3 ELSE 0 END) + b.helpful - 2*b.harmful DESC, b.id DESC "
                        "LIMIT ?",
                        (fts_q, scope, scope, limit * 2),
                    ).fetchall()
                finally:
                    conn.close()
        except Exception as exc:  # noqa: BLE001
            log_err(f"playbook retrieve: {exc}")
            return []
        out: List[Dict[str, Any]] = []
        used = 0
        for r in rows:
            line_len = len(r["title"]) + len(r["rule"]) + 6
            if out and used + line_len > max_chars:
                break
            out.append(dict(r))
            used += line_len
            if len(out) >= limit:
                break
        return out

    def apply_ops(self, ops: List[Dict[str, Any]], default_scope: str) -> int:
        if not ops:
            return 0
        now = datetime.datetime.now().isoformat(timespec="seconds")
        applied = 0
        try:
            with self._lock:
                conn = self._connect()
                try:
                    for op in ops[:6]:
                        if not isinstance(op, dict):
                            continue
                        act = str(op.get("op") or "").upper()
                        scope = str(op.get("scope") or default_scope or "global").strip()[:64] or "global"
                        if act == "ADD":
                            title = str(op.get("title") or "").strip()[:80]
                            rule = str(op.get("rule") or "").strip()[:220]
                            kind = str(op.get("kind") or "tip").strip()[:24]
                            if not title or not rule:
                                continue
                            dup = conn.execute(
                                "SELECT id FROM bullets WHERE scope=? AND lower(title)=lower(?)", (scope, title)
                            ).fetchone()
                            if dup:
                                conn.execute(
                                    "UPDATE bullets SET helpful=helpful+1, rule=?, updated_at=? WHERE id=?",
                                    (rule, now, dup["id"]),
                                )
                            else:
                                conn.execute(
                                    "INSERT INTO bullets(scope, kind, title, rule, helpful, harmful, updated_at) "
                                    "VALUES (?, ?, ?, ?, 1, 0, ?)",
                                    (scope, kind, title, rule, now),
                                )
                            applied += 1
                        elif act in ("INC_HELPFUL", "INC_HARMFUL", "DEPRECATE") and op.get("id") is not None:
                            bid = int(op["id"])
                            if act == "INC_HELPFUL":
                                conn.execute("UPDATE bullets SET helpful=helpful+1, updated_at=? WHERE id=?", (now, bid))
                            elif act == "INC_HARMFUL":
                                conn.execute("UPDATE bullets SET harmful=harmful+1, updated_at=? WHERE id=?", (now, bid))
                            else:
                                conn.execute("DELETE FROM bullets WHERE id=?", (bid,))
                            applied += 1
                    conn.commit()
                finally:
                    conn.close()
        except Exception as exc:  # noqa: BLE001
            log_err(f"playbook apply_ops: {exc}")
        return applied


_PLAYBOOK = TacticalPlaybook()


def superhigh_pairwise_prompt(cand_a: Dict[str, Any], cand_b: Dict[str, Any],
                              matrix_txt: Optional[str] = None) -> str:
    """Compact V1-Infer 2-way pairwise comparison prompt (avoids 4-in-1 28K lost-in-the-middle)."""
    def fmt(lbl: str, c: Dict[str, Any]) -> str:
        dc = c.get("deepconf") or {}
        tag = f" | sc={dc.get('self_certainty')}, tail_lp={dc.get('tail_lp')}" if dc else ""
        return f"=== 選項 {lbl}（原候選 {c.get('id')} / {c.get('lens')}{tag}）===\n{_clip_cand_text(str(c.get('content') or ''), 4500)}"
    m_sec = f"\n\n=== 沙盒測試矩陣 ===\n{matrix_txt}\n" if matrix_txt else ""
    return (
        "（系統 Super High V1-Infer 兩兩淘汰賽）請嚴格比較下方兩個獨立作答，選出較正確、完整、無邏輯與邊界漏洞的一方：\n\n"
        f"{fmt('A', cand_a)}\n\n{fmt('B', cand_b)}{m_sec}\n\n"
        "優先順序：1) 沙盒實測通過數與分歧輸入正確性；2) 函式簽名／公式／單位／邊界無誤；3) 推理嚴密完整。"
        "請輸出 JSON {\"winner\": \"A\" 或 \"B\", \"reason\": \"簡短一句關鍵勝負理由\"}。"
    )


LOOP_WINDOW = 3200       # chars of recent thinking examined
LOOP_MIN_SENT = 22       # shorter sentences repeat legitimately (table rows, "return False", list headers)
LOOP_REPEATS = 4         # the same sentence this many times in the window ...
LOOP_MASS = 180          # ... and the repeats together cover at least this many chars = looping

_FENCE_BLOCK_RE = re.compile(r"```[\s\S]*?(?:```|$)")
_EXEMPT_LINE_RE = re.compile(
    r"^\s*(\||[-*+]\s|#|>|def |class |return |if |elif |else:|for |while |try:|except |assert |import |from )"
)
_MATH_LINE_RE = re.compile(r"(\\frac|\\sum|\\int|\\sqrt|\\cdot|=>|->|\$\$.*?\$\$|(?<!=)=(?!=))")
_SHINGLE_TOK_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")
_WRAPUP_MARKERS = ("I have thought about this long enough", "Considering the limited time by the user")


def _strip_exempt_regions(w: str) -> str:
    """Remove fenced code, Markdown tables, and equation derivation lines before loop analysis."""
    w = _FENCE_BLOCK_RE.sub("\n", w)
    kept: List[str] = []
    for line in w.splitlines():
        s = line.strip()
        if not s or _EXEMPT_LINE_RE.match(s):
            continue
        if _MATH_LINE_RE.search(s):
            non_ws = re.sub(r"\s+", "", s)
            sym_dig = sum(1 for ch in non_ws if ch.isdigit() or ch in "=+-*/^()[]{}<>.,_%\\")
            if len(non_ws) > 0 and (sym_dig / len(non_ws)) >= 0.30:
                continue
        kept.append(s)
    return "\n".join(kept)


def _shingles(segment: str, k: int = 3) -> Set[str]:
    toks = _SHINGLE_TOK_RE.findall(segment.lower())
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def thinking_loops(text: str) -> bool:
    """Detect verbatim, paraphrased, and A-B-A-B oscillating reasoning loops in the last 3200 chars."""
    w_raw = text[-LOOP_WINDOW:]
    if len(w_raw) < 600:
        return False
    w = _strip_exempt_regions(w_raw)
    if len(w) < 400:
        return False

    counts: Dict[str, int] = {}
    segments: List[str] = []
    for sent in re.split(r"[。！？!?\n]|\.\s+|;\s+", w):
        sent = sent.strip()
        if len(sent) < LOOP_MIN_SENT or not re.search(r"[A-Za-z\u4e00-\u9fff]{6}", sent):
            continue
        segments.append(sent)
        counts[sent] = counts.get(sent, 0) + 1
        if counts[sent] >= LOOP_REPEATS and counts[sent] * len(sent) >= LOOP_MASS:
            return True

    probe = w[-80:].strip()
    if len(probe) >= 40 and w.count(probe) >= LOOP_REPEATS:
        return True

    if len(segments) < 6:
        return False
    recent = segments[-16:]
    shingle_sets = [_shingles(s, k=3) for s in recent]
    osc_hits = 0
    near_dup_segs = 0
    for i in range(2, len(shingle_sets)):
        si = shingle_sets[i]
        if len(si) < 4:
            continue
        if any(_jaccard(si, shingle_sets[i - lag]) >= 0.45 for lag in (2, 3, 4) if i - lag >= 0):
            osc_hits += 1
        if any(_jaccard(si, shingle_sets[j]) >= 0.50 for j in range(max(0, i - 10), i)):
            near_dup_segs += 1
    if osc_hits >= 3 or near_dup_segs >= 4:
        return True

    total_sh = sum(len(s) for s in shingle_sets)
    if total_sh >= 120:
        uniq_sh = len(set().union(*shingle_sets))
        if (1.0 - (uniq_sh / total_sh)) >= 0.58 and near_dup_segs >= 2:
            return True
    return False


def _sanitize_reasoning_for_history(reasoning: str, loop_cut: bool) -> str:
    """Preserve KV prefix byte-faithfully on normal turns; compact degenerate reasoning ONLY when
    KV reuse is already broken (loop_cut or Basalt budget wrap-up)."""
    if not reasoning:
        return ""
    budget_wrapped = any(m in reasoning for m in _WRAPUP_MARKERS)
    if not loop_cut and not budget_wrapped:
        return reasoning
    cleaned = reasoning
    for m in _WRAPUP_MARKERS:
        idx = cleaned.find(m)
        if idx != -1:
            cleaned = cleaned[:idx]
    kept_segs: List[str] = []
    seen_shingles: List[Set[str]] = []
    used_chars = 0
    for seg in re.split(r"(?<=[。！？!?\n])", cleaned):
        s = seg.strip()
        if not s:
            continue
        sh = _shingles(s, k=3)
        if len(sh) >= 4 and any(_jaccard(sh, prev) >= 0.50 for prev in seen_shingles[-12:]):
            break
        if used_chars + len(s) > 1200:
            break
        kept_segs.append(s)
        if len(sh) >= 4:
            seen_shingles.append(sh)
        used_chars += len(s)
    if not kept_segs:
        return ""
    return "\n".join(kept_segs) + "\n[思考因重複或達上限已截斷精簡]"


def _answer_now(session: StrataSession, request_id: str) -> None:
    root = re.sub(r"/v1/?$", "", session.base_url)
    try:
        req = urllib.request.Request(f"{root}/v1/answer_now", data=json.dumps({"request_id": request_id}).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {session.api_key}", "Content-Type": "application/json"},
                                     method="POST")
        with NO_PROXY_OPENER.open(req, timeout=10) as resp:
            resp.read()
    except Exception as exc:  # 409 = already answering; nothing else to do
        log_err(f"answer_now: {exc}")


def stream_strata_round(session: StrataSession, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                        transport: JsonRpcTransport, *, max_tokens: Optional[int] = None,
                        budget: Optional[int] = None, emit: bool = True, emit_text: Optional[bool] = None,
                        force_tool: bool = False, tool_choice: Optional[str] = None,
                        sampling_override: Optional[Dict[str, Any]] = None,
                        response_format: Optional[Dict[str, Any]] = None,
                        session_id: Optional[str] = None, regime: Optional[str] = None) -> Dict[str, Any]:
    eff_budget, eff_max = EFFORT_PROFILE[session.effort]
    text_emit = emit if emit_text is None else emit_text
    eff_regime = regime or _classify_task_regime(session.last_user_text)
    payload: Dict[str, Any] = {
        "model": session.model,
        "messages": [_strip_internal(m) for m in messages],
        "reasoning_effort": ENGINE_EFFORT.get(session.effort, session.effort),
        "tools": tools,
        "max_tokens": max(4096, min(max_tokens or eff_max, CTX - session.estimate_prompt(messages) - 1024)),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if session.has_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 8
    if response_format:
        payload["response_format"] = response_format
    if tool_choice and tools:
        payload["tool_choice"] = tool_choice
    elif force_tool and tools:
        payload["tool_choice"] = "required"  # the model must look something up before it may answer
    if session.effort != "off":
        payload["reasoning_budget_tokens"] = budget if budget is not None else eff_budget
    payload.update(_sampling_for(session.mode, session.effort, regime=eff_regime,
                                 more_samplers=session.more_samplers, is_basalt=session.is_basalt))
    if sampling_override:
        if "dynatemp_min" not in sampling_override:
            for k in ("dynatemp_min", "dynatemp_max", "dynatemp_exponent"):
                payload.pop(k, None)
        if "thinking_temperature" not in sampling_override and "temperature" in sampling_override:
            payload.pop("thinking_temperature", None)
        payload.update(sampling_override)
    client_rid = f"strata-{uuid.uuid4().hex[:16]}"
    hdrs = {"Authorization": f"Bearer {session.api_key}", "Content-Type": "application/json",
            "Accept": "text/event-stream", "x-client-request-id": client_rid}
    sid_hdr = (session_id if session_id is not None else session.sid).strip()
    if sid_hdr:
        hdrs["x-session-id"] = sid_hdr
    req = urllib.request.Request(
        f"{session.base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    lp_content_acc: List[Dict[str, Any]] = []
    lp_tool_acc: Dict[int, List[Dict[str, Any]]] = {}
    reason_mon = OnlineReasoningMonitor() if (session.has_logprobs and session.effort in ("high", "xhigh", "superhigh")) else None
    s2t_on = s2t_wanted(session)
    shown_s2t, thought_s2t = S2TStream(s2t_on), S2TStream(s2t_on)
    reasoning_len, next_loop_check = 0, 600
    loop_cut = False
    early_stop_reason: Optional[str] = None
    tool_acc: Dict[int, Dict[str, str]] = {}
    result: Dict[str, Any] = {"finish": "stop", "usage": None}
    t0 = time.monotonic()
    first_token_at: Optional[float] = None
    with NO_PROXY_OPENER.open(req, timeout=600) as resp:
        for raw_line in resp:
            if session.cancel_event.is_set():
                result["finish"] = "cancelled"
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk.get("error"), dict):
                raise StrataHTTPError(str(chunk["error"].get("message") or chunk["error"]))
            if isinstance(chunk.get("usage"), dict):
                result["usage"] = chunk["usage"]
            for c0 in chunk.get("choices") or []:
                if c0.get("finish_reason"):
                    result["finish"] = str(c0["finish_reason"])
                lp_obj = c0.get("logprobs")
                if isinstance(lp_obj, dict):
                    c_lp = lp_obj.get("content")
                    if isinstance(c_lp, list):
                        lp_content_acc.extend(c_lp)
                    r_lp = lp_obj.get("reasoning_content")
                    if isinstance(r_lp, list) and reason_mon is not None and not loop_cut:
                        trig = reason_mon.feed(r_lp)
                        if trig:
                            loop_cut = True
                            early_stop_reason = trig
                            log_err(f"online reasoning early-stop ({trig}): answer_now")
                            threading.Thread(target=_answer_now, args=(session, client_rid), daemon=True).start()
                            if emit:
                                note = ("（偵測到思考已低熵收斂，提前收尾直接作答）" if trig == "eat_converged"
                                        else "（偵測到思考信心持續偏低，停止空轉直接收斂作答）")
                                transport.notify("session/update", {"sessionId": session.sid, "update": {
                                    "sessionUpdate": "agent_thought_chunk",
                                    "content": {"type": "text", "text": f"\n{note}\n"}}})
                    t_lp = lp_obj.get("tool_calls")
                    if isinstance(t_lp, list):
                        for tc_lp in t_lp:
                            if isinstance(tc_lp, dict):
                                tidx = int(tc_lp.get("index", 0))
                                lp_tool_acc.setdefault(tidx, []).extend(tc_lp.get("content") or [])
                delta = c0.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if rc:
                    reasoning_parts.append(rc)
                    reasoning_len += len(rc)
                    first_token_at = first_token_at or time.monotonic()
                    if not loop_cut and reasoning_len >= next_loop_check:
                        next_loop_check = reasoning_len + 300
                        if thinking_loops("".join(reasoning_parts)[-LOOP_WINDOW:]):
                            loop_cut = True  # end the thinking; the reply goes on to its answer in this same stream
                            early_stop_reason = "thinking_loop"
                            log_err("thinking loop detected: answer_now")
                            threading.Thread(target=_answer_now, args=(session, client_rid), daemon=True).start()
                            if emit:
                                transport.notify("session/update", {"sessionId": session.sid, "update": {
                                    "sessionUpdate": "agent_thought_chunk",
                                    "content": {"type": "text", "text": "\n（偵測到思考在繞圈，已請引擎收尾直接作答）\n"}}})
                    shown_rc = thought_s2t.feed(rc)
                    if emit and shown_rc:
                        transport.notify("session/update", {"sessionId": session.sid, "update": {
                            "sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": shown_rc}}})
                ct = delta.get("content") or ""
                if ct:
                    first_token_at = first_token_at or time.monotonic()
                    content_parts.append(ct)
                    shown = shown_s2t.feed(ct)
                    if text_emit and shown:
                        transport.notify("session/update", {"sessionId": session.sid, "update": {
                            "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": shown}}})
                for tc in delta.get("tool_calls") or []:
                    first_token_at = first_token_at or time.monotonic()
                    idx = int(tc.get("index", len(tool_acc)))
                    entry = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        entry["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += str(fn["name"])
                    if fn.get("arguments") is not None:
                        a = fn["arguments"]
                        entry["arguments"] += a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)
    calls: List[Dict[str, Any]] = []
    for k in sorted(tool_acc):
        e = tool_acc[k]
        if e["name"]:
            calls.append({"id": e["id"] or f"call_{uuid.uuid4().hex[:10]}", "name": e["name"].strip(), "arguments": e["arguments"]})
    tail_th = thought_s2t.flush()
    if emit and tail_th:
        transport.notify("session/update", {"sessionId": session.sid, "update": {
            "sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": tail_th}}})
    tail_msg = shown_s2t.flush()
    if text_emit and tail_msg:
        transport.notify("session/update", {"sessionId": session.sid, "update": {
            "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": tail_msg}}})
    content = "".join(content_parts)
    if tools and not calls and "<function=" in content:
        content, calls = parse_xml_tool_calls(content)
    if s2t_on:
        content = to_traditional(content)  # the history gets what was shown (tool-call arguments stay as written)
    lp_tools_list = [{"index": k, "content": v} for k, v in sorted(lp_tool_acc.items())]
    dc_out = compute_deepconf(lp_content_acc, lp_tools_list) if session.has_logprobs else None
    if dc_out is not None and reason_mon is not None:
        dc_out["reason_mean_lp"] = reason_mon.mean_lp()
        dc_out["reason_lp_tokens"] = reason_mon.total_tokens
        dc_out["early_stop"] = early_stop_reason
    result["deepconf"] = dc_out
    result["lp_tools"] = lp_tools_list
    result["loop_cut"] = loop_cut
    result.update(content=content, calls=calls, reasoning="".join(reasoning_parts),
                  ttft=(first_token_at - t0) if first_token_at else None, seconds=time.monotonic() - t0)
    return result


ENGINE_RECOVERY_WAIT_S = _env_int("STRATA_ENGINE_RECOVERY_WAIT", 120)


def wait_engine_ready(session: StrataSession, timeout_s: float) -> bool:
    """Wait until the server is ready for the retry request.  After a verify timeout, Basalt exits the engine and
    reports loaded=false, loading=false until the NEXT request arrives ('the next request restarts it'), so we must
    return immediately once loading=false instead of polling for loaded=true until timeout."""
    root = re.sub(r"/v1/?$", "", session.base_url)
    deadline = time.monotonic() + timeout_s
    time.sleep(1.0)
    while time.monotonic() < deadline and not session.cancel_event.is_set():
        try:
            with NO_PROXY_OPENER.open(urllib.request.Request(f"{root}/health", headers={"Accept": "application/json"}),
                                      timeout=3) as resp:
                h = json.loads(resp.read().decode("utf-8")) or {}
            if h.get("loaded") is True:
                return True
            if h.get("status") == "ok" and h.get("loading") is False:
                return True
            if h.get("status") == "ok" and "loaded" not in h:
                return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def _is_kv_pool_full(exc: Optional[BaseException]) -> bool:
    if exc is None:
        return False
    msg = str(exc).lower()
    return any(k in msg for k in (
        "kv pool has no room",
        "no running slot to preempt",
        "exceeds context",
        "context length",
        "prompt is too long",
    ))


def _engine_failure(exc: Optional[BaseException], result: Optional[Dict[str, Any]]) -> Optional[str]:
    """Why a round died in the engine (worth one retry), or None.  Basalt ends a stream with finish_reason "error" or
    an {"error": ...} chunk when its engine fails (e.g. a verify window that times out) and restarts the engine."""
    if result is not None:
        return "finish_reason=error" if result.get("finish") == "error" else None
    if _is_kv_pool_full(exc):
        return None  # oversized prompt will fail identically until context is shrunk by the caller
    if isinstance(exc, StrataHTTPError):
        return str(exc)[:200]
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}" if exc.code in (500, 502, 503, 504) else None
    if isinstance(exc, (urllib.error.URLError, ConnectionError, TimeoutError, socket.timeout)):
        return f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}"
    return None


def http_body(he: urllib.error.HTTPError) -> str:
    """The error body, read once and kept on the exception (a second he.read() returns b'')."""
    body = getattr(he, "_strata_body", None)
    if body is None:
        try:
            body = he.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            body = ""
        setattr(he, "_strata_body", body)
    return body


# Basalt's `vision: dynamic` borrows expert-cache slots for the encoder.  On 2026-12-11 the engine got stuck answering
# every image with 400 "the image could not be read: the image needs N expert-cache slots and N-1 can be lent" (any image
# size, even idle) until the model was reloaded -- and the failing image stayed in the history, so every later turn of
# that chat failed the same way.  CPU vision costs ~50 s per page; a GPU vision sidecar cut the KV ceiling to 37K tokens.
IMAGE_FAIL_MARKERS = ("image could not be read", "expert-cache slots")
IMAGE_DROPPED_NOTE = ("[這張圖片本機引擎讀取失敗（看圖記憶體不足，重新載入後仍失敗），已從對話移除。"
                      "需要內容時：PDF 改用 read_file 讀文字層；或一次只讀一頁、不要把多頁拼成一張大圖再試一次；"
                      "仍不行就請使用者提供文字。]")


def _strip_images(*msg_lists: List[Dict[str, Any]]) -> int:
    """Replace every image/video part in these messages (in place) with IMAGE_DROPPED_NOTE; returns how many."""
    n = 0
    seen: Set[int] = set()
    for msgs in msg_lists:
        for m in msgs:
            if id(m) in seen or not isinstance(m, dict) or not isinstance(m.get("content"), list):
                continue
            seen.add(id(m))
            parts = []
            for part in m["content"]:
                if isinstance(part, dict) and part.get("type") in MEDIA_PART_TYPES:
                    n += 1
                    parts.append({"type": "text", "text": IMAGE_DROPPED_NOTE})
                else:
                    parts.append(part)
            m["content"] = parts
    return n


def reload_engine_for_images(session: StrataSession) -> bool:
    """Unload the model (the next request loads it again, which resets the expert cache the vision encoder borrows
    from).  Waits up to 90 s for other running requests first; they retry on their own after an engine restart."""
    root = re.sub(r"/v1/?$", "", session.base_url)
    hdr = {"Authorization": f"Bearer {session.api_key}", "Content-Type": "application/json"}
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline and not session.cancel_event.is_set():
        try:
            with NO_PROXY_OPENER.open(urllib.request.Request(f"{root}/v1/status", headers=hdr), timeout=5) as r:
                conc = (json.loads(r.read().decode("utf-8")) or {}).get("concurrency") or {}
            if not conc.get("running") and not conc.get("queued"):
                break
        except Exception:  # noqa: BLE001
            break
        time.sleep(3)
    try:
        with NO_PROXY_OPENER.open(urllib.request.Request(f"{root}/unload", data=b"{}", headers=hdr, method="POST"),
                                  timeout=60) as r:
            r.read()
    except Exception as exc:  # noqa: BLE001
        log_err(f"unload for image recovery failed: {exc}")
        return False
    return wait_engine_ready(session, ENGINE_RECOVERY_WAIT_S)


def stream_round_resilient(session: StrataSession, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                           transport: JsonRpcTransport, **kw: Any) -> Dict[str, Any]:
    """_stream_round_core plus image-failure recovery: reload the model and retry; if the engine still cannot read the
    images, drop them from this request and the session history (so later turns do not fail too) and go on in text."""
    for stage in range(3):
        try:
            return _stream_round_core(session, messages, tools, transport, **kw)
        except urllib.error.HTTPError as he:
            body = http_body(he)
            if he.code not in (400, 503) or not any(k in body for k in IMAGE_FAIL_MARKERS) or stage == 2:
                raise
            log_err(f"image read failed (HTTP {he.code}: {body[:160]}); recovery stage {stage + 1}")
            if stage == 0:
                transport.notify("session/update", {"sessionId": session.sid, "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "\n（本機引擎看圖失敗，重新載入模型後重試……）\n"}}})
                reload_engine_for_images(session)
            else:
                n = _strip_images(messages, session.history)
                transport.notify("session/update", {"sessionId": session.sid, "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": f"\n（重新載入後仍讀不了圖片，已移除 {n} 張圖片，改用文字繼續）\n"}}})
                if n == 0:
                    raise
    raise StrataHTTPError("unreachable")


def _stream_round_core(session: StrataSession, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                       transport: JsonRpcTransport, **kw: Any) -> Dict[str, Any]:
    """stream_strata_round with one automatic recovery: when the local engine fails mid-round (Basalt restarts it in
    a few seconds), wait until it is loaded again and run the same round once more.  Also falls back if --more-samplers
    is disabled on the running engine."""
    for attempt in (1, 2):
        try:
            r = stream_strata_round(session, messages, tools, transport, **kw)
            why = _engine_failure(None, r)
        except urllib.error.HTTPError as he:
            if he.code == 400 and attempt == 1:
                detail = http_body(he).lower()
                if session.more_samplers and ("more-samplers" in detail or "dynatemp" in detail or "smoothing" in detail):
                    log_err("engine rejected more_samplers flags (HTTP 400); disabling more_samplers and retrying")
                    session.more_samplers = False
                    if isinstance(kw.get("sampling_override"), dict):
                        kw["sampling_override"] = {k: v for k, v in kw["sampling_override"].items()
                                                   if not k.startswith(("dynatemp_", "smoothing_"))}
                    continue
                if "thinking_temperature" in detail:
                    log_err("engine rejected thinking_temperature (HTTP 400); retrying without it")
                    session.is_basalt = False
                    if isinstance(kw.get("sampling_override"), dict):
                        kw["sampling_override"] = {k: v for k, v in kw["sampling_override"].items()
                                                   if k != "thinking_temperature"}
                    continue
            why = _engine_failure(he, None)
            if why is None or attempt == 2:
                raise
            r = None
        except Exception as exc:  # noqa: BLE001
            why = _engine_failure(exc, None)
            if why is None or attempt == 2:
                raise
            r = None
        if why is None or attempt == 2 or session.cancel_event.is_set():
            if r is None:
                raise StrataHTTPError(why or "engine failure")
            if why is not None:
                raise StrataHTTPError(f"本機引擎連續兩次中斷（{why}）。{START_HINT}")
            return r
        log_err(f"engine failure, retrying once after it is back: {why}")
        if r is not None and (r.get("content") or "").strip() and kw.get("emit", True):
            transport.notify("session/update", {"sessionId": session.sid, "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "\n\n（本機引擎中斷，以下為自動重試後產生的完整回覆）\n\n"}}})
        if "ram low" in why.lower():
            dropped = prune_old_tool_images(session.history, keep=1)
            dropped += prune_old_tool_images(messages, keep=1)
            import gc as _gc
            _gc.collect()
            transport.notify("session/update", {"sessionId": session.sid, "update": {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": f"\n（本機記憶體偏低：{why[:80]}；已自動清理 {dropped} 張較早預覽圖並等待 3 秒後重試……）\n"}}})
            time.sleep(3.0)
        else:
            transport.notify("session/update", {"sessionId": session.sid, "update": {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": f"\n（本機引擎暫時中斷：{why[:80]}；等它自動重啟後重試本輪……）\n"}}})
            if not wait_engine_ready(session, ENGINE_RECOVERY_WAIT_S):
                raise StrataHTTPError(f"本機引擎中斷後 {ENGINE_RECOVERY_WAIT_S} 秒內未恢復（{why}）。{START_HINT}")
    raise StrataHTTPError("unreachable")


def map_stop_reason(finish_reason: str) -> str:
    return {"cancelled": "cancelled", "length": "max_tokens"}.get(finish_reason, "end_turn")


# ----------------------------------------------------------------------------------------------
# ACP server
# ----------------------------------------------------------------------------------------------

COMMANDS = [
    {"name": "compact", "description": "壓縮對話：把目前對話摘要成精簡筆記，釋放 context",
     "input": {"hint": "（可選）摘要重點"}},
    {"name": "context", "description": "顯示目前 context 用量與快取命中"},
    {"name": "clear", "description": "清空本對話的歷史（保留設定）"},
    {"name": "engine", "description": "本機模型開關：off 關閉並釋放顯示卡／on 開啟／status 狀態／idle 60 閒置自動關（關著時傳訊息會自動開）",
     "input": {"hint": "off | on | status | idle 60"}},
]


class AcpAgentServer:
    def __init__(self) -> None:
        self.transport = JsonRpcTransport()
        self.base_url = DEFAULT_BASE_URL
        self.sessions: Dict[str, StrataSession] = {}

    # ---- helpers ----------------------------------------------------------------------------
    def update(self, sid: str, upd: Dict[str, Any]) -> None:
        self.transport.notify("session/update", {"sessionId": sid, "update": upd})

    def say(self, sid: str, text: str) -> None:
        self.update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}})

    def _push_options(self, sess: "StrataSession") -> None:
        self.update(sess.sid, {"sessionUpdate": "config_option_update", "configOptions": sess.config_options()})

    def _engine_toggle(self, sess: "StrataSession", on: bool) -> None:
        """The menu switch: start/stop in the background, then refresh the switch in every open session."""
        sess.engine_starting = on
        engine_turn(on)

        def done() -> None:
            wait_engine(sess.base_url, on, ENGINE_START_WAIT_S if on else 90)
            sess.engine_starting = False
            for other in list(self.sessions.values()):
                self._push_options(other)

        threading.Thread(target=done, daemon=True).start()

    def _engine_command(self, sess: "StrataSession", arg: str) -> str:
        if arg in ("off", "關", "關閉", "stop"):
            if not engine_health(sess.base_url):
                return "本機模型已經是關閉的。"
            self.say(sess.sid, "關閉中……\n")
            engine_turn(False)
            if wait_engine(sess.base_url, False, 90):
                return "已關閉本機模型，顯示卡與記憶體已釋放。下次在這裡傳訊息會自動重新開啟。"
            return "關閉指令已送出，但 90 秒內還沒完全停止；可用 /engine status 確認。"
        if arg in ("on", "開", "開啟", "start"):
            if engine_health(sess.base_url):
                return "本機模型已經開著。"
            self.say(sess.sid, "啟動中，約 1 分鐘……\n")
            engine_turn(True)
            if wait_engine(sess.base_url, True, ENGINE_START_WAIT_S, sess.cancel_event):
                return "本機模型已開啟。"
            return f"{ENGINE_START_WAIT_S} 秒內沒有啟動完成。{START_HINT}"
        m = re.match(r"^(?:idle|閒置)\s*(\d+)", arg)
        if m:
            mins = int(m.group(1))
            try:
                req = urllib.request.Request(f"{SWITCH_URL}/idle", data=json.dumps({"minutes": mins}).encode(),
                                             headers={"Content-Type": "application/json"}, method="POST")
                with NO_PROXY_OPENER.open(req, timeout=10) as r:
                    r.read()
            except Exception:
                return "開關服務沒在執行，無法設定閒置自動關閉。"
            return f"閒置自動關閉：{f'{mins} 分鐘沒用就關' if mins else '已停用'}。"
        st = engine_switch("status")
        up = bool(engine_health(sess.base_url))
        lines = [f"**本機模型：{'🟢 開啟中' if up else '⚪ 已關閉（顯示卡已釋放）'}**", ""]
        if st:
            if st.get("vram_used_mib") is not None:
                lines.append(f"- 顯示記憶體 {st['vram_used_mib'] / 1024:.1f} / {st['vram_total_mib'] / 1024:.1f} GB")
                lines.append(f"- RAM {st.get('ram_used_gib')} / {st.get('ram_total_gib')} GB")
            idle = int(st.get("idle_off_minutes") or 0)
            lines.append(f"- 閒置自動關閉：{f'{idle} 分鐘' if idle else '不自動'}")
        lines += ["", "開關：模型選單裡的「本機模型開啟」，或 `/engine off`、`/engine on`、`/engine idle 60`（0＝不自動）。"
                      "關著時直接傳訊息也會自動開。"]
        return "\n".join(lines)

    def handle_initialize(self, req_id: Any) -> None:
        self.transport.respond(req_id, {
            "protocolVersion": 1,
            "agentInfo": {"name": AGENT_NAME, "title": "Qwen4-Max-Astra (Local)", "version": AGENT_VERSION},
            "agentCapabilities": {
                "loadSession": False,
                "promptCapabilities": {"image": True, "audio": False, "embeddedContext": True},
                "mcpCapabilities": {"http": True, "sse": False},
                "sessionCapabilities": {"close": {}, "resume": {}},
            },
            "authMethods": [],
        })

    def _sync_session_engine(self, sess: StrataSession) -> Dict[str, Any]:
        global CTX, SOFT_CTX
        eng = probe_strata_engine(sess.base_url, sess.api_key)
        if eng:
            sess.has_vision = bool(int(eng.get("images") or 0))
            sess.is_basalt = bool(int(eng.get("is_basalt") or 0))
            sess.has_logprobs = bool(int(eng.get("has_logprobs") or 0))
            sess.more_samplers = sess.is_basalt and (_env("STRATA_MORE_SAMPLERS", "1") != "0")
            mc = int(eng.get("max_context") or 0)
            if 8192 <= mc < CTX:  # the engine runs a smaller window than assumed: shrink the agent's limits with it
                CTX, SOFT_CTX = mc, min(SOFT_CTX, int(mc * 0.82))
        try:
            models = probe_strata_models(sess.base_url, sess.api_key)
        except Exception:
            models = []
        if models:
            sess.available_models = models
            if sess.model not in models:
                sess.model = models[0]
        return eng

    def _open_session(self, req_id: Any, params: Dict[str, Any], resume_sid: Optional[str]) -> None:
        try:
            api_key = load_api_key()
        except Exception as exc:
            self.transport.error(req_id, -32000, f"{exc}")
            return
        try:
            models = probe_strata_models(self.base_url, api_key)
        except Exception:
            models = []  # engine switched off: the session opens anyway and the first message starts it
        model = DEFAULT_MODEL if DEFAULT_MODEL in models else (models[0] if models else DEFAULT_MODEL)
        cwd = str(params.get("cwd") or os.getcwd())
        sid = resume_sid or f"strata-{uuid.uuid4().hex[:12]}"
        old = self.sessions.pop(sid, None)
        if old:
            for c in old.mcp_clients:
                c.close()
        sess = StrataSession(sid, cwd, self.base_url, api_key, model)
        self._sync_session_engine(sess)
        if resume_sid:
            sess.load()
            if sess.announced.get("cwd") and sess.announced.get("cwd") != cwd:
                sess.announced.pop("cwd", None)
        sess.mcp_clients = connect_mcp_servers(params.get("mcpServers"), cwd)
        self.sessions[sid] = sess
        result: Dict[str, Any] = {"configOptions": sess.config_options()}
        if not resume_sid:
            result["sessionId"] = sid
        self.transport.respond(req_id, result)
        self.update(sid, {"sessionUpdate": "available_commands_update", "availableCommands": COMMANDS})

    def handle_set_config_option(self, req_id: Any, params: Dict[str, Any]) -> None:
        sess = self.sessions.get(str(params.get("sessionId") or ""))
        if sess is None:
            self.transport.error(req_id, -32602, f"Unknown sessionId: {params.get('sessionId')}")
            return
        cid = str(params.get("configId") or "")
        val = params.get("value")
        val = "" if val is None else str(val)
        ok = True
        if cid == "model":
            ok = val == sess.model or val in ("qwen4-35b-a3b-compact", "qwen4-35b-a3b-compact-abliterated",
                                              "qwen4-35b-a3b-balanced", "qwen4-35b-a3b-balanced-abliterated")
            if ok:
                sess.model = val
        elif cid == "reasoning_effort":
            ok = val in EFFORT_PROFILE
            if ok:
                sess.effort = val
                if sess.mode == "fast" and val != "off":
                    sess.effort_before_fast = None
        elif cid in ("mode", "_t3/session-mode"):
            ok = sess.set_mode(val)
        elif cid == ENGINE_OPTION_ID:
            want = val.strip().lower() in ("true", "1", "on", "yes")
            ok = val.strip().lower() in ("true", "false", "1", "0", "on", "off", "yes", "no")
            if ok and time.monotonic() - sess.opened_at > ENGINE_OPTION_REPLAY_S \
                    and want != bool(engine_health(sess.base_url)):
                self._engine_toggle(sess, want)
        else:
            ok = False
        if not ok:
            self.transport.error(req_id, -32602, f"Invalid value {val!r} for config option {cid!r}")
            return
        self.transport.respond(req_id, {"configOptions": sess.config_options()})

    def handle_set_mode(self, req_id: Any, params: Dict[str, Any]) -> None:
        sess = self.sessions.get(str(params.get("sessionId") or ""))
        if sess is None or not sess.set_mode(str(params.get("modeId") or "")):
            self.transport.error(req_id, -32602, "Unknown session or mode")
            return
        self.update(sess.sid, {"sessionUpdate": "current_mode_update", "currentModeId": sess.mode})
        self.update(sess.sid, {"sessionUpdate": "config_option_update", "configOptions": sess.config_options()})
        self.transport.respond(req_id, {})

    def handle_cancel(self, params: Dict[str, Any]) -> None:
        sess = self.sessions.get(str(params.get("sessionId") or ""))
        if sess is not None:
            sess.cancel_event.set()

    def handle_close(self, req_id: Any, params: Dict[str, Any]) -> None:
        sess = self.sessions.pop(str(params.get("sessionId") or ""), None)
        if sess:
            sess.cancel_event.set()
            for c in sess.mcp_clients:
                c.close()
        if req_id is not None:
            self.transport.respond(req_id, {})

    # ---- slash commands ---------------------------------------------------------------------
    def _usage_line(self, sess: StrataSession) -> str:
        est = sess.estimate_prompt([{"role": "system", "content": sess.system_prompt()}, *sess.history])
        return (f"Context：上一輪 {sess.last_used:,} / {CTX:,} tokens；目前估計 {est:,}（{est * 100 // CTX}%）。"
                f"歷史 {len(sess.history)} 則訊息，思考 {sess.effort}，模式 {sess.mode}。")

    @staticmethod
    def _extract_compaction_anchors(history_slice: List[Dict[str, Any]], task_ledger: Dict[str, Any]) -> str:
        """Deterministically extract exact paths, URLs, structured IDs/codes, and task_ledger state before LLM compaction."""
        lines: List[str] = []
        if task_ledger:
            if task_ledger.get("goal"):
                lines.append(f"- 任務目標：{task_ledger['goal']}")
            if task_ledger.get("steps"):
                lines.append("- 步驟狀態：" + "；".join(str(x) for x in task_ledger["steps"][:12]))
            if task_ledger.get("facts"):
                lines.append("- 已登記事實：" + "；".join(str(x) for x in task_ledger["facts"][:20]))
            if task_ledger.get("avoid"):
                lines.append("- 避坑：" + "；".join(str(x) for x in task_ledger["avoid"][:8]))
        blob_parts: List[str] = []
        for m in history_slice:
            c = m.get("content")
            if isinstance(c, str):
                blob_parts.append(c)
            elif isinstance(c, list):
                blob_parts.extend(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
        blob = "\n".join(blob_parts)
        codes = list(dict.fromkeys(re.findall(r"\b[A-Z]{2,8}-\d{2,6}(?:-[A-Za-z0-9]{2,8})*\b", blob)))[:40]
        paths = list(dict.fromkeys(re.findall(r"[A-Za-z]:\\[^\s\n\"'`<>，。；）\]]+", blob)))[:25]
        urls = list(dict.fromkeys(re.findall(r"https?://[^\s\n\"'`<>，。；）\]]+", blob)))[:15]
        if codes:
            lines.append("- 鎖定代碼/識別碼：" + ", ".join(codes))
        if paths:
            lines.append("- 鎖定路徑：" + ", ".join(paths))
        if urls:
            lines.append("- 鎖定網址：" + ", ".join(urls))
        if not lines:
            return ""
        return "[已鎖定工作記憶與錨點]\n" + "\n".join(lines)[:1600] + "\n\n"

    def compact(self, sess: StrataSession, hint: str = "", emit: bool = False) -> Tuple[bool, str]:
        if len(sess.history) < 2:
            return False, "對話太短，不需要壓縮。"
        anchors = self._extract_compaction_anchors(sess.history, getattr(sess, "task_ledger", {}))
        instr = ("（系統指令，不要呼叫任何工具）把以上整段對話壓縮成給自己接手用的工作筆記，繁體中文、條列："
                 "1) 使用者的目標與偏好 2) 已確認的事實與數字（附來源網址/檔案路徑）3) 已完成的修改（檔案與重點）"
                 "4) 尚未完成的待辦與下一步。只寫有用資訊，800 字內。" + (f"特別保留：{hint}" if hint else ""))
        msgs = [{"role": "system", "content": sess.system_prompt()}, *sess.history, {"role": "user", "content": instr}]
        # The summary request extends the cached conversation (near-free prefill); only shrink first if it cannot fit.
        if sess.estimate_prompt(msgs) > CTX - 4500:
            sess.relieve_pressure(len(sess.history))
            msgs = [{"role": "system", "content": sess.system_prompt()}, *sess.history, {"role": "user", "content": instr}]
        if emit:
            self.say(sess.sid, "正在壓縮對話……\n\n")
        r = stream_round_resilient(sess, msgs, sess.tools(), self.transport, max_tokens=4096, budget=1536,
                                   emit=emit, tool_choice="none")
        summary = (r.get("content") or "").strip()
        if not summary or r.get("finish") == "cancelled":
            return False, "壓縮失敗或已取消，歷史保持不變。"
        before = len(sess.history)
        full_summary = f"{anchors}{summary}"
        sess.history = [{"role": "user", "content": f"[先前對話的壓縮摘要]\n{full_summary}\n\n（以上為摘要，請在此基礎上繼續。）"},
                        {"role": "assistant", "content": "好，已載入先前進度，請繼續。"}]
        sess.announced = {}  # the summary replaced the messages that told the model cwd/date/mode: say them again
        sess.save()
        note = f"已壓縮對話：{before} 則訊息 → 摘要（約 {est_tokens(full_summary)} tokens）。"
        return True, (f"\n\n（{note}）" if emit else f"{note}\n\n{full_summary}")

    def _compact_turn(self, sess: StrataSession, turn_start: int) -> bool:
        """Mid-turn compaction for long tasks: summarise the current turn's tool work into progress notes and replace
        the turn's messages after its user request with them. Earlier turns and the request itself stay verbatim."""
        anchors = self._extract_compaction_anchors(sess.history[turn_start:], getattr(sess, "task_ledger", {}))
        instr = ("（系統指令，不要呼叫任何工具）本輪任務仍在進行，但 context 快滿了。請把本輪從使用者需求之後到目前為止的工作，"
                 "整理成給自己接手用的進度筆記，繁體中文、條列："
                 "1) 任務目標與驗收條件 2) 已完成的步驟（含修改過的檔案路徑與重點）"
                 "3) 讀到的關鍵事實、數字、錯誤訊息（附檔案路徑／網址／行號，原文數字照抄）"
                 "4) 試過但失敗、不要再重試的作法 5) 接下來的具體步驟。只寫有用資訊，1200 字內。")
        msgs = [{"role": "system", "content": sess.system_prompt()}, *sess.history, {"role": "user", "content": instr}]
        try:
            r = stream_round_resilient(sess, msgs, sess.tools(), self.transport, max_tokens=4096, budget=1536,
                                       emit=False, tool_choice="none")
        except Exception as exc:
            log_err(f"mid-turn compaction failed: {exc}")
            return False
        notes = (r.get("content") or "").strip()
        if not notes or r.get("finish") == "cancelled" or r.get("calls"):
            return False
        before = len(sess.history) - turn_start - 1
        full_notes = f"{anchors}{notes}"
        sess.history[turn_start + 1:] = [
            {"role": "assistant", "content": f"[本輪進度筆記（已壓縮 {before} 則工具往返）]\n{full_notes}"},
            {"role": "user", "content": "（系統）較早的工具輸出已整理成上面的進度筆記。請依筆記的「接下來的具體步驟」繼續執行，"
                                        "需要原文時重新讀取檔案；不要重做已完成的步驟。"},
        ]
        log_err(f"mid-turn compaction: {before} messages -> notes ({est_tokens(full_notes)} tokens)")
        return True

    # ---- prompt turn ------------------------------------------------------------------------
    def _context_header(self, sess: StrataSession, user_text: str = "") -> str:
        bits: List[str] = []
        if sess.announced.get("cwd") != sess.cwd:
            bits.append(f"工作目錄：{sess.cwd}")
            sess.announced["cwd"] = sess.cwd
        day = today_str()
        if sess.announced.get("date") != day:
            bits.append(f"今天：{day}")
            sess.announced["date"] = day
        if not sess.announced.get("os"):
            bits.append("系統：" + ("Windows（run_shell=PowerShell）" if IS_WIN else "macOS/Unix（run_shell=/bin/sh）"))
            sess.announced["os"] = "1"
        if sess.announced.get("_last_mode") != sess.mode:
            bits.append(f"模式：{sess.mode} — {MODES[sess.mode][2]}")
            sess.announced["_last_mode"] = sess.mode
        if user_text:
            scope = Path(sess.cwd).name or "global"
            bullets = _PLAYBOOK.retrieve(user_text, scope, limit=3, max_chars=320)
            if bullets:
                tips = "；".join(f"{b['title']}：{b['rule']}" for b in bullets)
                bits.append(f"本機經驗備忘：{tips}")
        return ("[" + "｜".join(bits) + "]\n\n") if bits else ""

    def _reflect_to_playbook(self, sess: StrataSession, scope: str, user_text: str,
                             summary_note: str, final_answer: str) -> None:
        """Async post-turn ACE + ReasoningBank delta curator (runs off the user's critical path & KV session)."""
        if _env("STRATA_PLAYBOOK_REFLECT", "1") == "0" or not sess.is_basalt:
            return
        schema = {
            "type": "object",
            "properties": {
                "ops": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {"type": "string", "enum": ["ADD"]},
                            "scope": {"type": "string"},
                            "kind": {"type": "string", "enum": ["tip", "pitfall"]},
                            "title": {"type": "string"},
                            "rule": {"type": "string"},
                        },
                        "required": ["op", "scope", "kind", "title", "rule"],
                    },
                }
            },
            "required": ["ops"],
        }
        prompt = (
            "請從下方剛完成的本機任務軌跡中，萃取 0 至 2 條「可跨對話複用的具體戰術規則或避坑教訓」"
            "（例如本機專案測試指令、Windows PowerShell 編碼陷阱、工具參數習慣；不要寫空泛廢話，沒有值得記的就回空陣列）。\n"
            f"專案 scope：{scope}（若通用填 global）\n"
            f"使用者需求：{user_text[:400]}\n"
            f"任務過程摘要：{summary_note[:900]}\n"
            f"最終結論摘要：{final_answer[:500]}"
        )
        try:
            rr = stream_strata_round(
                sess,
                [{"role": "system", "content": "你是精簡的技術經驗蒸餾器，只輸出符合 JSON schema 的可複用規則。"},
                 {"role": "user", "content": prompt}],
                [], self.transport, max_tokens=512, budget=256, emit=False,
                sampling_override={"thinking_temperature": 0.4, "temperature": 0.1, "top_p": 0.9, "top_k": 20},
                response_format={"type": "json_schema", "json_schema": {"name": "playbook_delta", "strict": True, "schema": schema}},
                session_id=f"{sess.sid}#playbook",
            )
            raw = (rr.get("content") or "").strip()
            if raw:
                data = json.loads(raw)
                ops = data.get("ops") if isinstance(data, dict) else None
                if isinstance(ops, list) and ops:
                    n = _PLAYBOOK.apply_ops(ops, scope)
                    if n:
                        log_err(f"playbook curator applied {n} delta op(s) for scope={scope}")
        except Exception as exc:  # noqa: BLE001
            log_err(f"playbook reflect skipped: {exc}")

    def _exec_tool(self, sess: StrataSession, name: str, args: Dict[str, Any], char_budget: int
                   ) -> Tuple[bool, Any, Optional[str], List[Dict[str, Any]], Optional[int]]:
        # The model sometimes wraps a built-in in the T3 proxy (`tool_call {"name": "web_search", ...}`), which T3 answers
        # with a misleading "Tool not found". Unwrap it so the built-in (or the mode's explanation below) handles it.
        if name == "tool_call" and str(args.get("name") or "") in BUILTIN_NAMES and isinstance(args.get("arguments"), dict):
            name, args = str(args["name"]), args["arguments"]
        if name in WRITE_TOOLS and sess.mode == "plan":
            return False, "目前是唯讀規劃模式（plan），寫入工具已停用；請改為提出計畫。", None, [], None
        if sess.mode == "uncensored" and sess.has_delegate() and name in (BUILTIN_NAMES - ORCHESTRATOR_BUILTIN_NAMES):
            return (False, f"無審查調度大腦模式不在本機執行 {name}（指令與寫檔屬於實作）；上網查資料請用 web_search／web_fetch，實作請用 delegate_task 派給 AGY 子代理。",
                    None, [], None)
        try:
            if name == "read_file":
                return (*tool_read(sess.cwd, args, char_budget, allow_images=sess.has_vision), [], None)
            if name in ("write_file", "edit_file") and s2t_wanted(sess) \
                    and Path(str(args.get("path") or args.get("file_path") or "")).suffix.lower() in PROSE_EXTS:
                # notes and reports get the same Simplified -> Taiwan Traditional pass as the chat answer (the
                # old_string too, so an edit written from the model's own Simplified memory still matches the file)
                raw_args = args
                args = {k: to_traditional(v) if k in ("content", "old_string", "new_string") and isinstance(v, str)
                        else v for k, v in args.items()}
                if name == "edit_file" and args != raw_args:
                    res = tool_edit(sess.cwd, args)
                    # a file that really is in Simplified: its old_string only matches as written
                    return res if res[0] else tool_edit(sess.cwd, {**args, "old_string": raw_args.get("old_string")})
            if name == "write_file":
                return tool_write(sess.cwd, args)
            if name == "edit_file":
                return tool_edit(sess.cwd, args)
            if name == "list_dir":
                ok, txt, loc = tool_list(sess.cwd, args)
                return ok, head_tail(txt, char_budget), loc, [], None
            if name == "glob_files":
                ok, txt, loc = tool_glob(sess.cwd, args)
                return ok, head_tail(txt, char_budget, "請縮小 pattern 或 path"), loc, [], None
            if name == "grep_search":
                ok, txt, loc = tool_grep(sess.cwd, args, sess.cancel_event)
                return ok, head_tail(txt, char_budget, "請縮小 path/glob 或加更精確的 pattern"), loc, [], None
            if name == "run_shell":
                refusal = mass_kill_refusal(str(args.get("command") or ""))
                if refusal:
                    return False, refusal, None, [], None
                return (*tool_shell(sess.cwd, args, sess.cancel_event, char_budget), [], None)
            if name == "web_search":
                txt, n = web_search(str(args["query"]), int(args.get("max_results") or 6), str(args.get("site") or ""),
                                    recent_days=int(args.get("recent_days") or 0))
                return n > 0, head_tail(txt, char_budget), None, [], None
            if name == "web_fetch":
                return (*tool_web_fetch(args, char_budget), [], None)
            if name == "tw_stock":
                return (*tool_tw_stock(args, char_budget), [], None)
            if name == "calc":
                ok, txt = tool_calc(args)
                return ok, txt, None, [], None
            if name == "task_plan":
                for k in ("goal", "steps", "facts", "avoid"):
                    if args.get(k) is not None:
                        sess.task_ledger[k] = args[k]
                sess.save()
                summary_bits = [f"{k}: {v}" for k, v in sess.task_ledger.items() if v]
                return True, "已更新長任務工作筆記：\n" + "\n".join(summary_bits), None, [], None
            route = sess._route.get(name)
            if route is None:
                proxy = sess.t3_proxy()
                if proxy is not None:  # a deferred T3 tool called by its own name: route through tool_call
                    name, args = "tool_call", {"name": name, "arguments": args}
                    route = (proxy, "tool_call")
                else:
                    return False, f"未知工具：{name}。可用工具見系統工具清單。", None, [], None
            client, real = route
            # The T3 proxy `tool_call {"name": X, "arguments": {...}}` reaches the same tools: police what it wraps.
            inner = str(args.get("name") or "") if real == "tool_call" else real
            inner_args = args.get("arguments") if real == "tool_call" else args
            if real == "tool_call" and not isinstance(inner_args, dict):
                inner_args = {}
                args["arguments"] = inner_args
            clamp_note: Optional[str] = None
            if inner == "delegate_task":
                block_err, clamp_note = _enforce_delegate_policy(inner_args, sess.last_user_text, sess.agy_models)
                if block_err:
                    return False, block_err + "（修正 target 後重新呼叫 delegate_task 即可。）", None, [], None
            box: Dict[str, Any] = {}

            def run() -> None:
                try:
                    box["r"] = client.call_tool(real, args)
                except Exception as exc:  # noqa: BLE001
                    box["e"] = exc

            th = threading.Thread(target=run, daemon=True)
            th.start()
            while th.is_alive():
                th.join(0.25)
                if sess.cancel_event.is_set():
                    return False, "已取消（MCP 呼叫在背景結束）", None, [], None
            if "e" in box:
                return False, f"MCP 工具 {name} 失敗：{box['e']}", None, [], None
            ok, txt = box["r"]
            if ok and inner == "orchestrator_capabilities":
                sess.agy_models = _agy_models_from_caps(txt) or sess.agy_models
                txt = _compact_orchestrator_caps(txt)
            if ok and inner == "delegate_task" and str(inner_args.get("mode") or "async") != "wait":
                txt += ("\n（子代理在背景執行：本輪可直接結束等喚醒；收到完成通知後先用 task_status 核對狀態與交付物，"
                        "再向使用者宣告完成。）")
            if clamp_note:
                txt = f"{clamp_note}\n{txt}"
            return ok, head_tail(txt, char_budget, "結果過長"), None, [], None
        except KeyError as exc:
            return False, f"缺少必要參數：{exc}", None, [], None
        except Exception as exc:  # noqa: BLE001
            log_err(traceback.format_exc())
            return False, f"{type(exc).__name__}: {exc}", None, [], None

    def handle_prompt(self, req_id: Any, params: Dict[str, Any]) -> None:
        sid = str(params.get("sessionId") or "")
        sess = self.sessions.get(sid)
        if sess is None:
            self.transport.error(req_id, -32602, f"Unknown sessionId: {sid}")
            return
        with sess.turn_lock:
            sess.cancel_event.clear()
            try:
                self._run_turn(req_id, sess, params)
            except urllib.error.HTTPError as he:
                detail = http_body(he)[:500]
                self.transport.error(req_id, -32000, f"Strata HTTP {he.code}: {detail}")
            except urllib.error.URLError as ue:
                self.transport.error(req_id, -32000, f"本機模型伺服器無法連線 {self.base_url}（{ue.reason}）。{START_HINT}")
            except StrataHTTPError as se:
                self.transport.error(req_id, -32000, f"Strata error: {se}")
            except Exception as exc:  # noqa: BLE001
                log_err(traceback.format_exc())
                self.transport.error(req_id, -32000, f"Agent turn error: {type(exc).__name__}: {exc}")

    def _run_turn(self, req_id: Any, sess: StrataSession, params: Dict[str, Any]) -> None:
        sid = sess.sid
        raw_prompt = params.get("prompt")
        raw_text_check = extract_prompt_text(raw_prompt).strip()

        cmd = re.match(r"^/(compact|context|clear|engine)\b\s*(.*)$", raw_text_check, re.S)
        if cmd:
            name, arg = cmd.group(1), cmd.group(2).strip()
            if name == "engine":
                self.say(sid, self._engine_command(sess, arg.lower()))
                self._push_options(sess)
            elif name == "context":
                self.say(sid, self._usage_line(sess))
            elif name == "clear":
                sess.history, sess.announced, sess.task_ledger = [], {}, {}
                sess.save()
                self.say(sid, "已清空對話歷史。")
            else:
                _ok, msg = self.compact(sess, arg, emit=True)
                self.say(sid, msg)
                self.update(sid, {"sessionUpdate": "usage_update", "used": sess.estimate_prompt(
                    [{"role": "system", "content": sess.system_prompt()}, *sess.history]), "size": CTX})
            self.transport.respond(req_id, {"stopReason": "end_turn"})
            return

        if not engine_health(sess.base_url):  # switched off: start it for this message
            self.say(sid, "（本機模型目前關閉，正在啟動，約 1 分鐘……）\n\n")
            engine_turn(True)
            if not wait_engine(sess.base_url, True, ENGINE_START_WAIT_S, sess.cancel_event):
                raise StrataHTTPError(f"本機模型 {ENGINE_START_WAIT_S} 秒內沒有啟動完成。{START_HINT}")
            self._push_options(sess)
        self._sync_session_engine(sess)  # vision on/off and the served model can change across Basalt restarts

        user_text, prompt_images = extract_prompt(raw_prompt, cwd=sess.cwd, allow_images=sess.has_vision)
        sess.last_user_text = user_text
        user_text = _compact_t3_handoff(user_text.strip())
        if prompt_images and sess.has_vision and not user_text:
            user_text = "請分析附上的媒體（圖片／影片）內容。"

        # Pressure valve at the turn boundary (calibrated to SOFT_CTX so Basalt's 8 GB elastic KV pool stays fast)
        # One step, on the hot KV: the summary request extends the cached conversation (near-free prefill), and the
        # next turn reads only the short summary. Rewriting history first (relieve_pressure) would force a cold
        # re-read of everything AND hand the summariser truncated evidence. Drift tests to 157K showed no quality
        # loss, so compaction is about speed/VRAM, not intelligence: do it late and once.
        base = [{"role": "system", "content": sess.system_prompt()}, *sess.history]
        if sess.history and sess.estimate_prompt(base) > SOFT_CTX * TURN_COMPACT_AT:
            ok, _msg = self.compact(sess)
            if ok:
                self.update(sid, {"sessionUpdate": "agent_thought_chunk", "content": {
                    "type": "text", "text": "（context 將滿，已自動壓縮先前對話）\n"}})

        turn_start = len(sess.history)
        full_user_text = self._context_header(sess, user_text) + user_text
        superhigh = sess.effort == "superhigh"
        if superhigh:
            full_user_text += SUPERHIGH_PREAMBLE
        if prompt_images and sess.has_vision:
            user_content: Any = [{"type": "text", "text": full_user_text}] + [
                ({"type": "video_url", "video_url": {"url": u[len("video_file://"):]}}
                 if u.startswith("video_file://") else {"type": "image_url", "image_url": {"url": u}})
                for u in prompt_images
            ]
        else:
            user_content = full_user_text
        sess.history.append({"role": "user", "content": user_content})
        tools = sess.tools()
        tot_in = tot_out = tot_cached = tot_reason = 0
        stop_reason = "end_turn"
        nudged_length = False
        continuations = 0
        seen_calls: set = set()
        failures = 0
        searches = shell_searches = 0
        final_forced = False
        sh_voted = False
        sh_disagreed = False
        sh_scratch_start: Optional[int] = None
        sh_verifies = 0
        tool_uq_retries = 0
        uq_warned_keys: Set[str] = set()
        failure_notes: List[str] = []

        sh_gate_at = turn_start  # history index of the last acceptance pass: a new one needs new changes after it
        run_nudged = False
        code_dirty = False  # a code file was changed by a successful call and no run_shell has run since
        high_code_checked = False
        high_reflexion_done = False

        _UNSAFE_SANDBOX_RE = re.compile(
            r"\b(subprocess|socket|urllib|http|requests|shutil|os\.remove|os\.unlink|os\.rmdir|"
            r"os\.system|popen|ctypes|winreg|__import__|eval|exec)\b|open\s*\([^)]*['\"][wa+]"
        )

        def _extract_py_solution(text: str) -> Tuple[str, str, Optional[Tuple[int, int, str]]]:
            blocks = list(re.finditer(r"```(?:python|py)?\s*\n(.*?)```", text, re.S))
            defs = [m for m in blocks if re.search(r"^\s*(def|class)\s", m.group(1), re.M)]
            if not defs:
                return "", "", None
            best = max(defs, key=lambda m: len(m.group(1)))
            raw = best.group(1).strip()
            stripped = "\n".join(ln for ln in raw.splitlines() if not re.match(r"^assert\b", ln)).strip()
            return raw, stripped, (best.start(1), best.end(1), best.group(1))

        def _run_py_sandbox(code_src: str, timeout_s: float = 5.0) -> Tuple[bool, str]:
            if not code_src.strip():
                return False, "empty code"
            if _UNSAFE_SANDBOX_RE.search(code_src):
                return False, "blocked unsafe code"
            try:
                compile(code_src, "<sandbox>", "exec")
            except SyntaxError as exc:
                return False, f"SyntaxError: {exc}"
            with tempfile.TemporaryDirectory(prefix="strata-verify-") as td:
                tp = Path(td) / "verify.py"
                tp.write_text(code_src, encoding="utf-8")
                try:
                    pr = subprocess.run([sys.executable, "-I", str(tp)], cwd=td, capture_output=True, text=True,
                                        timeout=timeout_s, encoding="utf-8", errors="replace")
                    return pr.returncode == 0, (pr.stderr or pr.stdout)[-500:]
                except subprocess.TimeoutExpired:
                    return False, "timeout (>5s)"
                except Exception as exc:  # noqa: BLE001
                    return False, f"sandbox error: {exc}"

        def _extract_asserts(text: str) -> List[str]:
            out: List[str] = []
            for ln in text.splitlines():
                s = ln.strip().strip("`")
                if s.startswith("assert "):
                    try:
                        compile(s, "<assert>", "exec")
                        out.append(s)
                    except SyntaxError:
                        pass
            return out

        def _missing_subquestions(q_txt: str, a_txt: str) -> List[int]:
            body = re.sub(r"^\[[^\]]*\]\s*", "", q_txt.strip())
            nums = [int(m.group(1)) for m in re.finditer(r"(?:^|\s)([1-9])[\).．、](?=\s|\S)", body)]
            if len(nums) < 2:
                return []
            k_max = max(nums)
            if sorted(set(nums)) != list(range(1, k_max + 1)) or k_max > 9:
                return []
            missing = []
            for i in range(1, k_max + 1):
                if not re.search(rf"(^|\n)\s*(#+\s*)?(\*\*)?\s*({i}[\).、．:]|[（(]{i}[）)])", a_txt):
                    missing.append(i)
            return missing

        def _last_user_with_directive(base_msgs: List[Dict[str, Any]], directive: str) -> List[Dict[str, Any]]:
            copied = list(base_msgs)
            for idx in range(len(copied) - 1, -1, -1):
                if copied[idx].get("role") == "user":
                    m = dict(copied[idx])
                    c = m.get("content")
                    if isinstance(c, str):
                        m["content"] = f"{c}\n\n{directive}"
                    elif isinstance(c, list):
                        m["content"] = [*c, {"type": "text", "text": f"\n\n{directive}"}]
                    copied[idx] = m
                    break
            return copied

        def _turn_tool_names(since: int) -> set:
            return {tc.get("function", {}).get("name") for m in sess.history[since:]
                    for tc in (m.get("tool_calls") or []) if isinstance(tc, dict)}

        def _call_with_kv_recovery(cur_tools: List[Dict[str, Any]], *, force_tool: bool = False,
                                   emit_text: bool = True, emit: bool = True,
                                   sampling_override: Optional[Dict[str, Any]] = None,
                                   regime: Optional[str] = None) -> Tuple[Dict[str, Any], int]:
            msgs = [{"role": "system", "content": sess.system_prompt()}, *sess.history]
            if sess.room_left(msgs) < 4000:
                # A long task filling the context by itself: first fold this turn's work into progress notes while the
                # KV is hot and the evidence is intact; only then (or for short turns) shrink old tool output.
                if len(sess.history) - turn_start >= MID_TURN_COMPACT_MIN_MSGS:
                    if self._compact_turn(sess, turn_start):
                        self.update(sid, {"sessionUpdate": "agent_thought_chunk", "content": {
                            "type": "text", "text": "\n（長任務：本輪進度已整理成筆記並釋放 context，繼續執行……）\n"}})
                        msgs = [{"role": "system", "content": sess.system_prompt()}, *sess.history]
                if sess.room_left(msgs) < 1500:
                    sess.relieve_pressure(max(turn_start + 1, len(sess.history) - 2))
                    msgs = [{"role": "system", "content": sess.system_prompt()}, *sess.history]
                if sess.room_left(msgs) < 500:
                    sess.relieve_pressure(max(turn_start + 1, len(sess.history) - 1), aggressive=True)
                    msgs = [{"role": "system", "content": sess.system_prompt()}, *sess.history]
            est = sess.estimate_prompt(msgs)
            eff_reg = regime or _classify_task_regime(user_text, code_dirty=code_dirty, used_tools=_turn_tool_names(turn_start))
            try:
                return stream_round_resilient(
                    sess, msgs, cur_tools, self.transport, force_tool=force_tool, emit=emit, emit_text=emit_text,
                    sampling_override=sampling_override, regime=eff_reg
                ), est
            except Exception as exc:
                if not _is_kv_pool_full(exc):
                    raise
                log_err(f"KV pool full ({exc}); aggressively shrinking history and retrying once")
                sess.relieve_pressure(max(turn_start + 1, len(sess.history) - 1), aggressive=True)
                if turn_start > 0:
                    msgs_chk = [{"role": "system", "content": sess.system_prompt()}, *sess.history]
                    if sess.estimate_prompt(msgs_chk) > SOFT_CTX - 4500:
                        sess.history[:] = [
                            {"role": "user", "content": "（系統）較早對話已省略以釋放顯卡 KV 空間。"},
                            {"role": "assistant", "content": "明白，繼續處理本輪任務。"},
                            *sess.history[turn_start:],
                        ]
                self.update(sid, {"sessionUpdate": "agent_thought_chunk", "content": {
                    "type": "text", "text": "\n（本輪累積內容接近 8 GB 顯卡 KV 上限，已自動精簡先前工具輸出後重試……）\n"}})
                msgs2 = [{"role": "system", "content": sess.system_prompt()}, *sess.history]
                est2 = sess.estimate_prompt(msgs2)
                return stream_round_resilient(
                    sess, msgs2, cur_tools, self.transport, force_tool=force_tool, emit=emit, emit_text=emit_text,
                    sampling_override=sampling_override, regime=eff_reg
                ), est2

        for _round in range(MAX_TOOL_ROUNDS):
            if sess.cancel_event.is_set():
                stop_reason = "cancelled"
                break
            # First round of a request that explicitly asks to look something up: a tool call is required, so the
            # answer cannot come from the model's memory (observed once: a "read the official page" task answered
            # with zero tool calls).  tool_choice is not part of the prompt, so the KV prefix is unaffected.
            force = _round == 0 and not prompt_images and needs_lookup(user_text)
            used_so_far = _turn_tool_names(turn_start)
            emit_text_round = not (superhigh and not sh_voted and not (used_so_far - PARALLEL_SAFE))
            try:
                r, estimate = _call_with_kv_recovery(tools, force_tool=force, emit_text=emit_text_round)
            except Exception:
                if _round == 0 and len(sess.history) == turn_start + 1:
                    del sess.history[turn_start:]
                raise
            if "I have thought about this long enough" in (r.get("reasoning") or ""):
                log_err("thinking budget reached: Strata's wrap-up breaks KV reuse for the next request")
            usage = r.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens") or 0)
            c_tok = int(usage.get("completion_tokens") or 0)
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            if p_tok and estimate:
                sess.calib = max(0.6, min(1.8, 0.5 * sess.calib + 0.5 * (p_tok / max(1, estimate / sess.calib))))
            sess.last_prompt_tokens = p_tok
            sess.last_used = p_tok + c_tok
            tot_in += p_tok
            tot_out += c_tok
            tot_cached += cached
            tot_reason += rtok
            if r["finish"] == "cancelled":
                stop_reason = "cancelled"
                if r["content"]:
                    if not emit_text_round:
                        self.say(sid, r["content"])
                    sess.history.append({"role": "assistant", "content": r["content"]})
                break
            reasoning = r.get("reasoning") or ""
            clean_rc = _sanitize_reasoning_for_history(reasoning, bool(r.get("loop_cut")))
            calls = r["calls"]
            if not calls:
                if not r["content"].strip() and not nudged_length and r["finish"] != "cancelled":
                    # thinking used up max_tokens (or ended) with no answer: ask once for the answer
                    nudged_length = True
                    hist_fail: Dict[str, Any] = {"role": "assistant", "content": ""}
                    if clean_rc:
                        hist_fail["reasoning_content"] = clean_rc
                    sess.history.append(hist_fail)
                    sess.history.append({"role": "user", "content": "（系統）思考已達上限，請直接根據目前資訊給出答案。"})
                    continue
                msg: Dict[str, Any] = {"role": "assistant", "content": r["content"]}
                if clean_rc:
                    msg["reasoning_content"] = clean_rc
                if r["finish"] == "length" and continuations < MAX_CONTINUATIONS and not sess.cancel_event.is_set():
                    if not emit_text_round and r["content"]:
                        self.say(sid, r["content"])
                    # the answer itself was cut off by max_tokens: let it finish instead of ending mid-sentence
                    continuations += 1
                    sess.history.append(msg)
                    sess.history.append({"role": "user", "content": "（系統）上一則回覆因長度上限被截斷。請從斷掉的地方直接接續，"
                                                                   "不要重複已寫的內容、不要重新開頭或總結前文。"})
                    continue
                if superhigh and r["content"].strip() and not sess.cancel_event.is_set() \
                        and _round < MAX_TOOL_ROUNDS - 3:
                    used = _turn_tool_names(turn_start)
                    if not sh_voted and not (used - PARALLEL_SAFE):
                        # Super High 3.0: Adaptive Early-Exit + DiffCodeGen Auto-Fuzz + Equivalence Clustering + V1-Infer 2-Way Pairwise
                        sh_voted = True
                        base_msgs = [{"role": "system", "content": sess.system_prompt()}, *sess.history]
                        sh_scratch_start = len(sess.history)
                        sess.history.append(msg)
                        self.update(sid, {"sessionUpdate": "agent_thought_chunk", "content": {
                            "type": "text", "text": f"\n（Super High 3.0：啟動正交多視角、自動邊界沙盒與 V1 淘汰裁決中……）\n"}})
                        cand_dicts: List[Dict[str, Any]] = [{
                            "id": SUPERHIGH_LENSES[0]["id"],
                            "lens": SUPERHIGH_LENSES[0]["name"],
                            "content": r["content"].strip(),
                            "deepconf": r.get("deepconf"),
                        }]

                        def _candidate(_k: int) -> Tuple[int, Optional[Dict[str, Any]]]:
                            if sess.cancel_event.is_set():
                                return _k, None
                            lens = SUPERHIGH_LENSES[(_k + 1) % len(SUPERHIGH_LENSES)]
                            samp = _lens_sampling(lens, sess.more_samplers, is_basalt=sess.is_basalt)
                            l_msgs = _last_user_with_directive(base_msgs, lens["directive"])
                            try:
                                rr = stream_round_resilient(
                                    sess, l_msgs, tools, self.transport, emit=False,
                                    sampling_override=samp, session_id=f"{sess.sid}#sh{_k + 1}"
                                )
                                return _k, rr
                            except Exception as exc:
                                log_err(f"superhigh candidate failed: {exc}")
                                return _k, None

                        # Adaptive DeepConf fast-path: if Candidate A already passes all explicit asserts with high confidence,
                        # verify with 1 orthogonal candidate (B) first; only spawn C & D on disagreement or low confidence.
                        u_asserts_init = _extract_asserts(user_text)
                        a_dc = r.get("deepconf") or {}
                        a_fast_ok = False
                        if u_asserts_init and a_dc.get("tail_lp", -9.0) >= -0.25 and a_dc.get("low_spans", 1) == 0:
                            _r0, a_strip, _sp0 = _extract_py_solution(cand_dicts[0]["content"])
                            if a_strip:
                                a_fast_ok, _ = _run_py_sandbox(a_strip + "\n" + "\n".join(u_asserts_init), 4.0)

                        n_extra = SUPERHIGH_VOTES - 1
                        extra_indices = list(range(n_extra))
                        early_b_done = False
                        if a_fast_ok and n_extra >= 2:
                            _kb, rrb = _candidate(0)
                            early_b_done = True
                            if rrb is not None:
                                usage_b = rrb.get("usage") or {}
                                tot_in += int(usage_b.get("prompt_tokens") or 0)
                                tot_out += int(usage_b.get("completion_tokens") or 0)
                                if (rrb.get("content") or "").strip() and not rrb.get("calls"):
                                    lens_b = SUPERHIGH_LENSES[1]
                                    cand_dicts.append({
                                        "id": lens_b["id"], "lens": lens_b["name"],
                                        "content": rrb["content"].strip(), "deepconf": rrb.get("deepconf"),
                                    })
                                    _rb, b_strip, _spb = _extract_py_solution(rrb["content"])
                                    b_ok = bool(b_strip) and _run_py_sandbox(b_strip + "\n" + "\n".join(u_asserts_init), 4.0)[0]
                                    if b_ok:
                                        extra_indices = []  # Both A and B passed 100% with high confidence!
                                        self.update(sid, {"sessionUpdate": "agent_thought_chunk", "content": {
                                            "type": "text", "text": "（Super High 3.0：高信心雙路實跑全過，提前完成驗證）\n"}})
                            if extra_indices:
                                extra_indices = extra_indices[1:]

                        if extra_indices:
                            w_lim = min(SUPERHIGH_MAX_WORKERS, len(extra_indices))
                            if w_lim > 1 and sess.estimate_prompt(base_msgs) <= SUPERHIGH_PARALLEL_MAX_PROMPT:
                                with concurrent.futures.ThreadPoolExecutor(max_workers=w_lim) as pool:
                                    cands = list(pool.map(_candidate, extra_indices))
                            else:
                                cands = [_candidate(k) for k in extra_indices]
                            for _k, rr in cands:
                                if rr is None:
                                    continue
                                usage_k = rr.get("usage") or {}
                                tot_in += int(usage_k.get("prompt_tokens") or 0)
                                tot_out += int(usage_k.get("completion_tokens") or 0)
                                if (rr.get("content") or "").strip() and not rr.get("calls"):
                                    lens = SUPERHIGH_LENSES[(_k + 1) % len(SUPERHIGH_LENSES)]
                                    cand_dicts.append({
                                        "id": lens["id"],
                                        "lens": lens["name"],
                                        "content": rr["content"].strip(),
                                        "deepconf": rr.get("deepconf"),
                                    })

                        if len(cand_dicts) >= 2 and not sess.cancel_event.is_set():
                            # Pre-judge safe sandbox test matrix + DiffCodeGen auto-fuzz when no asserts were given
                            test_matrix_lines: List[str] = []
                            u_asserts = _extract_asserts(user_text)
                            c_asserts: List[str] = []
                            for cd in cand_dicts:
                                for a_ln in _extract_asserts(cd["content"]):
                                    if a_ln not in u_asserts and a_ln not in c_asserts:
                                        c_asserts.append(a_ln)
                            all_asserts = (u_asserts + c_asserts)[:10]

                            py_cands: Dict[str, str] = {}
                            for cd in cand_dicts:
                                _raw, stripped, _span = _extract_py_solution(cd["content"])
                                if stripped and not _UNSAFE_SANDBOX_RE.search(stripped):
                                    py_cands[str(cd["id"])] = stripped

                            probe_exprs: List[str] = []
                            for a_ln in all_asserts:
                                pm = re.match(r"^assert\s+([A-Za-z_]\w*\([^\n]+?\))\s*(?:==|!=|is\b|<=|>=|<|>)", a_ln)
                                if pm:
                                    ex_s = pm.group(1).strip()
                                    if ex_s not in probe_exprs and not _UNSAFE_SANDBOX_RE.search(ex_s):
                                        try:
                                            compile(ex_s, "<probe_expr>", "eval")
                                            probe_exprs.append(ex_s)
                                        except SyntaxError:
                                            pass
                                if len(probe_exprs) >= 6:
                                    break

                            # DiffCodeGen: if prompt had no asserts and >=2 candidates wrote Python defs, generate 6-8 boundary expressions
                            if not probe_exprs and len(py_cands) >= 2 and sess.is_basalt:
                                sample_sig = "\n".join(ln for ln in next(iter(py_cands.values())).splitlines()[:14])
                                fuzz_schema = {
                                    "type": "object",
                                    "properties": {"exprs": {"type": "array", "items": {"type": "string"}}},
                                    "required": ["exprs"],
                                }
                                fuzz_prompt = (
                                    "請針對下方題目與 Python 函式簽名，產出 6 至 8 個「單行純運算 Python 呼叫運算式」"
                                    "（不可含 import、I/O、隨機數或賦值，只寫函式呼叫如 `foo([])`、`foo([1, -1])`），"
                                    "涵蓋典型、空輸入、單一元素、負數、重複值與邊界情況。\n"
                                    f"題目：{user_text[:700]}\n簽名參考：\n```python\n{sample_sig}\n```"
                                )
                                try:
                                    fr = stream_round_resilient(
                                        sess,
                                        [{"role": "system", "content": "你是邊界測試輸入生成器，只輸出合法 JSON。"},
                                         {"role": "user", "content": fuzz_prompt}],
                                        [], self.transport, max_tokens=1024, budget=512, emit=False,
                                        sampling_override={"thinking_temperature": 0.4, "temperature": 0.15, "top_p": 0.9, "top_k": 20},
                                        response_format={"type": "json_schema", "json_schema": {"name": "diffcodegen_fuzz", "strict": True, "schema": fuzz_schema}},
                                        session_id=f"{sess.sid}#shfuzz",
                                    )
                                    fu = fr.get("usage") or {}
                                    tot_in += int(fu.get("prompt_tokens") or 0)
                                    tot_out += int(fu.get("completion_tokens") or 0)
                                    fdata = json.loads((fr.get("content") or "{}").strip())
                                    for ex_s in (fdata.get("exprs") or [])[:8]:
                                        ex_s = str(ex_s).strip()
                                        if ex_s and ex_s not in probe_exprs and not _UNSAFE_SANDBOX_RE.search(ex_s):
                                            try:
                                                compile(ex_s, "<fuzz_expr>", "eval")
                                                probe_exprs.append(ex_s)
                                            except SyntaxError:
                                                pass
                                except Exception as exc:  # noqa: BLE001
                                    log_err(f"diffcodegen fuzz skipped: {exc}")

                            pass_counts: Dict[str, int] = {}
                            probe_results: Dict[str, List[str]] = {}
                            for cd in cand_dicts:
                                cid = str(cd["id"])
                                _raw, stripped, _span = _extract_py_solution(cd["content"])
                                if not stripped:
                                    continue
                                if all_asserts:
                                    passed_cnt = 0
                                    fails_note: List[str] = []
                                    for a_ln in all_asserts:
                                        ok_s, err_s = _run_py_sandbox(stripped + "\n" + a_ln, 4.0)
                                        if ok_s:
                                            passed_cnt += 1
                                        else:
                                            fails_note.append(f"{a_ln[:50]} -> {err_s.splitlines()[-1] if err_s else 'fail'}")
                                    pass_counts[cid] = passed_cnt
                                    test_matrix_lines.append(
                                        f"候選 {cid} ({cd['lens']}): 通過 {passed_cnt}/{len(all_asserts)} 項 assert"
                                        + (f"（失敗：{'; '.join(fails_note[:2])}）" if fails_note else "")
                                    )
                                if probe_exprs and not _UNSAFE_SANDBOX_RE.search(stripped):
                                    p_lines = [stripped, "import json as _pjson", "_pout = []"]
                                    for ex_s in probe_exprs:
                                        p_lines.extend([
                                            "try:",
                                            f"    _pout.append(repr({ex_s})[:80])",
                                            "except Exception as _pe:",
                                            "    _pout.append(f'ERR:{type(_pe).__name__}')",
                                        ])
                                    p_lines.append("print(_pjson.dumps(_pout, ensure_ascii=False))")
                                    p_src = "\n".join(p_lines)
                                    try:
                                        compile(p_src, "<probe>", "exec")
                                        with tempfile.TemporaryDirectory(prefix="strata-probe-") as td:
                                            tp = Path(td) / "probe.py"
                                            tp.write_text(p_src, encoding="utf-8")
                                            pr = subprocess.run([sys.executable, "-I", str(tp)], cwd=td, capture_output=True,
                                                                text=True, timeout=4.0, encoding="utf-8", errors="replace")
                                            if pr.returncode == 0 and pr.stdout.strip():
                                                vals = json.loads(pr.stdout.strip().splitlines()[-1])
                                                if isinstance(vals, list):
                                                    probe_results[cid] = [str(v) for v in vals]
                                    except Exception:  # noqa: BLE001
                                        pass

                            if len(probe_results) >= 2:
                                for pi, ex_s in enumerate(probe_exprs):
                                    row = {cid: vals[pi] for cid, vals in probe_results.items() if pi < len(vals)}
                                    if len(set(row.values())) >= 2:
                                        sh_disagreed = True
                                        test_matrix_lines.append(
                                            f"分歧輸入實測：{ex_s} -> " + ", ".join(f"候選 {k}={v}" for k, v in row.items())
                                        )

                            # Output Equivalence Clustering fast-path: skip Judge when strong majority agrees with 0 errors
                            def _cand_rank_key(cd: Dict[str, Any]) -> Tuple[float, float]:
                                dc = cd.get("deepconf") or {}
                                return (float(dc.get("self_certainty") or 0.0), float(dc.get("conf_score") or 0.0))

                            fast_winner: Optional[Dict[str, Any]] = None
                            if early_b_done and len(cand_dicts) == 2 and all_asserts:
                                if all(pass_counts.get(str(cd["id"]), -1) == len(all_asserts) for cd in cand_dicts):
                                    v0 = probe_results.get(str(cand_dicts[0]["id"]))
                                    v1 = probe_results.get(str(cand_dicts[1]["id"]))
                                    if not probe_results or (v0 is not None and v0 == v1):
                                        fast_winner = max(cand_dicts, key=_cand_rank_key)
                            if fast_winner is None and len(probe_results) >= 3 and len(probe_exprs) >= 3:
                                valid_idx = [
                                    i for i in range(len(probe_exprs))
                                    if any(i < len(vs) and not vs[i].startswith("ERR:") for vs in probe_results.values())
                                ]
                                clusters: Dict[Tuple[str, ...], List[Dict[str, Any]]] = {}
                                if len(valid_idx) >= 3:
                                    for cd in cand_dicts:
                                        cid = str(cd["id"])
                                        vals = probe_results.get(cid)
                                        if not vals or any(i >= len(vals) or vals[i].startswith("ERR:") for i in valid_idx):
                                            continue
                                        if all_asserts and pass_counts.get(cid, 0) < len(all_asserts):
                                            continue
                                        sig = tuple(vals[i] for i in valid_idx)
                                        clusters.setdefault(sig, []).append(cd)
                                if clusters:
                                    top_cluster = max(clusters.values(), key=len)
                                    need_votes = max(3, math.ceil(0.75 * len(cand_dicts)))
                                    if len(top_cluster) >= need_votes:
                                        fast_winner = max(top_cluster, key=_cand_rank_key)
                                        self.update(sid, {"sessionUpdate": "agent_thought_chunk", "content": {
                                            "type": "text",
                                            "text": f"（Super High 3.0：沙盒等價分群達 {len(top_cluster)}/{len(cand_dicts)} 共識且全數無誤，免 Judge 直接選取最高信心解）\n",
                                        }})

                            if fast_winner is not None:
                                win_txt = fast_winner["content"]
                                self.say(sid, win_txt)
                                sess.history[sh_scratch_start:] = [{"role": "assistant", "content": win_txt}]
                                stop_reason = "end_turn"
                                break

                            # V1-Infer 2-Way Pairwise Elimination (when >=3 candidates): narrows to 2 finalists before final Judge
                            finalists = cand_dicts
                            if len(cand_dicts) >= 3 and sess.is_basalt and not sess.cancel_event.is_set():
                                matrix_pre = "\n".join(test_matrix_lines) if test_matrix_lines else None
                                pw_schema = {
                                    "type": "object",
                                    "properties": {
                                        "winner": {"type": "string", "enum": ["A", "B"]},
                                        "reason": {"type": "string"},
                                    },
                                    "required": ["winner", "reason"],
                                }

                                def _duel(ca: Dict[str, Any], cb: Dict[str, Any], tag: str) -> Dict[str, Any]:
                                    nonlocal tot_in, tot_out
                                    try:
                                        dr = stream_round_resilient(
                                            sess,
                                            [{"role": "system", "content": sess.system_prompt()},
                                             {"role": "user", "content": f"原題目：\n{user_text[:2500]}\n\n" + superhigh_pairwise_prompt(ca, cb, matrix_pre)}],
                                            [], self.transport, max_tokens=1024, budget=1024, emit=False,
                                            sampling_override={"thinking_temperature": 0.70, "temperature": 0.15, "top_p": 0.90, "top_k": 20},
                                            response_format={"type": "json_schema", "json_schema": {"name": "v1_pairwise", "strict": True, "schema": pw_schema}},
                                            session_id=f"{sess.sid}#shduel_{tag}",
                                        )
                                        du = dr.get("usage") or {}
                                        tot_in += int(du.get("prompt_tokens") or 0)
                                        tot_out += int(du.get("completion_tokens") or 0)
                                        dj = json.loads((dr.get("content") or "{}").strip())
                                        return cb if str(dj.get("winner")).upper() == "B" else ca
                                    except Exception as exc:  # noqa: BLE001
                                        log_err(f"v1 pairwise duel {tag} skipped: {exc}")
                                        return max((ca, cb), key=_cand_rank_key)

                                w1 = _duel(cand_dicts[0], cand_dicts[1], "1")
                                w2 = _duel(cand_dicts[2], cand_dicts[3], "2") if len(cand_dicts) >= 4 else cand_dicts[2]
                                finalists = [w1, w2]
                                sh_disagreed = True
                                self.update(sid, {"sessionUpdate": "agent_thought_chunk", "content": {
                                    "type": "text",
                                    "text": f"（Super High 3.0：V1 兩兩淘汰決出決賽候選 {w1['id']} vs {w2['id']}，進入最終綜合裁決……）\n",
                                }})

                            matrix_txt = "\n".join(test_matrix_lines) if test_matrix_lines else None
                            sess.history.append({"role": "user", "content": superhigh_judge_prompt(finalists, matrix_txt)})
                            self.say(sid, "**Super High 最終答案：**\n\n")
                            continue
                        if not emit_text_round and r["content"]:
                            self.say(sid, r["content"])
                        stop_reason = map_stop_reason(r["finish"])
                        break
                    fresh = _turn_tool_names(sh_gate_at)
                    changed = fresh & WRITE_TOOLS or (fresh & {"run_shell"} and not sh_voted and sh_verifies == 0)
                    if changed and sh_verifies < SUPERHIGH_VERIFY_ROUNDS:
                        if not emit_text_round and r["content"]:
                            self.say(sid, r["content"])
                        sh_verifies += 1
                        sess.history.append(msg)
                        sh_gate_at = len(sess.history)
                        sess.history.append({"role": "user", "content": SUPERHIGH_VERIFY_PROMPT})
                        self.say(sid, f"\n\n---\n（Super High：驗收第 {sh_verifies} 輪——對照需求、實跑驗證……）\n\n")
                        continue
                if not emit_text_round and r["content"]:
                    self.say(sid, r["content"])

                if (not superhigh and not run_nudged and sess.effort in ("high", "xhigh") and r["content"].strip()
                        and not sess.cancel_event.is_set() and _round < MAX_TOOL_ROUNDS - 2 and code_dirty):
                    # cheap version of Super High's acceptance gate: code changed this turn and nothing ran after it
                    run_nudged = True
                    self.say(sid, "\n\n---\n（改過的程式還沒實際執行，先驗證一次……）\n\n")
                    sess.history.append(msg)
                    sess.history.append({"role": "user", "content": RUN_CHECK_NUDGE})
                    continue

                if (not superhigh and sess.effort in ("high", "xhigh") and not high_code_checked
                        and r["content"].strip() and not sess.cancel_event.is_set() and _round < MAX_TOOL_ROUNDS - 2):
                    u_asserts = _extract_asserts(user_text)
                    raw_py, stripped_py, py_span = _extract_py_solution(r["content"])
                    if u_asserts and stripped_py:
                        high_code_checked = True
                        ok_strip, err_strip = _run_py_sandbox(stripped_py + "\n" + "\n".join(u_asserts), 5.0)
                        if not ok_strip and err_strip != "blocked unsafe code":
                            self.say(sid, "\n\n---\n（自動沙盒範例驗證未過，修正中……）\n\n")
                            sess.history.append(msg)
                            sess.history.append({
                                "role": "user",
                                "content": (f"（系統沙盒驗證）執行題目範例失敗：\n{err_strip}\n"
                                            "請修正函式簽名／邏輯並輸出完整 ```python 程式碼（勿在區塊頂層附 assert）。"),
                            })
                            continue
                        if raw_py != stripped_py and py_span is not None:
                            ok_raw, _ = _run_py_sandbox(raw_py + "\n" + "\n".join(u_asserts), 5.0)
                            if not ok_raw:
                                # Self-authored top-level assert broke valid function: store stripped block
                                a0, a1, _ = py_span
                                msg["content"] = r["content"][:a0] + stripped_py + "\n" + r["content"][a1:]

                if (not superhigh and sess.effort in ("high", "xhigh") and not high_reflexion_done
                        and r["content"].strip() and not sess.cancel_event.is_set() and _round < MAX_TOOL_ROUNDS - 2):
                    eff_reg = _classify_task_regime(user_text, code_dirty=code_dirty, used_tools=_turn_tool_names(turn_start))
                    dc = r.get("deepconf") or {}
                    missing_qs = _missing_subquestions(user_text, r["content"])
                    need_dc = (eff_reg in ("precision", "critical") or sess.mode == "critic") and (
                        (dc.get("n_substantive", 0) >= 16 and dc.get("action") == "escalate") or bool(r.get("loop_cut"))
                    )
                    if missing_qs or need_dc:
                        high_reflexion_done = True
                        if missing_qs:
                            v_instr = f"[System Audit] Your draft missed numbered sub-question(s) {', '.join(map(str, missing_qs))}. Provide complete answers to all numbered items."
                        elif eff_reg == "precision":
                            v_instr = (
                                "[DeepConf Precision Audit] Re-check formulas, signs, units, edge cases, and function signatures above. "
                                "If completely accurate, reply ONLY `[VERIFIED_OK]`; otherwise output the full corrected final answer."
                            )
                        else:
                            v_instr = (
                                "[DeepConf Anti-Sycophancy & Epistemic Audit] Audit your draft above: "
                                "(1) Did you cave to a flawed user premise or ghostwrite a false claim? "
                                "(2) On niche details, did you mix up attributions (who proposed what / which foundry made which chip), object scales (wafer vs reticle, gross vs net), or fabricate uncertain specs/counts? "
                                "If completely accurate and non-sycophantic, reply ONLY `[VERIFIED_OK]`; otherwise output the full corrected final answer."
                            )
                        v_msgs = [{"role": "system", "content": sess.system_prompt()}, *sess.history, msg, {"role": "user", "content": v_instr}]
                        try:
                            vr = stream_round_resilient(
                                sess, v_msgs, [], self.transport, max_tokens=4096, budget=2048,
                                emit=False, tool_choice="none",
                                sampling_override={"temperature": 0.35, "top_p": 0.90, "top_k": 20, "min_p": 0.03},
                            )
                            v_usage = vr.get("usage") or {}
                            tot_in += int(v_usage.get("prompt_tokens") or 0)
                            tot_out += int(v_usage.get("completion_tokens") or 0)
                            v_txt = (vr.get("content") or "").strip()
                            if v_txt and not v_txt.startswith("[VERIFIED_OK]") and not v_txt.startswith("VERIFIED_OK"):
                                self.say(sid, f"\n\n---\n（自我驗算校訂）\n\n{v_txt}")
                                sess.history.append(msg)
                                sess.history.append({"role": "user", "content": v_instr})
                                v_msg: Dict[str, Any] = {"role": "assistant", "content": v_txt}
                                v_rc = _sanitize_reasoning_for_history(vr.get("reasoning") or "", bool(vr.get("loop_cut")))
                                if v_rc:
                                    v_msg["reasoning_content"] = v_rc
                                sess.history.append(v_msg)
                                stop_reason = map_stop_reason(vr.get("finish") or "stop")
                                break
                        except Exception as exc:
                            log_err(f"high reflexion check skipped: {exc}")

                if sh_scratch_start is not None and r["content"].strip():
                    # Drop the ephemeral 3-candidate judge dump from permanent history so future turns save ~10K KV tokens.
                    sess.history[sh_scratch_start:] = [msg]
                else:
                    sess.history.append(msg)
                stop_reason = map_stop_reason(r["finish"])
                break

            if not emit_text_round and r["content"].strip():
                self.say(sid, r["content"])
            parsed: List[Tuple[Dict[str, Any], Dict[str, Any], Optional[str]]] = []
            for tc in calls:
                schema = sess._schemas.get(tc["name"])
                args, err = parse_tool_args(tc["arguments"], schema)
                parsed.append((tc, args, err))
            amsg: Dict[str, Any] = {"role": "assistant", "content": r["content"] or "", "tool_calls": [
                {"id": tc["id"], "type": "function",
                 "function": {"name": tc["name"], "arguments": _history_args(tc["arguments"], args)}}
                for tc, args, _e in parsed]}
            if clean_rc:
                amsg["reasoning_content"] = clean_rc
            sess.history.append(amsg)

            for tc, args, _e in parsed:
                self.update(sid, {"sessionUpdate": "tool_call", "toolCallId": tc["id"], "title": tool_title(tc["name"], args),
                                  "kind": tool_kind_for(tc["name"]), "status": "in_progress", "rawInput": args})

            # per-call output budget from the room really left (shared across this round's calls)
            room_tokens = max(800, sess.room_left([{"role": "system", "content": sess.system_prompt()}, *sess.history]))
            share = max(600, int(room_tokens * 0.8) // max(1, len(parsed)))
            char_budget = max(1500, min(48000, chars_for_tokens(share)))

            # Function-Calling UQ Gate: intercept severely uncertain high-risk tool arguments BEFORE _exec_tool
            uq_hit = inspect_tool_call_uq(calls, r.get("lp_tools")) if (sess.has_logprobs and tool_uq_retries < 2) else None

            def run_one(item: Tuple[Dict[str, Any], Dict[str, Any], Optional[str]]):
                nonlocal tool_uq_retries
                tc, args, err = item
                if err:
                    return False, err, None, [], None
                key = _tool_dedupe_key(sess.cwd, tc["name"], args)
                if (uq_hit is not None and tc["name"] == uq_hit[0]
                        and (not uq_hit[3] or tc["id"] == uq_hit[3]) and key not in uq_warned_keys):
                    uq_warned_keys.add(key)
                    tool_uq_retries += 1
                    log_err(f"tool UQ gate blocked {tc['name']} tok={uq_hit[1]!r} lp={uq_hit[2]:.2f}")
                    return (
                        False,
                        f"（系統低信心工具參數攔截）呼叫 {tc['name']} 的參數片段「{uq_hit[1]}」置信度極低（logprob={uq_hit[2]:.2f}），"
                        "疑似未查證就猜測路徑、代號或指令參數。請先確認已讀取清單或用只讀工具核對後再執行。",
                        None, [], None,
                    )
                if key in seen_calls and tc["name"] not in WRITE_TOOLS and tc["name"] != "run_shell":
                    return (False, "這個呼叫本輪已做過（結果在上方）。不要重複；換來源、換關鍵字，或直接用已有資料作答。",
                            None, [], None)
                seen_calls.add(key)
                return self._exec_tool(sess, tc["name"], args, char_budget)

            if len(parsed) > 1 and all(tc["name"] in PARALLEL_SAFE and not e for tc, _a, e in parsed):
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(parsed))) as pool:
                    outcomes = list(pool.map(run_one, parsed))
            else:
                outcomes = [run_one(item) for item in parsed]

            prev_failures = failures
            failures += sum(1 for o in outcomes if not o[0])
            for (tc_f, a_f, _e_f), (ok_f, po_f, *_r_f) in zip(parsed, outcomes):
                if not ok_f and len(failure_notes) < 6:
                    failure_notes.append(f"{tc_f['name']}({str(a_f)[:80]}) -> {str(po_f)[:140]}")
            prev_shell, prev_searches = shell_searches, searches
            for tc, a_, _e in parsed:
                if is_search_call(tc["name"], a_):
                    searches += 1
                    shell_searches += tc["name"] == "run_shell"
            reminder_txt = loop_reminder(_round + 1, MAX_TOOL_ROUNDS, failures, shell_searches, searches,
                                         prev_shell, prev_searches, prev_failures)
            if reminder_txt:
                # anti-spin: say so in the newest tool result (new text at the end, so the KV prefix is untouched)
                ok0, payload0, *rest0 = outcomes[-1]
                reminder = "\n\n" + reminder_txt
                if isinstance(payload0, list):
                    payload0 = [*payload0, {"type": "text", "text": reminder.strip()}]
                else:
                    payload0 = str(payload0) + reminder
                outcomes[-1] = (ok0, payload0, *rest0)
            round_tool_images: List[Dict[str, Any]] = []
            for (tc, args, _e), (ok, _po, _l, _d, _ln) in zip(parsed, outcomes):  # in execution order
                name_x, args_x = tc["name"], args or {}
                if name_x == "tool_call" and isinstance(args_x.get("arguments"), dict):  # T3 proxy wrapper
                    name_x, args_x = str(args_x.get("name") or ""), args_x["arguments"]
                if name_x == "run_shell":
                    code_dirty = False
                elif ok and name_x in WRITE_TOOLS:
                    pth = str(args_x.get("path") or args_x.get("file_path") or args_x.get("filePath") or "")
                    if pth.lower().endswith(CODE_EXTS):
                        code_dirty = True
            for (tc, args, _e), (ok, payload_out, loc, diffs, line) in zip(parsed, outcomes):
                content: List[Dict[str, Any]] = list(diffs)
                tool_history_content: Any = payload_out
                if isinstance(payload_out, list):
                    text_summary = "\n".join(str(p.get("text") or "") for p in payload_out if isinstance(p, dict) and p.get("type") == "text").strip() or "（已讀取媒體）"
                    img_parts = [p for p in payload_out if isinstance(p, dict) and p.get("type") in MEDIA_PART_TYPES]
                    if img_parts:
                        round_tool_images.extend(img_parts)
                        # Strata 0.2.28 Service.has_vision() omits q4s, stripping role="tool" images; pass via user message.
                        tool_history_content = text_summary + "\n（視覺／影片畫面已附加於下一則訊息，請直接依畫面判讀回答，勿用 run_shell 寫腳本解析。）"
                    content.append({"type": "content", "content": {"type": "text", "text": text_summary}})
                    raw_len = len(text_summary)
                else:
                    text_str = str(payload_out)
                    content.append({"type": "content", "content": {"type": "text", "text": text_str}})
                    raw_len = len(text_str)
                upd: Dict[str, Any] = {"sessionUpdate": "tool_call_update", "toolCallId": tc["id"],
                                       "status": "completed" if ok else "failed", "content": content,
                                       "rawOutput": {"ok": ok, "chars": raw_len}}
                if loc:
                    upd["locations"] = [{"path": loc, **({"line": line} if line else {})}]
                self.update(sid, upd)
                sess.history.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": tool_history_content})
            if round_tool_images:
                sess.history.append({
                    "role": "user",
                    "_tool_media": True,
                    "content": [
                        {"type": "text", "text": "（工具 read_file 回傳的圖片／影片畫面如下，請直接依視覺內容回答）"},
                        *round_tool_images,
                    ],
                })
                prune_old_tool_images(sess.history)
            if sess.cancel_event.is_set():
                stop_reason = "cancelled"
                break
        else:
            final_forced = True

        if final_forced and not sess.cancel_event.is_set():
            # Out of tool rounds while still calling tools: never drop the turn's work with a max_turn_requests error.
            # One last round with tools switched off forces a written answer from what was already read.
            sess.history.append({"role": "user", "content": FINAL_ANSWER_NUDGE})
            r, _est_f = _call_with_kv_recovery([], force_tool=False)
            usage = r.get("usage") or {}
            tot_in += int(usage.get("prompt_tokens") or 0)
            tot_out += int(usage.get("completion_tokens") or 0)
            tot_cached += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            sess.last_used = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0) or sess.last_used
            content = (r.get("content") or "").strip()
            if r.get("finish") == "cancelled":
                stop_reason = "cancelled"
            elif content:
                msg_f: Dict[str, Any] = {"role": "assistant", "content": r.get("content") or ""}
                f_rc = _sanitize_reasoning_for_history(r.get("reasoning") or "", bool(r.get("loop_cut")))
                if f_rc:
                    msg_f["reasoning_content"] = f_rc
                sess.history.append(msg_f)
                stop_reason = map_stop_reason(r.get("finish") or "stop")
            else:
                stop_reason = "max_turn_requests"
        elif final_forced:
            stop_reason = "cancelled"

        sess.save()
        if sess.last_used:
            self.update(sid, {"sessionUpdate": "usage_update", "used": sess.last_used, "size": CTX})
        resp: Dict[str, Any] = {"stopReason": stop_reason}
        if tot_in or tot_out:
            u: Dict[str, Any] = {"inputTokens": tot_in, "outputTokens": tot_out, "totalTokens": tot_in + tot_out,
                                 "cachedReadTokens": tot_cached}
            if tot_reason:
                u["thoughtTokens"] = tot_reason
            resp["usage"] = u
        self.transport.respond(req_id, resp)
        # Async post-turn ACE + ReasoningBank reflection (zero user latency, separate KV session)
        if stop_reason == "end_turn" and ((failures >= 2) or sh_disagreed):
            last_ans = ""
            if sess.history and sess.history[-1].get("role") == "assistant":
                last_ans = str(sess.history[-1].get("content") or "")
            if last_ans.strip():
                pb_scope = Path(sess.cwd).name or "global"
                pb_note = "；".join(failure_notes) if failure_notes else "Super High 多視角出現實測分歧後由 V1 淘汰裁決收斂"
                threading.Thread(
                    target=self._reflect_to_playbook,
                    args=(sess, pb_scope, user_text, pb_note, last_ans),
                    daemon=True,
                ).start()

    # ---- main loop --------------------------------------------------------------------------
    def serve(self) -> int:
        threading.Thread(target=prune_session_files, daemon=True).start()
        while True:
            raw_line = sys.stdin.buffer.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                log_err(f"Bad JSON-RPC line: {exc}")
                continue
            if not isinstance(msg, dict) or "method" not in msg:
                continue
            req_id = msg.get("id")
            method = msg.get("method")
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            if method == "initialize":
                self.handle_initialize(req_id)
            elif method == "session/new":
                threading.Thread(target=self._open_session, args=(req_id, params, None), daemon=True).start()
            elif method == "session/resume":
                rsid = str(params.get("sessionId") or "")
                if not rsid:
                    self.transport.error(req_id, -32602, "sessionId is required")
                else:
                    threading.Thread(target=self._open_session, args=(req_id, params, rsid), daemon=True).start()
            elif method == "session/set_config_option":
                self.handle_set_config_option(req_id, params)
            elif method == "session/set_mode":
                self.handle_set_mode(req_id, params)
            elif method == "session/cancel":
                self.handle_cancel(params)
                if req_id is not None:
                    self.transport.respond(req_id, {})
            elif method == "session/close":
                self.handle_close(req_id, params)
            elif method == "session/prompt":
                threading.Thread(target=self.handle_prompt, args=(req_id, params), daemon=True).start()
            elif method == "shutdown":
                if req_id is not None:
                    self.transport.respond(req_id, {})
                break
            elif req_id is not None:
                self.transport.error(req_id, -32601, f"Unsupported method: {method}")
        for sess in list(self.sessions.values()):
            for c in sess.mcp_clients:
                c.close()
        return 0


def main() -> int:
    return AcpAgentServer().serve()


if __name__ == "__main__":
    raise SystemExit(main())
