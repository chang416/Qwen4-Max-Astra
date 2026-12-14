# Security Policy

## Scope

`Qwen4-Max-Astra` includes two security-critical components that interact with local files, shells, and binary model artifacts:

1. **Cognition 3.0 ACP Agent (`agent/qwen4_max_astra_agent.py`)**:
   - Executes LLM-generated Python verification snippets inside isolated `-I` subprocess sandboxes with static unsafe-API filtering.
   - Performs web fetching with strict SSRF protection (blocking loopback, private ranges, cloud metadata endpoints, and non-HTTP schemes).
   - Guards high-risk tool invocations (`write_file`, `edit_file`, `run_shell`, `web_fetch`) with Function-Calling Uncertainty Quantification (UQ) and anti-destructive command filters.
2. **FP32 Weight Merger (`tools/merge_trinity_basalt.py`)**:
   - Reads third-party `.safetensors` / `.gguf` LoRA adapters and writes `.basalt` v2 packs with full section-level SHA-256 integrity verification.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on [chang416/Qwen4-Max-Astra](https://github.com/chang416/Qwen4-Max-Astra/security/advisories/new). We aim to acknowledge reports within 72 hours and publish fixes promptly.
