# Maintainers

## Primary Maintainer

- **Chen-An Chang (張辰安)** — GitHub: [@chang416](https://github.com/chang416)
  - Role: Creator, Primary Maintainer, Core Weight-Surgery & Cognition 3.0 Agent Architect
  - Scope: `tools/merge_trinity_basalt.py`, `agent/qwen4_max_astra_agent.py`, `configs/`, `benchmarks/`, releases & security triage

## Governance & Maintenance Workflow

- All changes to the weight-surgery pipeline (`tools/`) and ACP agent (`agent/`) are gated by unit tests (`tests/test_cognition3.py`) via GitHub Actions CI.
- Security-sensitive paths (isolated Python `-I` execution sandbox, SSRF/URL validation in web fetching, and binary `.basalt` SHA-256 verification) require strict review before release.
- Issues and Pull Requests from the Traditional Chinese (`zh-TW`) and global local-LLM community are triaged directly by the primary maintainer.
