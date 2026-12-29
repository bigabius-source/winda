# Changelog

## 0.4.0 — 2026-12-29

- Replaced the Windows app entry point with a lightweight LAN chat bridge to Google AI Mode.
- Added PIN-protected mobile-friendly web UI, served on all LAN interfaces at port 8765.
- Added a persistent Playwright 1.66+ connection to the already-running Chrome default profile via `remote-debugging://chrome`; it does not launch a second browser or ask for approval on every chat turn.
- Serialized requests through one browser worker so multiple LAN clients share the same Google AI Mode conversation safely.
- Reduced the Windows runtime bundle to FastAPI, Uvicorn, Playwright, and Pydantic. Legacy LoCAL2 dependencies remain available through the optional `legacy` extra for the existing source/test suite.
- Requires Chrome 144+ with Remote debugging enabled at `chrome://inspect/#remote-debugging`; Winda uses Playwright 1.66+ `remote-debugging://chrome` to attach to the existing default profile and respects Chrome’s per-session Allow prompt.

All notable public changes to LoCAL2 are documented in this file.

## 0.3.11 — 2026-12-29

- Keep Google redirect resolution within the existing browser context instead of opening extra tabs.
- Bound CAPTCHA challenges and browser-lock waits so failed Google searches can reach the DDGS backup.
- Add a persistent Winda toolbar control to disable model reasoning for generation and compaction.

## 0.3.10 — 2026-12-29

- Open Google search URLs directly in Winda's visible browser and focus the results tab after navigation.
- Bound Google navigation, CAPTCHA handling, and browser cleanup to prevent long-running cancelled searches.
- Add a built-in DDGS backup using Bing, Brave, DuckDuckGo, and Yandex; no local SearXNG service is required by default.
- Keep Google to one search per user request and route subsequent or failed searches through non-Google backup engines.
- Bundle DDGS and its runtime dependencies in the Windows application.

## 0.3.9 — 2026-12-29

- Keep Google search in the visible Winda browser tab so results and verification prompts remain accessible.

## Public Baseline — 2026-07-18

Baseline commit: `e8a5054`

This release marks the boundary between the previously developed public
LoCAL2 platform and subsequent private thesis-related research.

Included in the baseline:

- LLM-native tool selection
- ZeroMQ participant communication
- Episodic engram storage and score-weighted retrieval
- Critic scoring and feedback
- Cognitive persona support
- Evaluation and comparison harnesses
- Model, tool, memory and state-transition observability

Thesis-specific methods, datasets, ablation protocols, analyses and results
developed after this baseline are not included.

## 0.3.7 — 2026-07-06

- Published the `local2` Python package to PyPI
- Added packaged web interface
- Added command-line entry point
- Added local installation and setup workflow
