# Getting Started

**← [README / Architecture](README.md)**

---

**Release note:** PyPI still serves `0.3.7`; this branch prepares `0.3.8`.
Do not install the PyPI package yet. A direct Git install also does not build the
web frontend automatically. Until `0.3.8` is published, use the source-build
steps below (including the frontend build) if you want to test this branch.

---

## Quick start (macOS)

```bash
brew install ollama pipx node
git clone --branch gpt-development https://github.com/bigabius-source/winda.git
cd winda
cd frontend && npm ci && npm run build && cd ..
python -c "import shutil; shutil.copytree('frontend/dist', 'src/local/api/static', dirs_exist_ok=True)"
pipx install .
local2 setup
local2
```

By default, the web UI and local message bus listen only on this computer.
Only if you intentionally need access from another device on your LAN, start
LoCAL2 with `local2 --expose-lan`. This exposes the unauthenticated UI and
message bus to the network; use it only on a trusted network.

---

## Windows Installation Guide

This guide walks through installation step by step. No prior experience with Python or the command line is assumed.

**What you'll install:**

| Software | Purpose | Size |
|---|---|---|
| Python | Runs LoCAL2 | ~25 MB |
| Ollama | Runs the AI models locally — nothing is sent to the cloud | ~50 MB |
| Node.js 20+ | Builds the web interface from source | ~50 MB |
| AI models | The brains (downloaded once, stored on your machine) | ~11 GB |
| Chrome, Edge, or Chromium | Visible desktop browser used for Google search and manual CAPTCHA confirmation | Existing browser installation |
| LoCAL2 | The AI assistant | ~50 MB |

**Estimated time:** 20–30 minutes, plus download time for the AI models.

**Minimum hardware:** 16 GB RAM recommended for the default `gemma4:e4b` model, Windows 10 version 2004 or newer (or Windows 11). 8 GB systems are not recommended and may fail to load the model or allocate its context.

---

### Step 1 — Install Python

1. Open your web browser and go to **https://www.python.org/downloads/**
2. Click the large yellow **"Download Python 3.x.x"** button (Python 3.11 or 3.12 is recommended).
3. Open the downloaded file (it will be named something like `python-3.x.x-amd64.exe`).
4. **Before clicking anything else:** at the bottom of the first screen, check the box that says **"Add Python to PATH"**. This step is easy to miss and causes problems if skipped.
5. Click **"Install Now"** and wait for it to finish.
6. Click **Close**.

**Verify it worked:** Press the Windows key, type `cmd`, press Enter. A black window opens — this is the Command Prompt. Type the following and press Enter:

```
python --version
```

You should see something like `Python 3.12.4`. If you see an error instead, go back and reinstall Python, making sure to check "Add Python to PATH."

---

### Step 2 — Install Ollama

Ollama runs the AI models on your computer. No data leaves your machine.

1. Go to **https://ollama.com**
2. Click **"Download"** at the top of the page, then click **"Download for Windows"**.
3. Open the downloaded file (`OllamaSetup.exe`) and follow the prompts.
4. When installation finishes, a small llama icon will appear in the system tray — the row of small icons in the bottom-right corner of your screen, near the clock. This means Ollama is running.

**Verify it worked:** In Command Prompt, type:

```
ollama --version
```

You should see a version number like `ollama version 0.x.x`.

---

### Step 3 — Download the AI models

LoCAL2 uses several AI models. You download them once — they are stored permanently on your machine.

Open Command Prompt and run each of these commands, pressing Enter after each one and waiting for it to finish:

**Default text and vision model (~6.3 GB):**
```
ollama pull gemma4:e4b
```

**Memory indexing model (~274 MB — downloads quickly):**
```
ollama pull nomic-embed-text
```


Each command shows a progress bar. Wait for it to say `success` before moving on. If your internet connection drops partway through, just run the same command again — it will resume where it left off.

> The response critic reuses `gemma4:e4b`; no separate evaluator model needs to be downloaded.

---

### Step 4 — Web search (Google, no API key)

LoCAL2 can search Google through an installed desktop Chrome, Edge, or Chromium browser using local CDP; this first Google search does not require Docker. To enable additional searches in the same model turn and automatic fallback when Google fails, start the local SearXNG service with `local2 searxng up` (Docker Desktop required). First-time setup copies the SearXNG files but does not start the container or download a bundled browser.

Google may occasionally request CAPTCHA, sign-in, or a consent choice. Winda attempts to restore and focus its browser window, then pauses the current search. Desktop operating systems may prevent automatic foreground activation, so you may need to switch to the Winda browser manually. Complete the requested step; the same search then resumes automatically. You can sign in to your Google account in this dedicated browser profile; the session is retained between Winda runs. Signing in may reduce repeated prompts but does not guarantee that Google will never ask for verification. Winda does not solve or bypass CAPTCHA challenges.

---

### Step 5 — Build and install LoCAL2

Install Node.js 20 or newer from https://nodejs.org, then open Command Prompt
and run:

```bat
git clone --branch gpt-development https://github.com/bigabius-source/winda.git
cd winda
cd frontend
npm ci
npm run build
cd ..
python -c "import shutil; shutil.copytree('frontend/dist', 'src/local/api/static', dirs_exist_ok=True)"
pip install .
```

Wait for the line that says `Successfully installed local2`.

Then run the first-time setup:

```
local2 setup
```

This creates a data folder at `C:\Users\YourName\.local2\`, copies default settings there, and verifies the AI models are ready.

---

### Step 6 — Start LoCAL2

```
local2
```

Your default browser will open to **http://localhost:8000** and you can start chatting.

---

### Every time you use LoCAL2

1. Make sure the **Ollama llama icon** is visible in the system tray. If it's not there, open the Start menu, search for **Ollama**, and launch it. Wait about 30 seconds.
2. If you use multiple searches or Google fallback, start Docker Desktop and run `local2 searxng up` after a reboot. The SearXNG container stays running in the background.
3. Open Command Prompt and run `local2`. Google Search starts automatically with Winda.

---

### Windows Troubleshooting

**"'python' is not recognized as an internal or external command"**
You skipped the "Add Python to PATH" checkbox. Go to Control Panel → Programs → Uninstall a program, remove Python, then reinstall from Step 1 and check that box.

**"'local2' is not recognized as an internal or external command"**
Close Command Prompt and open a new one. If that doesn't fix it, run `python -m pip install .` (run from the cloned `winda` directory after building the frontend) instead, then try again.

**Ollama isn't responding / chat just spins**
Check the system tray for the llama icon. If it's not there, open the Start menu, find Ollama, and launch it. Give it 30 seconds to start before trying LoCAL2 again.

**Google Search cannot find a browser**
Install Google Chrome, Microsoft Edge, or Chromium, then restart Winda. If the browser is installed in a non-standard location, set `LOCAL2_BROWSER_PATH` to its executable before starting Winda.

**Google Search asks for a CAPTCHA**
Switch to the visible Winda Google browser window if it is not already in front, then complete Google's check. Winda keeps the search pending and automatically continues when the results page appears. If you do not complete the check before the configured `manual_captcha_timeout` (default 300 seconds), the tool returns a timeout error.
---

## Prerequisites (macOS)

- Python 3.11 or 3.12 is recommended.
- [Ollama](https://ollama.com) — download the macOS app or `brew install ollama`
- Node.js 20+ and npm — required to build the web UI when installing from source

---

## Install (macOS)

```bash
brew install pipx node
git clone --branch gpt-development https://github.com/bigabius-source/winda.git
cd winda
cd frontend && npm ci && npm run build && cd ..
python -c "import shutil; shutil.copytree('frontend/dist', 'src/local/api/static', dirs_exist_ok=True)"
pipx install .
local2 setup
```

`local2 setup` does six things:
1. Writes default config files to `~/.local2/config/`
2. Copies `docker-compose.yml` and SearXNG settings to `~/.local2/`
3. Generates a random `MY_SEARX_SECRET` in `~/.local2/.env`
4. Pulls `gemma4:e4b` (vision model for image queries)
5. Pulls `nomic-embed-text` (embeddings for memory and RAG library)
6. Checks configuration; Google Search uses an installed desktop browser

The default text and vision model is `gemma4:e4b`. The critic reuses this installed model; no separate Prometheus model is required.

---

## Run

```bash
local2                          # web UI, opens browser at http://localhost:8000
local2 --headless               # full local stack, no browser pop
local2 --panels                 # web UI + read-only Qt observer windows
local2 --model gemma4:27b       # override the generator model at startup
local2 --web-port 9000          # use a different port

# Remote-bus mode — run only the web server; agents stay on another machine
local2 --web-only --ipaddress 192.168.1.10
```

---

## Web search

Google Search is the default provider and runs through an installed visible Chrome, Edge, or Chromium browser over loopback CDP. By default, Google handles the first search per user request; additional searches use the configured SearXNG instance, and SearXNG is also tried automatically if Google fails. Start SearXNG with `local2 searxng up` before relying on those additional searches or fallback. Manual CAPTCHA/sign-in/consent is handled before fallback. No external search API or API key is required. `local2 setup` does not download a browser.

To switch providers, edit `~/.local2/config/web_search.yaml`: use `provider: noapi_google` for Google, `provider: searxng` for an existing SearXNG instance, or `provider: mock` for tests.

---

## Academic search (optional)

`search_papers` uses the Semantic Scholar API. It works without a key at public rate limits. For higher limits:

```bash
echo 'export SEMANTIC_SCHOLAR_API_KEY=<your-key>' >> ~/.zshrc
source ~/.zshrc
```

Get a free key at [semanticscholar.org/product/api](https://www.semanticscholar.org/product/api).

---

## Configuration

User config lives in `~/.local2/config/`. Defaults are written there by `local2 setup` and can be edited freely — upgrades never overwrite them.

| File | Controls |
|---|---|
| `generator.yaml` | Models, context size, temperature, tool timeout, Ollama timeout, thinking mode, system prompt |
| `web_search.yaml` | Search provider (`noapi_google`, `searxng`, or `mock`), SearXNG URL, Google search allowance per request, max results |
| `web_fetch.yaml` | Max chars extracted, fetch timeout |
| `critic.yaml` | Critic model, grading rubrics, grade timeout |
| `memory.yaml` | ChromaDB path, collection, retrieval settings |
| `search_memory.yaml` | Max results from memory search |
| `semantic_scholar.yaml` | Max results, request timeout |
| `librarian.yaml` | Chunk size/overlap, RAG library collections, librarian model and prompts |
| `personas.yaml` | Persona definitions (name, seed text) |
| `location.yaml` | Optional static location override (skips live IP lookup) |
| `bus.yaml` | ZMQ proxy ports |
| `system.yaml` | Instance ID, debug flags |

---

## Document library (RAG)

LoCAL2 maintains a persistent local knowledge base. Use the Documents panel in the web UI, or the CLI:

```bash
# Ingest files into a named collection
PYTHONPATH=src python scripts/ingest.py --collection mba path/to/file.pdf

# List all ingested sources
PYTHONPATH=src python scripts/ingest.py --list
PYTHONPATH=src python scripts/ingest.py --list --collection mba

# Delete a source by filename
PYTHONPATH=src python scripts/ingest.py --delete "file.pdf" --collection mba
```

Supported formats: PDF, TXT, MD, PY, YAML, JSON, CSV. Files are chunked into 1500-character segments and embedded with `nomic-embed-text`. Re-ingesting the same file is safe — chunks are upserted by deterministic ID.

---

## Remote access

The web UI works from any browser on the same network — no installation needed on the remote device.

**From another Mac, iPad, or iPhone (same WiFi):**

1. Find the host machine's IP: `ipconfig getifaddr en0`
2. Open a browser to `http://<host-ip>:8000`

macOS firewall must allow inbound connections on port 8000 (System Settings → Network → Firewall).

**Running only the web server on a remote machine:**

```bash
# On the remote machine — no agents, no proxy, no GPU needed
local2 --web-only --ipaddress <host-ip>
```

This starts just the web server, which connects to the host machine's ZMQ bus. The host machine runs `local2` as normal and handles all generation and tool calls.

The host firewall must allow inbound connections on ports **8000** (HTTP/WebSocket) and **5570/5571** (ZMQ bus).

**Outside the local network:** Use [Tailscale](https://tailscale.com) or a VPN.

---

## File attachments

The web UI supports file attachments. Click the paperclip icon in the input bar to attach:

- **Images** (jpg, png, gif, webp) — sent to the model as vision input
- **Documents** (pdf, txt, md, py, js, ts, yaml, json, csv) — text is extracted and prepended to the query

Attachments are processed server-side before being included in the generation context.

---

## After a reboot

**Ollama:** On macOS, a stale `ollama serve` process can persist after reboot alongside the freshly launched Ollama.app, splitting IPv4 and IPv6 across two processes. If `ollama.chat()` hangs silently, check:

```bash
pgrep -fl ollama   # should show exactly one process
```

Kill the older PID if two appear.

**SearXNG (if using Docker):** Docker Desktop needs to be running before `docker compose up -d`.

---

## Development

Clone the repo and install in editable mode:

```bash
git clone --branch gpt-development https://github.com/bigabius-source/winda.git
cd winda
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Run the app:

```bash
python run_local.py          # equivalent to 'local2'
```

Run tests:

```bash
make test                    # or: PYTHONPATH=src python -m pytest tests/ -q
```

Build a distributable wheel (builds frontend first):

```bash
make dist
python -m build
```

Run the comparison harness (requires Winda running on port 8000):

```bash
make harness                 # or: python -m harness.server
```
