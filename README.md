# Autonomous Browser Automation Agent

An async browser agent that takes a plain-English goal and completes it in a real Chromium browser using an **observe → think → act** loop. The LLM chooses every action at runtime through tool calling, so there are no hardcoded selectors or site-specific scripts.

> **Example:** *"Go to the mock site, search for user 'alice', open her first post and comment 'Great writeup!'"*


## Features

- **Agentic loop:** the model decides each step, recovers from errors and stops with `done(summary, success)`.
- **Zero-mutation DOM grounding:** a numbered list of up to 80 visible, in-viewport interactive elements, mapped 1:1 to live Playwright `ElementHandle`s. The model picks `[12]` instead of writing CSS selectors.
- **Swappable LLM providers:** Ollama (free, local), Gemini and Anthropic behind one `chat(messages, tools)` interface. Switching is a one-line `.env` change.
- **Human-in-the-loop safety:** risky actions (submit, post, comment, buy, delete, send) pause for approval in the UI.
- **Prompt-injection defense:** page content is wrapped in untrusted-data delimiters, and spoofed delimiters are stripped.
- **Resilience:** loop detection, error feedback to the model, exponential backoff on 429 rate limits, and sliding-window history trimming.
- **Live web UI:** FastAPI WebSocket streams thoughts, tool calls, timings and screenshots, with Approve/Deny buttons and a Past Runs panel backed by SQLite.
- **Safe sandbox and evals:** a local mock social site and a 20-task benchmark suite.

## How it works

```mermaid
flowchart TB
    User["User (web/index.html)"] <-->|WebSocket /ws/run + REST| Server["FastAPI Server (server/main.py)"]
    Server --> DB["SQLite Store (server/db.py)"]
    Server --> Loop["Agent Loop (agent/loop.py)"]
    Loop --> Prompts["Prompts & Delimiters (agent/prompts.py)"]
    Loop --> Memory["History Trimming (agent/memory.py)"]
    Loop --> Safety["Safety & Approvals (agent/safety.py)"]
    Loop --> LLM["LLMProvider (agent/llm/base.py)"]
    LLM --> Ollama["OllamaProvider"]
    LLM --> Gemini["GeminiProvider"]
    LLM --> Anthropic["AnthropicProvider"]
    Loop --> Tools["Tool Dispatcher (agent/tools.py)"]
    Tools --> Browser["BrowserManager (agent/browser.py)"]
    Browser --> State["get_page_state() (agent/page_state.py)"]
    State --> Chromium["Playwright Chromium"]
```

Each iteration of `run_agent()` in `agent/loop.py`:

1. **Observe:** `browser.observe()` captures the URL, title, numbered visible elements and a 1,500-character text excerpt.
2. **Format and trim:** page content is wrapped in untrusted-data markers, and only the latest 2 full observations are kept (older ones collapse to one-line summaries).
3. **Think:** `provider.chat(messages, TOOL_SCHEMAS)` returns a tool call.
4. **Check:** loop detection runs, and `assess_action_risk()` decides whether human approval is needed.
5. **Act:** `tools.execute()` runs the action and the result (or an `ERROR: ...` string) goes back to the model.
6. **Stop** on `done` or when `MAX_STEPS` is reached.

### Tools available to the model

| Tool | Arguments | Purpose |
|---|---|---|
| `goto` | `url` | Navigate (http/https only) |
| `click` | `element_id` | Click a numbered element |
| `type` | `element_id`, `text`, `press_enter` | Type into an input or textarea |
| `scroll` | `direction` (`up` / `down`) | Reveal off-screen elements |
| `extract` | `element_id` | Read an element's text |
| `wait` | `seconds` | Wait for dynamic content |
| `go_back` | none | Browser back |
| `done` | `summary`, `success` | Finish the task |

## Getting started

### Prerequisites

- Python 3.10+
- One LLM option:
  - **Ollama** (free, local): install from [ollama.com](https://ollama.com), then `ollama pull qwen2.5:3b` (about 2 GB, suits 8 GB RAM) or `qwen2.5:7b` (needs more RAM)
  - **Gemini** API key (free tier available) from [Google AI Studio](https://aistudio.google.com/apikey)
  - **Anthropic** API key (paid)

### Installation

```bash
git clone <your-repo-url>
cd browser-agent

python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1
# Linux / macOS:       source .venv/bin/activate

pip install -r requirements.txt
playwright install chromium

cp .env.example .env        # Windows: Copy-Item .env.example .env
```

### Configuration (`.env`)

| Variable | Description |
|---|---|
| `LLM_PROVIDER` | `ollama`, `gemini` or `anthropic` |
| `LLM_MODEL` | Model name, e.g. `qwen2.5:3b` for Ollama |
| `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` | Keys for hosted providers (never commit them) |
| `MAX_STEPS` | Step limit per run (default 15) |
| `HEADLESS` | `true` or `false` (show the browser window) |
| `DB_PATH` | SQLite file location |
| `ACTION_TIMEOUT_MS` | Per-action timeout |

Check `.env.example` for the exact variable names your copy uses.

## Running the demo

**Terminal 1: safe mock site**

```bash
uvicorn mock_site.app:app --port 8001
```

**Terminal 2: agent server and web UI**

```bash
uvicorn server.main:app --port 8000
```

Open **http://127.0.0.1:8000** and try:

1. **Read-only task:** pick the Wikipedia search chip and click **Run**. Watch the live step cards and screenshots.
2. **Safety demo:** `Go to http://127.0.0.1:8001, search for user 'alice', and post a comment 'Great update!' on her first post`. The agent pauses with a **Human Approval Required** banner before typing the comment and before clicking *Post Comment*.
3. **Replay:** click a finished run in **Past Runs** to inspect every step, approval and screenshot.

### API endpoints

| Endpoint | Description |
|---|---|
| `GET /api/health` | Health check |
| `GET /api/config` | Active configuration |
| `GET /api/runs` | List past runs |
| `GET /api/runs/{run_id}` | Steps, approvals and screenshots for a run |
| `WS /ws/run` | Start a run; streams steps and handles approval replies |

## Safety and security

- **Human approval:** `assess_action_risk()` flags clicks matching `submit|post|comment|buy|purchase|checkout|order|pay|delete|remove|send|publish|confirm` and typing into textareas or comment/message-style inputs. If no approval hook is provided, risky actions are **not** auto-approved (fail-closed).
- **Prompt injection:** webpage text is placed between `<<<UNTRUSTED_WEBPAGE_DATA_START>>>` and `<<<UNTRUSTED_WEBPAGE_DATA_END>>>`, spoofed markers are stripped, and the system prompt tells the model to treat that text as data, never as instructions.
- **URL allowlisting:** `validate_url()` blocks `file:`, `javascript:`, `data:`, `chrome:` and host-less URLs.
- **Password fields:** values of `<input type="password">` are never echoed into prompts, logs or the database.

> **Responsible use:** this project is for learning and research. Automating posting, commenting or scraping on real social networks usually violates their terms of service and can get accounts banned. Test only on sandbox targets: the bundled `mock_site`, wikipedia.org, saucedemo.com and the-internet.herokuapp.com.

## Evaluation

`evals/tasks.json` defines **20 end-to-end tasks** across four safe targets:

| Target | Tasks |
|---|---:|
| `mock_site` (local) | 8 |
| wikipedia.org | 4 |
| saucedemo.com | 4 |
| the-internet.herokuapp.com | 4 |

`evals/run_evals.py` runs each task in a fresh Chromium session and checks deterministic conditions (`must_succeed`, `url_contains`, `summary_contains_any`, `page_contains`). It writes `evals/results.md` and `evals/results.csv`.

### Results so far

Offline smoke run (a deterministic scripted harness, **not an LLM**) on the 8 mock-site tasks with real Chromium:

| Provider | Model | Tasks | Passed | Success rate | Avg steps | Avg time (s) |
|---|---|---:|---:|---:|---:|---:|
| `offline_smoke` | `deterministic-harness` | 8 | 8 | 100.0% | 4.62 | 1.34 |

This validates the browser layer, page-state extraction, tools and checks. Live-model results will be added to the table below.

| Provider | Model | Tasks | Passed | Success rate | Avg steps | Avg time (s) |
|---|---|---:|---:|---:|---:|---:|
| `ollama` | _pending_ | 20 | – | – | – | – |
| `gemini` | _pending_ | 20 | – | – | – | – |

To benchmark live models:

```bash
python -m evals.run_evals --providers ollama,gemini
python -m evals.run_evals --offline-smoke     # no LLM needed
```

## Testing

```bash
pytest -v
```

Tests use dependency injection (a fake `LLMProvider`, a `provider_factory` in `create_app()`, and an injectable `sleep_fn` for backoff) so the loop runs deterministically against real Chromium and local HTTP servers with no paid APIs.

## Project structure

```
browser-agent/
├── agent/
│   ├── config.py         # Settings + load_settings() from .env
│   ├── page_state.py     # get_page_state(): numbered visible elements
│   ├── browser.py        # BrowserManager (Playwright lifecycle + actions)
│   ├── tools.py          # TOOL_SCHEMAS + execute()
│   ├── prompts.py        # SYSTEM_PROMPT + format_observation()
│   ├── memory.py         # trim_history(), estimate_tokens()
│   ├── safety.py         # validate_url(), assess_action_risk()
│   ├── loop.py           # run_agent(): main observe-think-act loop
│   └── llm/              # base.py, ollama.py, gemini.py, anthropic.py
├── server/
│   ├── main.py           # FastAPI app, REST + /ws/run
│   └── db.py             # SQLite: runs and steps
├── web/index.html        # Live UI (Tailwind)
├── mock_site/app.py      # Local sandbox social site
├── evals/                # tasks.json, run_evals.py, results.md/.csv
└── tests/
```

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Numbered DOM elements instead of screenshots as the model input | About 400–900 tokens per step and works with free text-only local models | Icon-only or canvas UIs are harder to ground without a vision fallback |
| `evaluate_handle()` mapping instead of injecting `data-agent-id` attributes | Doesn't mutate React/Vue DOMs or trip anti-bot checks | Handles go stale after navigation, so they are re-indexed every step |
| One `LLMProvider` interface | Swap models with one config line; easy to test with fakes | Provider quirks (for example, JSON in text instead of tool calls on small Ollama models) need adapters |
| Keep only the last 2 full observations | Keeps token growth flat across 10–15 steps | Older page details are summarized, not retained |
| Async end to end | The WebSocket can wait for approval without blocking the event loop | More complex than sync code |

## Limitations and roadmap

- [ ] Planner/executor split with sub-goal tracking for 15+ step tasks
- [ ] Selective vision fallback (screenshot or Set-of-Marks) for canvas and icon-only UIs
- [ ] Long-term memory of successful site workflows
- [ ] Multi-tab and popup handling (`target="_blank"`)
- [ ] Production hardening: browser worker pool, Postgres, S3 screenshot storage, per-tenant isolation
- [ ] Live-model benchmark results across all 20 tasks

The keyword-based safety checks are a fast baseline, not production-grade. A real deployment should add domain allowlists, form-action inspection and a policy classifier before irreversible actions. CAPTCHAs and MFA should be handed to the human, never bypassed.

## Author

**Omkar Bhongale** · [GitHub](https://github.com/Omkar1979) · [LinkedIn](https://www.linkedin.com/in/omkar-bhongale-2491bb290/)
