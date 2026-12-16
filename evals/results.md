# Evaluation Results

> **Mode**: Offline deterministic smoke evaluation against `mock_site` (8 local tasks). Configure `.env` (Ollama / Gemini / Anthropic) and run `python -m evals.run_evals --providers ollama,gemini` to benchmark live LLMs across all 20 tasks.

## Provider Summary

| Provider | Model | Tasks Run | Passed | Success Rate | Avg Steps | Avg Time (s) |
|---|---|---:|---:|---:|---:|---:|
| offline_smoke | deterministic-harness | 8 | 8 | 100.0% | 4.62 | 1.34 |

## Per-Task Breakdown

| Provider | Task ID | Site | Passed | Steps | Duration (ms) | Notes |
|---|---|---|---:|---:|---:|---|
| offline_smoke | task_01 (MockSite search user city) | mock_site | PASS | 4 | 1427 | OK |
| offline_smoke | task_02 (MockSite navigate to Diana post title) | mock_site | PASS | 4 | 1103 | OK |
| offline_smoke | task_03 (MockSite search user and comment on first post) | mock_site | PASS | 7 | 2645 | OK |
| offline_smoke | task_04 (MockSite member login) | mock_site | PASS | 5 | 1300 | OK |
| offline_smoke | task_05 (MockSite contact form submission) | mock_site | PASS | 6 | 1407 | OK |
| offline_smoke | task_06 (MockSite FAQ scroll and extract code) | mock_site | PASS | 4 | 838 | OK |
| offline_smoke | task_07 (MockSite search by city) | mock_site | PASS | 3 | 874 | OK |
| offline_smoke | task_08 (MockSite multi-page post summary) | mock_site | PASS | 4 | 1123 | OK |
