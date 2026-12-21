# Autonomous Lead Enrichment Agent

Takes company domains, crawls their public site with a headless browser, cleans the content down to compact
markdown, and uses an LLM with a strict Pydantic schema to extract structured lead intelligence.

```
domain ─► Playwright (homepage) ─► link discovery (/about /team /contact /pricing …)
       ─► Playwright (subpages, parallel) ─► cleaner (strip scripts/CSS/SVG/nav → markdown)
       ─► LLM (forced tool call → CompanyIntel schema, validated, 1 retry) ─► grounding checks
       ─► [optional] Tavily LinkedIn lookup ─► output.json (+ tokens & cost per domain)
```

## Output per domain
`company_overview` (2 sentences) · `target_audience` · `contact_emails` · `team` (name, title, `linkedin_url`) ·
`confidence_score` (0–1), plus `status`, pages crawled (with HTTP status/errors), token usage and estimated cost.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env                                    # then add your API key
```
`.env` essentials (see `.env.example` for all options):

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `anthropic` (default) or `openai` (any OpenAI-compatible API: OpenAI, Groq, Together, Ollama) |
| `LLM_MODEL` | e.g. `claude-haiku-4-5`, `gpt-4o-mini`, `llama-3.3-70b-versatile` |
| `ANTHROPIC_API_KEY` / `LLM_API_KEY` + `LLM_BASE_URL` | credentials / endpoint |
| `TAVILY_API_KEY` | *optional bonus*: look up missing LinkedIn URLs via web search |
| `LLM_PRICE_INPUT_PER_MTOK`, `LLM_PRICE_OUTPUT_PER_MTOK` | *optional*: price override for models not in `cost.py` |

## Run
```bash
python -m lead_enrichment                      # the 3 assignment targets → output.json
python -m lead_enrichment postman.com supabase.com vapi.ai --out output.json
python -m lead_enrichment --domains-file domains.txt --max-pages 6 --concurrency 3
python -m lead_enrichment acme.com --headed -v   # watch the browser, verbose logs
pytest                                           # offline tests (LLM + sites mocked; one local-browser test)
```
A summary table (status, pages, tokens, cost, confidence) is printed and the full result is written to JSON.

## Design notes
- **Dynamic content**: Playwright Chromium, waits for `domcontentloaded` + best-effort `networkidle`, scrolls to trigger
  lazy loading; images/fonts/media are blocked for speed.
- **Subpage discovery**: scores homepage links by path keywords (about, team, leadership, contact, pricing…), prefers
  shallow paths, same-site only; falls back to conventional paths if the menu isn't in the DOM.
- **Token optimisation** (`cleaner.py`): drops script/style/svg/nav/forms/cookie banners, converts to markdown without
  link targets or images, de-duplicates repeated short lines, caps per-page and total context. Emails (incl. `mailto:`)
  and LinkedIn links are harvested from the raw HTML first and passed as compact hints.
- **Structured output** (`extractor.py`): Anthropic forced tool call with the Pydantic JSON schema (OpenAI-compatible
  path uses JSON mode); output is validated, and on failure the error is fed back for one retry.
- **Anti-hallucination** (`pipeline.postprocess`): emails must appear in the crawled content; LinkedIn URLs are kept only
  if they were present in the page HTML (or found by the search bonus with name matching); confidence is capped at 0.6
  when only the homepage was readable.
- **Resilience**: per-URL retries with backoff (timeouts, 429/5xx), no retry on 404, bot-block detection (403/429/503 and
  challenge-page markers), `www`/`http` fallbacks for the homepage, empty/duplicate/soft-404 pages skipped, and every domain
  wrapped so one failure never stops the batch (`status`: `ok` / `partial` / `failed`, with `errors`).
- **Cost tracking**: tokens and estimated USD per domain and in total (`cost.py`).

## Layout
```
lead_enrichment/  models.py  fetcher.py  cleaner.py  discovery.py  extractor.py  search.py  cost.py  pipeline.py  __main__.py
tests/            fixtures/  test_pipeline.py  test_browser.py
```

## Known limitations
- Sites with aggressive bot protection (Cloudflare challenge, etc.) are reported as `failed`/`partial`, not bypassed.
- Team pages rendered only after interaction (carousels, "load more") may yield partial leadership data.
- Prices in `cost.py` are estimates; verify against your provider.

