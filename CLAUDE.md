# CLAUDE.md

Guidance for Claude Code (and other agents) working in this repository.

## What this is

SpecSeek is a Streamlit prototype for searching a datacenter hardware inventory
(`data/sample_inventory.xlsx`) with free-text queries plus hard spec filters
(RAM, storage, CPU cores, price, power, category, vendor, form factor).

## Commands

```bash
uv sync                              # install/sync dependencies
uv run streamlit run app.py          # run the search UI (http://localhost:8501)
uv run pytest                        # run all tests
uv run pytest tests/test_filters.py  # fast tests, no ML models loaded
uv run ruff check .                  # lint
uv run python scripts/generate_sample_data.py  # regenerate sample inventory
```

`tests/test_filters.py` and `tests/test_explain.py` are pure pandas/string logic
and run instantly. `tests/test_pipeline.py` loads both ML models and is slow
(~30-60s including first-run model downloads).

## Architecture: the search funnel

`src/pipeline.py:search()` orchestrates three stages:

1. **Hard filters** (`src/filters.py`) — numeric min/max thresholds
   (`*_min`/`*_max` keys, NaN rows excluded) and categorical allow-lists,
   applied to the full inventory before any ranking.
2. **Stage 1: hybrid rough sort** (`src/index.py: EmbeddingIndex.rough_sort`) —
   combines two signals over the filtered set via Reciprocal Rank Fusion (RRF,
   `config.RRF_K = 60`):
   - **Semantic**: cosine similarity between the query embedding and cached
     row embeddings, using `BAAI/bge-small-en-v1.5`
     (`config.BIENCODER_MODEL`).
   - **Lexical**: BM25 (`rank_bm25.BM25Okapi`) over tokenized `search_text`,
     catching exact tokens (model numbers, vendor names) that embeddings can miss.
   Returns the top `top_n` (default `config.DEFAULT_TOP_N = 100`) with
   `stage1_semantic_score`, `stage1_bm25_score`, `stage1_score` columns.
3. **Stage 2: cross-encoder fine sort** (`src/rerank.py: CrossEncoderReranker`)
   — `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores `(query, search_text)`
   pairs for the Stage 1 shortlist. Returns the top `top_k` (default
   `config.DEFAULT_TOP_K = 10`) with `stage2_score`, `rank`, and
   `match_explanation` (from `src/explain.py`, keyword-overlap vs.
   semantic-only match).

If the query is empty, `search()` skips Stages 1-2 and returns the first
`top_k` filtered rows with NaN scores (used for filter-only browsing).

`src/data.py: load_inventory()` adds `row_idx` (stable positional index into
the embeddings array) and `search_text` (concatenation of
`config.SEARCH_TEXT_COLUMNS` plus formatted spec fields) to the raw inventory.

## Embedding cache

`EmbeddingIndex.build_or_load()` caches embeddings at
`data/.cache/embeddings_{model_slug}_{md5_of_xlsx}.npy`. The model name is
baked into the filename so switching `config.BIENCODER_MODEL` can never load
a stale cache from a different model. Delete `data/.cache/` to force a full
re-embed.

## Dependency pins — do not loosen without checking

`pyproject.toml` pins exist to avoid a real resolution conflict hit during
development (macOS x86_64 / Intel):

- `torch<2.3` — PyTorch 2.3+ dropped Intel macOS wheels.
- `sentence-transformers>=3.0,<4.0` and `transformers<4.50` — unbounded
  `sentence-transformers` resolves to a version requiring `transformers>=5`,
  which in turn requires `torch>=2.4`, conflicting with the pin above.
- `numpy>=1.26,<2.0` — torch 2.2.2 was built against numpy 1.x; numpy 2.x
  causes `RuntimeError: Numpy is not available`.

If you change any of `torch`/`sentence-transformers`/`transformers`/`numpy`,
re-run `uv sync` and then `uv run pytest` to confirm the stack still loads
the BGE and cross-encoder models successfully.

## pytest config

`[tool.pytest.ini_options] pythonpath = ["."]` in `pyproject.toml` is required
for `from src import ...` imports to resolve — without it pytest puts `tests/`
on `sys.path` instead of the project root.

## Static demo

`demo/` is a server-less preview deployed to Vercel (project `specseek`,
https://specseek.vercel.app, domain `specseek.admitted.dk`). The full Streamlit
app cannot run on Vercel. `PYTHONPATH=. uv run python scripts/export_demo.py`
regenerates `demo/demo_data.json` (precomputed results for three fixed queries);
`demo/index.html` renders them, sidebar controls are inert. Redeploy with
`vercel deploy --prod` from `demo/`. See `future_work.md` for hosting options.

## CI

`.github/workflows/ci.yml` runs on push to `main` and on PRs: `uv sync`,
`uv run ruff check .`, `uv run pytest`.

## Workflow conventions

- Work happens on `feature/*` branches, opened as PRs via `gh pr create` and
  merged via `gh pr merge --merge --delete-branch`.
- `ruff` line length is 120 (`[tool.ruff] line-length = 120`).
- The roadmap and backlog live in `ROADMAP.md`; open issues track backlog items.
