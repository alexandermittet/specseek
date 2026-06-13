# SpecSeek Roadmap

## v1 (Shipped)

- Project scaffold with Python 3.12, uv dependency management, and pinned PyTorch compatibility for macOS x86_64.
- Sample inventory: 65 rows of synthetic datacenter hardware (Servers, CPUs, RAM, Storage, GPUs, NICs, Switches, PSUs) across major vendors.
- Hard-rule filtering: exact min/max thresholds on numeric specs (RAM, storage, CPU cores, price, power) and allow-lists for category, vendor, and form factor.
- 2-stage semantic pipeline: bi-encoder (`all-MiniLM-L6-v2`) for rough ranking + cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) for fine reranking.
- Streamlit UI with sidebar controls for hard filters and funnel-size sliders.
- Unit tests (`test_filters.py`, `test_pipeline.py`) via pytest.
- Documentation: README, ROADMAP, and .env.example.

## Backlog

1. **Dynamic hard-filter UI** — Auto-detect numeric and categorical columns from uploaded spreadsheets; eliminate hardcoded config and let users enable/disable filters on-the-fly.

2. **Stage 3: LLM reranker (Claude)** — Add a final rerank pass (Stage 2 shortlist → final top-10) using Claude via the Anthropic API; requires `ANTHROPIC_API_KEY` and expands the funnel to all → 100 → 50 → 10.

3. **Natural-language spec parsing** — Extract structured hard-filters (e.g., "16GB+ RAM", "under $5000") directly from the free-text query via an LLM, so engineers don't need the sidebar.

4. **Real inventory ingestion** — Schema-mapping config and tooling to ingest the company's actual spreadsheet with minimal manual column remapping.

5. **Index scaling** — Integrate FAISS or implement incremental re-indexing to efficiently handle larger catalogs (>100K items) without recomputing all embeddings.

6. **Result export** — Add download buttons to export ranked results as CSV or Excel with all spec columns included.

7. **Relevance feedback loop** — Thumbs up/down buttons on results; collect feedback to tune ranking weights over time.

8. **Shared deployment** — Host the Streamlit app internally (company server) or on Streamlit Cloud for the entire engineering team.

9. **Result explanations** — Highlight which specs and query terms drove each match (e.g., "matched '16GB RAM' in name and 'fast' in description").

10. **Tests & CI** — Expand pytest coverage (mocking, edge cases, larger test fixtures) and add a GitHub Actions workflow for automated test runs and linting.
