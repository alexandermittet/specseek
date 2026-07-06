# Future work: deployment & file upload

Goal: make SpecSeek reachable at `specseek.admitted.dk`, with support for
uploading a custom `.xlsx`/`.csv` inventory instead of the bundled sample file.

## Constraint: Streamlit is its own backend

There is no "frontend-only" deployment of this app. Streamlit runs as a
persistent Python server (Tornado + WebSockets), and the search pipeline
(torch, sentence-transformers, BGE bi-encoder + cross-encoder) lives in that
process and needs ~1–2 GB RAM. Hosting therefore means "somewhere a long-lived
Python process can run" — not serverless.

**Vercel is ruled out** for this reason (removed `vercel.json`): serverless
functions can't hold a WebSocket-based app or keep models warm, and the
torch/transformers stack exceeds bundle limits. Deploying there would require
rewriting SpecSeek as a JS frontend + separate Python API.

**Marimo is not a shortcut either.** Its WASM/browser export can't run torch or
the cross-encoder, and `marimo run` is a persistent server with the same
hosting needs as Streamlit. A migration would buy a nicer reactivity model but
no deployment benefit.

## Hosting options

| Option | Cost | Custom domain | Effort | Notes |
|---|---|---|---|---|
| Streamlit Community Cloud | Free | ❌ (`*.streamlit.app` only) | Near zero | Deploys straight from GitHub; ~2.7 GB RAM limit fits the models. `specseek.admitted.dk` would have to redirect/iframe. |
| Hugging Face Spaces | Free tier (2 vCPU / 16 GB) | ❌ on free tier | Low | Streamlit template; model downloads cache well. |
| VPS (e.g. Hetzner ~€4/mo) + Docker | ~€4–6/mo | ✅ | Medium | Point DNS A record at the box, TLS via Caddy/Traefik. Full control. |
| Fly.io / Railway / Render | Free–low | ✅ | Low–medium | One Dockerfile. Free tiers suffer 30–60 s cold starts while models load; a small paid instance is realistic. |

**Recommendation:** if `specseek.admitted.dk` is a hard requirement, Dockerize
and run on a cheap VPS or Fly.io, with a DNS record pointing at it. If the
domain is negotiable, Streamlit Community Cloud is the zero-effort path.

## Interim: static precomputed demo (done)

`demo/` contains a server-less preview: `scripts/export_demo.py` runs the real
pipeline for three fixed queries and writes `demo/demo_data.json`, which
`demo/index.html` renders with a query dropdown. Being pure static files, this
*can* be hosted on Vercel (or any static host) at `specseek.admitted.dk` today.
Re-run the export script after changing inventory, models, or demo queries.

## File upload feature

Small, self-contained addition:

- `st.file_uploader(type=["xlsx", "csv"])` in `app.py`, feeding the uploaded
  buffer through the same enrichment as `src/data.py:load_inventory()`
  (`row_idx`, `search_text`).
- Uploaded files have no embedding cache, so embeddings are computed on the
  fly (~10–30 s per 1,000 rows on CPU). Show a spinner and cap file size.
- Uploads are session-only and vanish on restart/redeploy — acceptable (and
  arguably desirable) for a prototype: no persistence, no data-protection
  concerns for customer inventory files.

## Suggested order

1. Add the upload feature (works locally regardless of hosting choice).
2. Write a `Dockerfile` (pre-download models at build time to avoid cold-start
   downloads).
3. Pick a host, deploy, point `specseek.admitted.dk` at it.
