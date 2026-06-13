"""Streamlit entrypoint for the SpecSeek search UI.

Loads the inventory and ML models (cached via @st.cache_data/@st.cache_resource),
renders sidebar hard-filter controls and funnel-size sliders, and runs
src.pipeline.search() to display ranked results.
"""

import io

import pandas as pd
import streamlit as st

from src import config
from src.data import load_inventory
from src.filters import detect_filter_columns, filter_label
from src.index import EmbeddingIndex
from src.rerank import CrossEncoderReranker
from src.pipeline import search
from src.feedback import record_feedback

st.set_page_config(page_title="SpecSeek", layout="wide")
st.title("SpecSeek — Datacenter Parts Search")
st.caption("Semantic + hard-spec search over the datacenter hardware inventory.")

@st.cache_data
def get_inventory():
    return load_inventory()

@st.cache_resource
def get_embedding_index():
    return EmbeddingIndex()

@st.cache_resource
def get_reranker():
    return CrossEncoderReranker()

@st.cache_resource
def get_embeddings(_index, _df):
    return _index.build_or_load(_df, config.SAMPLE_INVENTORY_PATH, config.CACHE_DIR)

df = get_inventory()
embedding_index = get_embedding_index()
reranker = get_reranker()
embeddings = get_embeddings(embedding_index, df)

# --- Sidebar: hard filters ---
st.sidebar.header("Hard Filters")
filters = {}

numeric_columns, categorical_columns = detect_filter_columns(df)

for col in numeric_columns:
    label = filter_label(col)
    min_col, max_col = st.sidebar.columns(2)
    min_val = min_col.number_input(f"Min {label}", min_value=0.0, value=0.0, key=f"{col}_min_input")
    max_val = max_col.number_input(f"Max {label}", min_value=0.0, value=0.0, key=f"{col}_max_input")
    if min_val > 0:
        filters[f"{col}_min"] = min_val
    if max_val > 0:
        filters[f"{col}_max"] = max_val

for col in categorical_columns:
    label = filter_label(col)
    options = sorted(df[col].dropna().unique())
    selection = st.sidebar.multiselect(label, options=options)
    if selection:
        filters[col] = selection

st.sidebar.header("Funnel Settings")
top_n = st.sidebar.slider("Stage 1 shortlist size", min_value=10, max_value=200, value=config.DEFAULT_TOP_N, step=10)
top_k = st.sidebar.slider("Final results (top K)", min_value=1, max_value=20, value=config.DEFAULT_TOP_K, step=1)

# --- Main area ---
query = st.text_input("Search query", placeholder="e.g. high-memory server for virtualization")

if st.button("Search", type="primary") or query:
    with st.spinner("Searching..."):
        results = search(df, embeddings, embedding_index, reranker, query, filters, top_n=top_n, top_k=top_k)
    st.write(f"**{len(results)}** result(s)")
    display_cols = [
        "rank", "name", "category", "vendor", "model_number",
        "ram_gb", "storage_tb", "cpu_cores", "form_factor",
        "price_usd", "power_watts", "in_stock",
        "stage1_score", "stage2_score", "match_explanation", "description",
    ]
    st.dataframe(results[display_cols], use_container_width=True, hide_index=True, column_config={"match_explanation": st.column_config.TextColumn("Why it matched", width="medium")})

    if len(results) > 0:
        export_cols = ["item_id"] + display_cols
        col1, col2 = st.columns(2)
        with col1:
            csv_data = results[export_cols].to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", data=csv_data, file_name="specseek_results.csv", mime="text/csv")
        with col2:
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                results[export_cols].to_excel(writer, sheet_name="Results", index=False)
            buffer.seek(0)
            st.download_button("Download Excel", data=buffer.getvalue(), file_name="specseek_results.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    if query.strip() and len(results) > 0:
        with st.expander("Rate these results"):
            for _, row in results.iterrows():
                cols = st.columns([4, 1])
                cols[0].write(f"#{row['rank']}: {row['name']}")
                feedback_key = f"feedback_{row['item_id']}_{row['rank']}"
                rating = cols[1].feedback("thumbs", key=feedback_key)
                state_key = f"feedback_state_{row['item_id']}_{row['rank']}"
                if rating is not None and st.session_state.get(state_key) != rating:
                    record_feedback(query, row["item_id"], int(row["rank"]), "up" if rating == 1 else "down")
                    st.session_state[state_key] = rating
