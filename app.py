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
from src.index import EmbeddingIndex
from src.rerank import CrossEncoderReranker
from src.pipeline import search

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

# Numeric "at least" filters
ram_min = st.sidebar.number_input("Min RAM (GB)", min_value=0.0, value=0.0)
if ram_min > 0:
    filters["ram_gb_min"] = ram_min

storage_min = st.sidebar.number_input("Min Storage (TB)", min_value=0.0, value=0.0)
if storage_min > 0:
    filters["storage_tb_min"] = storage_min

cpu_min = st.sidebar.number_input("Min CPU Cores", min_value=0.0, value=0.0)
if cpu_min > 0:
    filters["cpu_cores_min"] = cpu_min

# Numeric "at most" filters
price_max = st.sidebar.number_input("Max Price (USD)", min_value=0.0, value=0.0)
if price_max > 0:
    filters["price_usd_max"] = price_max

power_max = st.sidebar.number_input("Max Power (W)", min_value=0.0, value=0.0)
if power_max > 0:
    filters["power_watts_max"] = power_max

# Categorical filters
category_options = sorted(df["category"].dropna().unique())
category_selection = st.sidebar.multiselect("Category", options=category_options)
if category_selection:
    filters["category"] = category_selection

vendor_options = sorted(df["vendor"].dropna().unique())
vendor_selection = st.sidebar.multiselect("Vendor", options=vendor_options)
if vendor_selection:
    filters["vendor"] = vendor_selection

form_factor_options = sorted(df["form_factor"].dropna().unique())
form_factor_selection = st.sidebar.multiselect("Form Factor", options=form_factor_options)
if form_factor_selection:
    filters["form_factor"] = form_factor_selection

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
