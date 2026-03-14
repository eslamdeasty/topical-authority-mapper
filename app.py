"""
Topical Authority Mapper — Streamlit MVP
Discover topical clusters from article titles (local embeddings, no paid APIs).
Supports Arabic. Safe for up to 10k URLs via ANN + connected components.
"""

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from lib.ann import build_neighbor_graph
from lib.clustering import cluster_from_neighbors
from lib.embeddings import TfidfSvdProvider, _l2_normalize
from lib.export import export_csv, export_xlsx
from lib.insights import generate_insights
from lib.labeling import make_label, shared_tokens
from lib.normalize import normalize_title
from lib.refine import refine_clusters, get_preset, RefinedCluster

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
FIXTURES_DIR = ROOT / "fixtures"

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Topical Authority Mapper",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Pipeline
# -----------------------------------------------------------------------------
QUALITY_URL_CAP = 2500


def run_pipeline(
    items: List[Tuple[str, str]],
    embedding_mode: str,
    preset_name: str,
    top_k: int,
) -> Tuple[
    List[RefinedCluster],
    List[int],
    List[str],
    List[str],
    List[str],
    np.ndarray,
]:
    """items = [(url, title), ...]. Returns refined, unclustered_indices, cluster_labels, urls, titles_raw, embeddings."""
    urls = [x[0] for x in items]
    titles_raw = [x[1] for x in items]
    titles_norm = [normalize_title(t, arabic=True) for t in titles_raw]
    if not titles_norm:
        return [], [], [], urls, titles_raw, np.zeros((0, 256), dtype=np.float32)

    if embedding_mode == "QUALITY":
        try:
            from lib.embeddings import SentenceTransformerProvider
            provider = SentenceTransformerProvider()
            embeddings = provider.embed(titles_norm)
        except ImportError:
            st.warning("SentenceTransformers not installed; falling back to FAST.")
            provider = TfidfSvdProvider()
            embeddings = provider.embed(titles_norm)
    else:
        provider = TfidfSvdProvider()
        embeddings = provider.embed(titles_norm)
    embeddings = _l2_normalize(embeddings.astype(np.float32))

    edge_threshold, min_member_sim, strong_orphan, min_cluster_size = get_preset(preset_name)
    _, neighbor_lists = build_neighbor_graph(embeddings, top_k=top_k)
    components = cluster_from_neighbors(len(items), neighbor_lists, edge_threshold)
    refined, unclustered_indices = refine_clusters(
        embeddings, components, min_member_sim, strong_orphan, min_cluster_size
    )

    cluster_labels_list = []
    for rc in refined:
        indices = [m.index for m in rc.members]
        titles_in_cluster = [titles_norm[i] for i in indices]
        shared = shared_tokens(titles_in_cluster, min_share_ratio=0.3)
        label_str, _ = make_label(
            titles_norm, indices, embeddings, rc.centroid, shared
        )
        cluster_labels_list.append(label_str)
    return refined, unclustered_indices, cluster_labels_list, urls, titles_raw, embeddings


# -----------------------------------------------------------------------------
# Caching
# -----------------------------------------------------------------------------
@st.cache_data(ttl=3600)
def cached_sitemap_urls(sitemap_url: str, max_urls: int) -> List[str]:
    from lib.sitemap import fetch_urls_from_sitemap
    return fetch_urls_from_sitemap(sitemap_url, max_urls=max_urls)


@st.cache_data(ttl=3600)
def cached_extract_titles(urls: List[str], use_og: bool, concurrency: int) -> List[Tuple[str, str, str]]:
    from lib.extraction import extract_titles
    return extract_titles(urls, use_og_title=use_og, concurrency=concurrency)


@st.cache_resource
def cached_embedding_provider(mode: str):
    if mode == "QUALITY":
        try:
            from lib.embeddings import SentenceTransformerProvider
            return SentenceTransformerProvider()
        except ImportError:
            return TfidfSvdProvider()
    return TfidfSvdProvider()


# -----------------------------------------------------------------------------
# Demo mode
# -----------------------------------------------------------------------------
def load_fixture(name: str) -> list:
    path = FIXTURES_DIR / name
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_demo_mode(embedding_mode: str, preset_name: str, top_k: int):
    st.subheader("Demo mode")
    st.caption("Using bundled fixtures. No sitemap or network required.")
    english = load_fixture("english_titles.json")
    arabic = load_fixture("arabic_titles.json")
    if not english and not arabic:
        st.warning("No fixture files found in fixtures/.")
        return
    items = [(e["url"], e["title"]) for e in english] + [(a["url"], a["title"]) for a in arabic]
    with st.spinner("Clustering…"):
        refined, unclustered, cluster_labels, urls, titles, _ = run_pipeline(
            items, embedding_mode, preset_name, top_k
        )
    total = len(items)
    st.success(f"**{total}** titles → **{len(refined)}** clusters, **{len(unclustered)}** unclustered.")
    insights = generate_insights(refined, len(unclustered), total)
    with st.expander("Insights", expanded=True):
        for line in insights:
            st.write(line)
    st.markdown("#### Clusters")
    for i, rc in enumerate(refined):
        label = cluster_labels[i] if i < len(cluster_labels) else f"Cluster {rc.label}"
        with st.expander(f"{label} ({rc.size} members)"):
            rows = [(urls[m.index], titles[m.index], f"{m.similarity_to_centroid:.3f}") for m in rc.members]
            st.dataframe(pd.DataFrame(rows, columns=["URL", "Title", "Sim"]), use_container_width=True, hide_index=True)
    if unclustered:
        st.markdown("#### Unclustered")
        st.dataframe(
            pd.DataFrame([(urls[j], titles[j]) for j in unclustered], columns=["URL", "Title"]),
            use_container_width=True, hide_index=True,
        )
    st.markdown("---")
    st.markdown("#### Download")
    csv = export_csv(refined, unclustered, urls, titles, cluster_labels)
    st.download_button("Download CSV", csv, file_name="clusters.csv", mime="text/csv")
    xlsx = export_xlsx(refined, unclustered, urls, titles, cluster_labels)
    st.download_button("Download XLSX", xlsx, file_name="clusters.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# -----------------------------------------------------------------------------
# Live mode
# -----------------------------------------------------------------------------
def run_live_mode(sitemap_url: str, max_urls: int, use_og_title: bool, concurrency: int,
                  embedding_mode: str, preset_name: str, top_k: int):
    if not sitemap_url.strip():
        st.warning("Enter a sitemap URL.")
        return
    if embedding_mode == "QUALITY" and max_urls > QUALITY_URL_CAP:
        st.warning(f"QUALITY mode is capped at {QUALITY_URL_CAP} URLs. Consider lowering or use FAST.")
    progress = st.progress(0)
    progress.empty()
    progress = st.progress(0, text="Fetching sitemap…")
    urls = cached_sitemap_urls(sitemap_url.strip(), max_urls)
    if not urls:
        st.error("No URLs from sitemap.")
        return
    progress.progress(20, text="Extracting titles…")
    triples = cached_extract_titles(urls, use_og_title, concurrency)
    items = [(t[0], t[2] or t[1]) for t in triples]
    items = [(u, t) for u, t in items if t]
    if not items:
        st.error("No titles extracted.")
        return
    progress.progress(50, text="Embedding & clustering…")
    refined, unclustered, cluster_labels, url_list, title_list, _ = run_pipeline(
        items, embedding_mode, preset_name, top_k
    )
    progress.progress(100, text="Done.")
    progress.empty()
    total = len(items)
    st.success(f"**{total}** titles → **{len(refined)}** clusters, **{len(unclustered)}** unclustered.")
    insights = generate_insights(refined, len(unclustered), total)
    with st.expander("Insights", expanded=True):
        for line in insights:
            st.write(line)
    st.markdown("#### Clusters")
    for i, rc in enumerate(refined):
        label = cluster_labels[i] if i < len(cluster_labels) else f"Cluster {rc.label}"
        with st.expander(f"{label} ({rc.size} members)"):
            rows = [(url_list[m.index], title_list[m.index], f"{m.similarity_to_centroid:.3f}") for m in rc.members]
            st.dataframe(pd.DataFrame(rows, columns=["URL", "Title", "Sim"]), use_container_width=True, hide_index=True)
    if unclustered:
        st.markdown("#### Unclustered")
        st.dataframe(
            pd.DataFrame([(url_list[j], title_list[j]) for j in unclustered], columns=["URL", "Title"]),
            use_container_width=True, hide_index=True,
        )
    st.markdown("#### Download")
    csv = export_csv(refined, unclustered, url_list, title_list, cluster_labels)
    st.download_button("Download CSV", csv, file_name="clusters.csv", mime="text/csv")
    xlsx = export_xlsx(refined, unclustered, url_list, title_list, cluster_labels)
    st.download_button("Download XLSX", xlsx, file_name="clusters.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# -----------------------------------------------------------------------------
# Main UI
# -----------------------------------------------------------------------------
st.title("🗺️ Topical Authority Mapper")
st.markdown("Discover topical clusters from article titles using local embeddings and cosine similarity.")

with st.sidebar:
    st.header("Input")
    demo_mode = st.checkbox("Demo mode (use fixtures, no network)", value=True)
    if not demo_mode:
        st.subheader("Sitemap")
        sitemap_url = st.text_input("Sitemap URL", placeholder="https://example.com/sitemap.xml")
        max_urls = st.number_input("Max URLs", min_value=1, max_value=10000, value=500)
        use_og_title = st.checkbox("Prefer og:title", value=True)
        concurrency = st.number_input("Fetch concurrency", min_value=1, max_value=20, value=5)
    st.subheader("Clustering")
    embedding_mode = st.radio("Embedding mode", ["FAST (TF-IDF+SVD)", "QUALITY (SentenceTransformers)"], index=0)
    if "QUALITY" in embedding_mode:
        embedding_mode = "QUALITY"
    else:
        embedding_mode = "FAST"
    preset_name = st.selectbox(
        "Threshold preset",
        ["strict", "conservative", "balanced", "aggressive"],
        index=0,
        help="Strict = logical clusters, fewer mixed topics. Aggressive = more clusters, more unclustered.",
    )
    top_k = st.slider("Top-K neighbors", 10, 80, 50)

if demo_mode:
    run_demo_mode(embedding_mode, preset_name, top_k)
else:
    if st.button("Analyze"):
        run_live_mode(
            sitemap_url if not demo_mode else "",
            max_urls if not demo_mode else 500,
            use_og_title if not demo_mode else True,
            concurrency if not demo_mode else 5,
            embedding_mode, preset_name, top_k,
        )
    else:
        st.info("Enter a sitemap URL in the sidebar and click **Analyze** to run on a live sitemap.")
