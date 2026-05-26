"""End-to-end internal-link audit.

:func:`internal_link_audit` runs the full pipeline and returns a single
dictionary with all the diagnostics the companion article describes:

* in-link distribution histogram (binned)
* per-page PageRank, personalized PageRank (seeded on commercial pages),
  and centrality scores
* anchor portfolio diversity and over-optimisation flags
* orphan page count and list
* click-depth distribution from the home page
* sculpting recommendations ranked by impact
* shape diagnosis (healthy asymmetric / hub-and-spoke / flat / silo /
  legacy) inferred from the in-link distribution shape

Designed to be called once at the end of a crawl, with the resulting
dict either printed in a CLI, dumped to JSON for dashboards, or
materialised into a report deck.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .anchor import anchor_diversity_score, over_optimization_flags
from .centrality import betweenness, closeness, eigenvector
from .graph import build_graph, click_depth, in_link_distribution, orphan_pages
from .pagerank import pagerank, personalized_pagerank
from .sculptor import recommend_sculpts


def _diagnose_shape(in_links: pd.Series) -> str:
    """Classify the in-link distribution into one of the shape patterns
    the companion article describes."""
    if len(in_links) == 0:
        return "empty"
    median = float(in_links.median())
    p90 = float(in_links.quantile(0.90))
    n_total = len(in_links)
    over_100 = float((in_links >= 100).mean())

    if over_100 < 0.005 and median < 1.5:
        return "legacy-blog"
    if over_100 < 0.01 and 12 <= median <= 20 and p90 < 30:
        return "flat-automated"
    if median <= 3 and 0.01 <= over_100 <= 0.04 and p90 >= 5:
        return "hub-and-spoke-matured"
    if median <= 4 and 0.03 <= over_100 <= 0.07 and p90 <= 12:
        return "disconnected-silos"
    if median >= 25 and p90 >= 60:
        return "over-linked"
    if 0.05 <= over_100 <= 0.18 and median >= 4:
        return "healthy-layered-hub"
    return "ambiguous"


def internal_link_audit(
    pages: pd.DataFrame,
    links: pd.DataFrame,
    commercial_seeds: Iterable[str] | None = None,
    value_per_page: Mapping[str, float] | None = None,
    exact_match_keywords: Mapping[str, str] | None = None,
    home_url: str | None = None,
    top_n_sculpt: int = 20,
) -> dict:
    """Run the full audit and return a dict of diagnostics.

    Parameters
    ----------
    pages, links : DataFrame
        Inputs to :func:`build_graph`.
    commercial_seeds : iterable of URLs, optional
        Seeds for the personalized PageRank computation. If omitted,
        the personalized result is skipped.
    value_per_page : mapping URL -> float, optional
        Per-page commercial or strategic value. Defaults to 1.0 for
        commercial seeds, 0.0 elsewhere.
    exact_match_keywords : mapping URL -> keyword, optional
        For anchor over-optimisation flagging.
    home_url : str, optional
        URL of the home page for click-depth computation. Defaults to
        the first row in ``pages``.
    top_n_sculpt : int
        Number of sculpting recommendations to return.
    """
    if home_url is None:
        home_url = pages["url"].iloc[0]

    graph = build_graph(pages, links)

    in_link_df = in_link_distribution(graph)
    shape = _diagnose_shape(in_link_df["in_links"])
    orphans = orphan_pages(graph)
    depths = click_depth(graph, home_url)
    depth_series = pd.Series(depths)

    pr = pagerank(graph, alpha=0.85)
    ppr = (
        personalized_pagerank(graph, list(commercial_seeds), alpha=0.85)
        if commercial_seeds
        else {}
    )

    n_nodes = graph.number_of_nodes()
    if n_nodes <= 600:
        bw = betweenness(graph)
    else:
        bw = betweenness(graph, k=min(120, n_nodes))
    cl = closeness(graph)
    try:
        ev = eigenvector(graph)
    except Exception:
        ev = {n: float("nan") for n in graph.nodes}

    anchor_diversity = anchor_diversity_score(links)
    anchor_flags = over_optimization_flags(links, exact_match_keywords=dict(exact_match_keywords or {}))

    if value_per_page is None:
        value_per_page = {u: (1.0 if commercial_seeds and u in set(commercial_seeds) else 0.0) for u in graph.nodes}
    sculpts = recommend_sculpts(graph, value_per_page, top_n=top_n_sculpt)

    in_link_bins = pd.cut(
        in_link_df["in_links"],
        bins=[-1, 0, 2, 5, 10, 20, 50, 100, 1_000_000],
        labels=["0", "1-2", "3-5", "6-10", "11-20", "21-50", "51-100", "100+"],
    )
    distribution_summary = (
        in_link_df.assign(bucket=in_link_bins)
        .groupby("bucket", observed=True)
        .size()
        .reindex(["0", "1-2", "3-5", "6-10", "11-20", "21-50", "51-100", "100+"], fill_value=0)
        .rename("count")
        .to_dict()
    )

    return {
        "n_pages": graph.number_of_nodes(),
        "n_links": graph.number_of_edges(),
        "home_url": home_url,
        "in_link_distribution_shape": shape,
        "in_link_distribution_buckets": distribution_summary,
        "median_in_links": float(in_link_df["in_links"].median()),
        "p90_in_links": float(in_link_df["in_links"].quantile(0.90)),
        "p99_in_links": float(in_link_df["in_links"].quantile(0.99)),
        "orphan_count": len(orphans),
        "orphan_share": len(orphans) / max(1, graph.number_of_nodes()),
        "orphan_pages_sample": orphans[:20],
        "median_click_depth": float(depth_series[depth_series >= 0].median()) if (depth_series >= 0).any() else float("nan"),
        "unreachable_pages": int((depth_series < 0).sum()),
        "max_click_depth": int(depth_series.max()),
        "pagerank": pr,
        "personalized_pagerank": ppr,
        "betweenness": bw,
        "closeness": cl,
        "eigenvector": ev,
        "anchor_diversity": anchor_diversity,
        "anchor_over_optimization_flags": anchor_flags,
        "sculpting_recommendations": sculpts,
    }
