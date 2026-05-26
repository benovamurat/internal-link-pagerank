"""Graph construction from a pages table and a links table.

The library accepts two pandas DataFrames as the canonical input:

* ``pages_df`` with at least the columns ``url`` (str, unique) and ``page_type``
  (str, one of ``home``, ``hub``, ``leaf``, ``commercial``, ``tag``, ``other``).
  Additional columns (``word_count``, ``traffic``, ``value``) are carried
  through as node attributes and consumed by downstream modules.

* ``links_df`` with at least the columns ``source`` (str), ``target`` (str),
  and ``anchor_text`` (str). The optional ``position`` column (one of
  ``body``, ``nav``, ``footer``, ``sidebar``) is used by the Reasonable
  Surfer style click-probability weighting in the PageRank module.

The function deliberately keeps the schema small: anything richer is a node
or edge attribute, not a separate table.
"""

from __future__ import annotations

import warnings
from typing import Iterable

import networkx as nx
import pandas as pd


REQUIRED_PAGE_COLUMNS = {"url", "page_type"}
REQUIRED_LINK_COLUMNS = {"source", "target", "anchor_text"}
PAGE_TYPES = {"home", "hub", "leaf", "commercial", "tag", "other"}


def _validate_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {sorted(missing)}. "
            f"Got: {sorted(df.columns)}"
        )


def build_graph(pages_df: pd.DataFrame, links_df: pd.DataFrame) -> nx.DiGraph:
    """Build a directed networkx graph from pages and links tables.

    Parameters
    ----------
    pages_df : DataFrame
        Must contain at least ``url`` and ``page_type``. Extra columns are
        attached as node attributes.
    links_df : DataFrame
        Must contain at least ``source``, ``target``, ``anchor_text``.
        Extra columns are attached as edge attributes.

    Returns
    -------
    nx.DiGraph
        Directed graph with pages as nodes and internal links as edges.
        Self-loops and edges pointing at unknown URLs are dropped (with
        a warning) because they are non-actionable noise rather than
        signal in an internal-link analysis.
    """
    _validate_columns(pages_df, REQUIRED_PAGE_COLUMNS, "pages_df")
    _validate_columns(links_df, REQUIRED_LINK_COLUMNS, "links_df")

    if pages_df["url"].duplicated().any():
        dupes = pages_df.loc[pages_df["url"].duplicated(), "url"].tolist()
        raise ValueError(f"pages_df has duplicate urls: {dupes[:5]}")

    unknown_types = set(pages_df["page_type"]) - PAGE_TYPES
    if unknown_types:
        warnings.warn(
            f"pages_df contains page_type values outside the standard set: "
            f"{sorted(unknown_types)}. They will be carried through as-is."
        )

    g = nx.DiGraph()
    page_attrs = pages_df.set_index("url").to_dict(orient="index")
    for url, attrs in page_attrs.items():
        g.add_node(url, **attrs)

    valid_urls = set(g.nodes)
    edges_added = 0
    edges_dropped_unknown = 0
    edges_dropped_selfloop = 0

    for row in links_df.itertuples(index=False):
        src = getattr(row, "source")
        tgt = getattr(row, "target")
        if src == tgt:
            edges_dropped_selfloop += 1
            continue
        if src not in valid_urls or tgt not in valid_urls:
            edges_dropped_unknown += 1
            continue
        attrs = {k: getattr(row, k) for k in row._fields if k not in ("source", "target")}
        if g.has_edge(src, tgt):
            existing = g[src][tgt]
            existing["link_count"] = existing.get("link_count", 1) + 1
            anchors = existing.setdefault("anchor_texts", [existing.get("anchor_text", "")])
            anchors.append(attrs.get("anchor_text", ""))
        else:
            attrs.setdefault("link_count", 1)
            attrs.setdefault("anchor_texts", [attrs.get("anchor_text", "")])
            g.add_edge(src, tgt, **attrs)
        edges_added += 1

    if edges_dropped_unknown:
        warnings.warn(
            f"Dropped {edges_dropped_unknown} links pointing at urls not present "
            f"in pages_df. These are 404s or external links and are not part of "
            f"the internal link graph."
        )
    if edges_dropped_selfloop:
        warnings.warn(
            f"Dropped {edges_dropped_selfloop} self-loop edges (page linking to "
            f"itself). They do not contribute to internal PageRank."
        )

    return g


def in_link_distribution(graph: nx.DiGraph) -> pd.DataFrame:
    """Return the per-page in-degree as a sorted DataFrame, useful for the
    in-link histogram diagnostic described in the companion article."""
    rows = []
    for node in graph.nodes:
        rows.append(
            {
                "url": node,
                "page_type": graph.nodes[node].get("page_type", "other"),
                "in_links": graph.in_degree(node),
                "out_links": graph.out_degree(node),
            }
        )
    df = pd.DataFrame(rows).sort_values("in_links", ascending=False).reset_index(drop=True)
    return df


def orphan_pages(graph: nx.DiGraph) -> list[str]:
    """List pages with zero internal in-links. Orphans receive no signal
    from the architecture and are first-pass candidates for either
    reconnection or removal."""
    return [n for n in graph.nodes if graph.in_degree(n) == 0]


def click_depth(graph: nx.DiGraph, root: str) -> dict[str, int]:
    """Click depth (minimum hops) from a root URL to every other page.

    Pages unreachable from the root get a depth of -1.
    """
    if root not in graph:
        raise ValueError(f"root url not present in graph: {root}")
    lengths = nx.single_source_shortest_path_length(graph, root)
    depths = {n: lengths.get(n, -1) for n in graph.nodes}
    depths[root] = 0
    return depths
