"""Tests for the link-sculpting recommender."""

from __future__ import annotations

import pandas as pd
import pytest

from internal_link_pagerank.graph import build_graph
from internal_link_pagerank.sculptor import recommend_sculpts


def _toy():
    pages = pd.DataFrame(
        {
            "url": ["/", "/commercial", "/tag-junk", "/leaf1", "/leaf2", "/leaf3"],
            "page_type": ["home", "commercial", "tag", "leaf", "leaf", "leaf"],
        }
    )
    rows = [
        {"source": "/", "target": "/commercial", "anchor_text": "buy"},
        {"source": "/", "target": "/tag-junk", "anchor_text": "tag"},
        {"source": "/", "target": "/leaf1", "anchor_text": "l1"},
        {"source": "/leaf1", "target": "/tag-junk", "anchor_text": "tag"},
        {"source": "/leaf2", "target": "/tag-junk", "anchor_text": "tag"},
        {"source": "/leaf3", "target": "/tag-junk", "anchor_text": "tag"},
        {"source": "/tag-junk", "target": "/leaf1", "anchor_text": "l1"},
        {"source": "/tag-junk", "target": "/leaf2", "anchor_text": "l2"},
        {"source": "/tag-junk", "target": "/leaf3", "anchor_text": "l3"},
    ]
    return pages, pd.DataFrame(rows)


def test_recommend_sculpts_returns_dataframe_with_expected_columns():
    pages, links = _toy()
    g = build_graph(pages, links)
    value = {"/": 1.0, "/commercial": 1.0, "/tag-junk": 0.0, "/leaf1": 0.1, "/leaf2": 0.1, "/leaf3": 0.1}
    out = recommend_sculpts(g, value, top_n=5)
    assert isinstance(out, pd.DataFrame)
    for col in ["url", "pagerank", "value", "out_links", "sculpt_score", "action"]:
        assert col in out.columns


def test_recommend_sculpts_returns_ranked_list():
    pages, links = _toy()
    g = build_graph(pages, links)
    value = {"/": 1.0, "/commercial": 1.0, "/tag-junk": 0.0, "/leaf1": 0.1, "/leaf2": 0.1, "/leaf3": 0.1}
    out = recommend_sculpts(g, value, top_n=6)
    assert list(out["sculpt_score"]) == sorted(out["sculpt_score"], reverse=True)


def test_tag_junk_flagged_as_high_sculpt_candidate():
    pages, links = _toy()
    g = build_graph(pages, links)
    value = {"/": 1.0, "/commercial": 1.0, "/tag-junk": 0.0, "/leaf1": 0.1, "/leaf2": 0.1, "/leaf3": 0.1}
    out = recommend_sculpts(g, value, top_n=3)
    assert out.iloc[0]["url"] == "/tag-junk"
    assert out.iloc[0]["action"] in ("noindex-or-remove", "prune-outbound")


def test_high_value_page_does_not_get_remove_action():
    pages, links = _toy()
    g = build_graph(pages, links)
    value = {"/": 1.0, "/commercial": 1.0, "/tag-junk": 0.0, "/leaf1": 0.1, "/leaf2": 0.1, "/leaf3": 0.1}
    out = recommend_sculpts(g, value, top_n=10)
    commercial_row = out.loc[out["url"] == "/commercial"]
    if len(commercial_row) > 0:
        assert commercial_row.iloc[0]["action"] != "noindex-or-remove"


def test_empty_graph_returns_empty_dataframe():
    import networkx as nx

    out = recommend_sculpts(nx.DiGraph(), value_per_page={})
    assert len(out) == 0
