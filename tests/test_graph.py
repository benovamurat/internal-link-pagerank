"""Tests for graph construction."""

from __future__ import annotations

import pandas as pd
import pytest

from internal_link_pagerank.graph import (
    build_graph,
    click_depth,
    in_link_distribution,
    orphan_pages,
)


def _toy_pages():
    return pd.DataFrame(
        {
            "url": ["/", "/a", "/b", "/c", "/d"],
            "page_type": ["home", "hub", "leaf", "leaf", "leaf"],
        }
    )


def _toy_links():
    return pd.DataFrame(
        {
            "source": ["/", "/", "/a", "/a", "/b", "/c", "/c"],
            "target": ["/a", "/b", "/b", "/c", "/a", "/a", "/d"],
            "anchor_text": ["hub", "leaf", "leaf b", "leaf c", "hub", "hub", "leaf d"],
        }
    )


def test_node_count_matches_pages():
    g = build_graph(_toy_pages(), _toy_links())
    assert g.number_of_nodes() == 5


def test_edge_count_matches_links():
    g = build_graph(_toy_pages(), _toy_links())
    assert g.number_of_edges() == 7


def test_drops_unknown_target():
    pages = _toy_pages()
    links = pd.DataFrame(
        {
            "source": ["/"],
            "target": ["/does-not-exist"],
            "anchor_text": ["broken"],
        }
    )
    with pytest.warns(UserWarning):
        g = build_graph(pages, links)
    assert g.number_of_edges() == 0


def test_drops_self_loop():
    pages = _toy_pages()
    links = pd.DataFrame(
        {
            "source": ["/a"],
            "target": ["/a"],
            "anchor_text": ["self"],
        }
    )
    with pytest.warns(UserWarning):
        g = build_graph(pages, links)
    assert g.number_of_edges() == 0


def test_in_link_distribution_sorts_descending():
    g = build_graph(_toy_pages(), _toy_links())
    df = in_link_distribution(g)
    assert list(df["in_links"]) == sorted(df["in_links"], reverse=True)
    assert df.iloc[0]["url"] == "/a"
    assert df.iloc[0]["in_links"] == 3


def test_orphan_detection():
    pages = pd.DataFrame(
        {
            "url": ["/", "/a", "/orphan"],
            "page_type": ["home", "leaf", "leaf"],
        }
    )
    links = pd.DataFrame(
        {
            "source": ["/"],
            "target": ["/a"],
            "anchor_text": ["link"],
        }
    )
    g = build_graph(pages, links)
    orphans = orphan_pages(g)
    assert "/orphan" in orphans
    assert "/" in orphans
    assert "/a" not in orphans


def test_click_depth_from_home():
    g = build_graph(_toy_pages(), _toy_links())
    depths = click_depth(g, "/")
    assert depths["/"] == 0
    assert depths["/a"] == 1
    assert depths["/b"] == 1


def test_duplicate_url_raises():
    pages = pd.DataFrame(
        {
            "url": ["/", "/", "/a"],
            "page_type": ["home", "leaf", "leaf"],
        }
    )
    links = pd.DataFrame(
        {
            "source": ["/"],
            "target": ["/a"],
            "anchor_text": ["x"],
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        build_graph(pages, links)


def test_missing_required_columns():
    pages = pd.DataFrame({"url": ["/"]})
    links = pd.DataFrame({"source": ["/"], "target": ["/"]})
    with pytest.raises(ValueError, match="missing required columns"):
        build_graph(pages, links)
