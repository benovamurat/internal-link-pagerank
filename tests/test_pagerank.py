"""Tests for PageRank."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from internal_link_pagerank.graph import build_graph
from internal_link_pagerank.pagerank import pagerank


def _two_pages():
    pages = pd.DataFrame(
        {
            "url": ["/a", "/b"],
            "page_type": ["leaf", "leaf"],
        }
    )
    links = pd.DataFrame(
        {
            "source": ["/a"],
            "target": ["/b"],
            "anchor_text": ["b"],
        }
    )
    return build_graph(pages, links)


def _star():
    pages = pd.DataFrame(
        {
            "url": ["/hub", "/s1", "/s2", "/s3", "/s4"],
            "page_type": ["hub", "leaf", "leaf", "leaf", "leaf"],
        }
    )
    spokes = ["/s1", "/s2", "/s3", "/s4"]
    rows = []
    for s in spokes:
        rows.append({"source": "/hub", "target": s, "anchor_text": s})
        rows.append({"source": s, "target": "/hub", "anchor_text": "hub"})
    links = pd.DataFrame(rows)
    return build_graph(pages, links)


def test_pagerank_sums_to_one():
    g = _star()
    pr = pagerank(g, alpha=0.85)
    assert math.isclose(sum(pr.values()), 1.0, abs_tol=1e-6)


def test_pagerank_hub_higher_than_spoke():
    g = _star()
    pr = pagerank(g, alpha=0.85)
    hub_pr = pr["/hub"]
    spoke_prs = [pr[u] for u in pr if u != "/hub"]
    assert all(hub_pr > s for s in spoke_prs)


def test_sink_gets_dampened_rank():
    """In a 2-page graph with /a -> /b (no return), /b is a sink. With
    damping, /b should accumulate more than /a (it gets all of /a's
    outbound mass plus its own teleport share), but only by the damping
    margin, not infinitely."""
    g = _two_pages()
    pr = pagerank(g, alpha=0.85)
    assert pr["/b"] > pr["/a"]
    assert pr["/b"] < 0.7


def test_position_weights_change_pagerank():
    pages = pd.DataFrame(
        {
            "url": ["/a", "/hub", "/footer-only", "/body-only"],
            "page_type": ["hub", "hub", "leaf", "leaf"],
        }
    )
    links = pd.DataFrame(
        {
            "source": ["/a", "/a"],
            "target": ["/footer-only", "/body-only"],
            "anchor_text": ["foot", "body"],
            "position": ["footer", "body"],
        }
    )
    g = build_graph(pages, links)
    pr_unweighted = pagerank(g, alpha=0.85, use_position_weights=False)
    pr_weighted = pagerank(g, alpha=0.85, use_position_weights=True)
    assert math.isclose(pr_unweighted["/footer-only"], pr_unweighted["/body-only"], rel_tol=0.05)
    assert pr_weighted["/body-only"] > pr_weighted["/footer-only"]


def test_alpha_out_of_range_raises():
    g = _star()
    with pytest.raises(ValueError):
        pagerank(g, alpha=1.2)
    with pytest.raises(ValueError):
        pagerank(g, alpha=0.0)


def test_empty_graph_returns_empty_dict():
    import networkx as nx

    pr = pagerank(nx.DiGraph(), alpha=0.85)
    assert pr == {}
