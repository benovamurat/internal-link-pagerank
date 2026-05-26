"""Tests for personalized PageRank."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from internal_link_pagerank.graph import build_graph
from internal_link_pagerank.pagerank import pagerank, personalized_pagerank


def _site():
    pages = pd.DataFrame(
        {
            "url": ["/", "/hub", "/commercial", "/leaf1", "/leaf2", "/leaf3"],
            "page_type": ["home", "hub", "commercial", "leaf", "leaf", "leaf"],
        }
    )
    rows = [
        {"source": "/", "target": "/hub", "anchor_text": "hub"},
        {"source": "/", "target": "/commercial", "anchor_text": "buy"},
        {"source": "/hub", "target": "/leaf1", "anchor_text": "l1"},
        {"source": "/hub", "target": "/leaf2", "anchor_text": "l2"},
        {"source": "/hub", "target": "/leaf3", "anchor_text": "l3"},
        {"source": "/leaf1", "target": "/hub", "anchor_text": "hub"},
        {"source": "/leaf2", "target": "/hub", "anchor_text": "hub"},
        {"source": "/leaf3", "target": "/hub", "anchor_text": "hub"},
        {"source": "/leaf1", "target": "/commercial", "anchor_text": "buy"},
    ]
    return build_graph(pages, pd.DataFrame(rows))


def test_personalized_sums_to_one():
    g = _site()
    ppr = personalized_pagerank(g, seeds=["/commercial"], alpha=0.85)
    assert math.isclose(sum(ppr.values()), 1.0, abs_tol=1e-6)


def test_seed_gets_higher_score_than_uniform_pagerank():
    g = _site()
    pr = pagerank(g, alpha=0.85)
    ppr = personalized_pagerank(g, seeds=["/commercial"], alpha=0.85)
    assert ppr["/commercial"] > pr["/commercial"]


def test_seed_dominates_personalized_distribution():
    g = _site()
    ppr = personalized_pagerank(g, seeds=["/commercial"], alpha=0.85)
    assert ppr["/commercial"] == max(ppr.values())


def test_weighted_seeds_accepted():
    g = _site()
    ppr = personalized_pagerank(
        g,
        seeds={"/commercial": 0.7, "/hub": 0.3},
        alpha=0.85,
    )
    assert math.isclose(sum(ppr.values()), 1.0, abs_tol=1e-6)


def test_unknown_seed_raises():
    g = _site()
    with pytest.raises(ValueError, match="none of the supplied seeds"):
        personalized_pagerank(g, seeds=["/does-not-exist"], alpha=0.85)
