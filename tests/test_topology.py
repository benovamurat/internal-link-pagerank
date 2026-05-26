"""Tests for the topology factories."""

from __future__ import annotations

import networkx as nx
import pytest

from internal_link_pagerank.graph import build_graph
from internal_link_pagerank.topology import (
    build_flat,
    build_hub_and_spoke,
    build_layered,
    build_silo,
)


def _urls(n: int) -> list[str]:
    return [f"/p/{i:04d}" if i > 0 else "/" for i in range(n)]


def test_hub_and_spoke_connected_undirected():
    pages, links = build_hub_and_spoke(_urls(60), n_pillars=5, seed=1)
    g = build_graph(pages, links)
    assert g.number_of_nodes() == 60
    assert nx.is_weakly_connected(g)


def test_silo_has_no_upward_link_from_spokes_to_pillar():
    pages, links = build_silo(_urls(50), n_pillars=4, seed=2)
    g = build_graph(pages, links)
    pillars = pages.loc[pages["page_type"] == "hub", "url"].tolist()
    leaves = pages.loc[pages["page_type"] == "leaf", "url"].tolist()
    for leaf in leaves:
        for pillar in pillars:
            assert not g.has_edge(leaf, pillar)


def test_flat_is_weakly_connected():
    pages, links = build_flat(_urls(80), avg_out_degree=10, seed=3)
    g = build_graph(pages, links)
    assert nx.is_weakly_connected(g)


def test_layered_has_multiple_hub_levels():
    pages, links = build_layered(_urls(120), n_l1=4, n_l2_per_l1=4, seed=4)
    g = build_graph(pages, links)
    n_hubs = (pages["page_type"] == "hub").sum()
    assert n_hubs == 4 + 16
    assert nx.is_weakly_connected(g)


def test_layered_has_cross_cluster_bridges():
    pages, links = build_layered(_urls(200), n_l1=4, n_l2_per_l1=4, bridge_fraction=0.4, seed=5)
    g = build_graph(pages, links)
    l1_hubs = pages.loc[pages["page_type"] == "hub", "url"].iloc[:4].tolist()
    bridges = 0
    for i, a in enumerate(l1_hubs):
        for b in l1_hubs[i + 1 :]:
            if g.has_edge(a, b):
                bridges += 1
    assert bridges > 0


def test_layered_raises_on_too_few_pages():
    with pytest.raises(ValueError, match="needs at least"):
        build_layered(_urls(10), n_l1=4, n_l2_per_l1=4)


def test_hub_and_spoke_raises_on_too_few_pages():
    with pytest.raises(ValueError, match="hub_and_spoke"):
        build_hub_and_spoke(_urls(5), n_pillars=10)
