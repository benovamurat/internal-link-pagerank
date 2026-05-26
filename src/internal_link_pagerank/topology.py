"""Topology factories: hub-and-spoke, silo, flat, layered.

Each factory takes a list of page URLs and a configuration, and returns
``(pages_df, links_df)`` ready to be passed to :func:`build_graph`. The
factories exist so the topology comparison example can hold the page set
fixed and vary only the architecture, producing apples-to-apples
PageRank deltas.

The four topologies model the four shapes the companion article
discusses:

* **Hub and spoke** - one root + N pillars, each pillar linked
  bidirectionally to its spokes, no lateral links between spokes or
  between clusters.
* **Silo** - root + N pillars, each pillar linked to its spokes, but
  with downward-only links and no return path from spoke to pillar,
  producing the disconnected-silo failure mode.
* **Flat** - every page links to every other page in a small star, plus
  a uniform background of weak random links between leaves. This is the
  "automated linking widget dominates" pattern.
* **Layered** - root + L1 hubs + L2 hubs + leaves, with explicit
  cross-cluster bridges at each level. This is the architecture the
  article recommends for properties past two hundred pages.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd


def _empty_links() -> pd.DataFrame:
    return pd.DataFrame(columns=["source", "target", "anchor_text", "position"])


def _pages_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _links_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return _empty_links()
    return pd.DataFrame(rows)


def build_hub_and_spoke(
    pages: Sequence[str],
    n_pillars: int = 8,
    anchor_pool: Sequence[str] | None = None,
    seed: int | None = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One root, ``n_pillars`` pillar pages, the rest as spokes evenly
    distributed across pillars. Each spoke links to its pillar and the
    pillar links back to every spoke. No lateral spoke-to-spoke links.
    """
    if len(pages) < n_pillars + 2:
        raise ValueError("need at least n_pillars+2 pages to build hub_and_spoke")
    rng = np.random.default_rng(seed)
    anchor_pool = list(anchor_pool) if anchor_pool else ["learn more", "this guide", "see here"]

    root = pages[0]
    pillars = list(pages[1 : 1 + n_pillars])
    spokes = list(pages[1 + n_pillars :])

    page_rows: list[dict] = [{"url": root, "page_type": "home"}]
    page_rows += [{"url": p, "page_type": "hub"} for p in pillars]
    page_rows += [{"url": s, "page_type": "leaf"} for s in spokes]

    link_rows: list[dict] = []
    for p in pillars:
        link_rows.append({"source": root, "target": p, "anchor_text": "hub", "position": "nav"})
        link_rows.append({"source": p, "target": root, "anchor_text": "home", "position": "nav"})

    for i, s in enumerate(spokes):
        pillar = pillars[i % n_pillars]
        anchor = rng.choice(anchor_pool)
        link_rows.append({"source": pillar, "target": s, "anchor_text": anchor, "position": "body"})
        link_rows.append({"source": s, "target": pillar, "anchor_text": "back to hub", "position": "body"})

    return _pages_df(page_rows), _links_df(link_rows)


def build_silo(
    pages: Sequence[str],
    n_pillars: int = 8,
    anchor_pool: Sequence[str] | None = None,
    seed: int | None = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hub-and-spoke variant with downward-only edges (pillars link to
    spokes but spokes do not link back), producing the disconnected-silo
    failure mode where leaf equity drains into a void."""
    if len(pages) < n_pillars + 2:
        raise ValueError("need at least n_pillars+2 pages to build silo")
    rng = np.random.default_rng(seed)
    anchor_pool = list(anchor_pool) if anchor_pool else ["learn more", "this guide", "see here"]

    root = pages[0]
    pillars = list(pages[1 : 1 + n_pillars])
    spokes = list(pages[1 + n_pillars :])

    page_rows: list[dict] = [{"url": root, "page_type": "home"}]
    page_rows += [{"url": p, "page_type": "hub"} for p in pillars]
    page_rows += [{"url": s, "page_type": "leaf"} for s in spokes]

    link_rows: list[dict] = []
    for p in pillars:
        link_rows.append({"source": root, "target": p, "anchor_text": "hub", "position": "nav"})

    for i, s in enumerate(spokes):
        pillar = pillars[i % n_pillars]
        anchor = rng.choice(anchor_pool)
        link_rows.append({"source": pillar, "target": s, "anchor_text": anchor, "position": "body"})

    return _pages_df(page_rows), _links_df(link_rows)


def build_flat(
    pages: Sequence[str],
    avg_out_degree: int = 14,
    anchor_pool: Sequence[str] | None = None,
    seed: int | None = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A flat architecture: no pillars, no hierarchy. Every page emits
    ``avg_out_degree`` random outbound links to other pages. Simulates
    the automated "related articles" widget dominating the link graph
    while curated structure is absent."""
    rng = np.random.default_rng(seed)
    anchor_pool = list(anchor_pool) if anchor_pool else ["related", "more", "see also"]

    n = len(pages)
    if n < 3:
        raise ValueError("need at least 3 pages to build flat")

    page_rows = [{"url": p, "page_type": "leaf" if i > 0 else "home"} for i, p in enumerate(pages)]
    link_rows: list[dict] = []
    for src in pages:
        targets = rng.choice([t for t in pages if t != src], size=min(avg_out_degree, n - 1), replace=False)
        for tgt in targets:
            anchor = rng.choice(anchor_pool)
            link_rows.append({"source": src, "target": tgt, "anchor_text": anchor, "position": "sidebar"})

    return _pages_df(page_rows), _links_df(link_rows)


def build_layered(
    pages: Sequence[str],
    n_l1: int = 4,
    n_l2_per_l1: int = 4,
    bridge_fraction: float = 0.10,
    lateral_fraction: float = 0.08,
    anchor_pool: Sequence[str] | None = None,
    seed: int | None = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three-level layered hub topology.

    * 1 root home page.
    * ``n_l1`` L1 hubs, each linked bidirectionally from the root.
    * ``n_l2_per_l1`` L2 hubs under each L1 hub, with bidirectional links
      to their parent L1.
    * remaining pages are leaves, distributed evenly across the L2 hubs,
      each linked bidirectionally to its parent L2.

    Plus:

    * cross-cluster bridges at the L1 level (sibling L1 hubs link to each
      other with probability ``bridge_fraction``).
    * cross-cluster bridges at the L2 level (siblings of different L1
      parents link to each other with probability ``bridge_fraction``).
    * leaf-to-leaf lateral links (each leaf gets a contextual cross-link
      to a leaf in a different L2 cluster with probability
      ``lateral_fraction``).
    """
    rng = np.random.default_rng(seed)
    anchor_pool = list(anchor_pool) if anchor_pool else ["see this concept", "related", "in detail"]
    n_l2 = n_l1 * n_l2_per_l1
    needed = 1 + n_l1 + n_l2 + 1
    if len(pages) < needed:
        raise ValueError(f"layered topology needs at least {needed} pages; got {len(pages)}")

    root = pages[0]
    l1_hubs = list(pages[1 : 1 + n_l1])
    l2_hubs = list(pages[1 + n_l1 : 1 + n_l1 + n_l2])
    leaves = list(pages[1 + n_l1 + n_l2 :])

    page_rows = [{"url": root, "page_type": "home"}]
    page_rows += [{"url": p, "page_type": "hub"} for p in l1_hubs]
    page_rows += [{"url": p, "page_type": "hub"} for p in l2_hubs]
    page_rows += [{"url": p, "page_type": "leaf"} for p in leaves]

    link_rows: list[dict] = []
    for l1 in l1_hubs:
        link_rows.append({"source": root, "target": l1, "anchor_text": "topic", "position": "nav"})
        link_rows.append({"source": l1, "target": root, "anchor_text": "home", "position": "nav"})

    l1_of_l2 = {}
    for i, l2 in enumerate(l2_hubs):
        parent = l1_hubs[i // n_l2_per_l1]
        l1_of_l2[l2] = parent
        link_rows.append({"source": parent, "target": l2, "anchor_text": "sub-topic", "position": "body"})
        link_rows.append({"source": l2, "target": parent, "anchor_text": "parent topic", "position": "body"})

    l2_of_leaf = {}
    for i, leaf in enumerate(leaves):
        parent = l2_hubs[i % n_l2]
        l2_of_leaf[leaf] = parent
        anchor = rng.choice(anchor_pool)
        link_rows.append({"source": parent, "target": leaf, "anchor_text": anchor, "position": "body"})
        link_rows.append({"source": leaf, "target": parent, "anchor_text": "parent", "position": "body"})

    for i, a in enumerate(l1_hubs):
        for b in l1_hubs[i + 1 :]:
            if rng.random() < bridge_fraction:
                link_rows.append({"source": a, "target": b, "anchor_text": "related topic", "position": "body"})
                link_rows.append({"source": b, "target": a, "anchor_text": "related topic", "position": "body"})

    for i, a in enumerate(l2_hubs):
        for b in l2_hubs[i + 1 :]:
            if l1_of_l2[a] is l1_of_l2[b]:
                continue
            if rng.random() < bridge_fraction:
                link_rows.append({"source": a, "target": b, "anchor_text": "cross-cluster", "position": "body"})

    for leaf in leaves:
        parent_l2 = l2_of_leaf[leaf]
        candidates = [l for l in leaves if l2_of_leaf[l] is not parent_l2 and l != leaf]
        if not candidates:
            continue
        if rng.random() < lateral_fraction:
            target = rng.choice(candidates)
            anchor = rng.choice(anchor_pool)
            link_rows.append({"source": leaf, "target": target, "anchor_text": anchor, "position": "body"})

    return _pages_df(page_rows), _links_df(link_rows)
