"""Synthetic site generator for testing and quickstarts.

:func:`generate_site` produces a (pages_df, links_df) pair simulating a
realistic content property: a home page, a small number of commercial
pages, a layer of hubs, and a long tail of editorial leaves. The site
is generated with controllable topology and stochastic noise so it
behaves like a real crawl, not a clean star.

Five topology options are supported, mirroring the topology factories:

* ``hybrid`` (default) - a layered hub topology with cross-cluster
  bridges and a small fraction of editorial cross-links between
  unrelated leaves. Most realistic.
* ``hub_and_spoke``
* ``silo``
* ``flat``
* ``layered`` - alias for ``hybrid`` without the editorial noise.

Each page has a synthetic ``value`` attribute (high on commercial,
moderate on hubs, low on leaves) and a synthetic ``traffic`` attribute.
Anchor texts are drawn from a position-aware pool so the anchor module
gets a non-trivial portfolio to score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .topology import (
    build_flat,
    build_hub_and_spoke,
    build_layered,
    build_silo,
)


_BRAND_TOKENS = ["the guide", "this article", "our writeup", "the writeup", "the post"]
_GENERIC_TOKENS = ["learn more", "see this", "details here", "read on", "context"]
_DESCRIPTIVE_TOKENS = [
    "how it works in practice",
    "the operating mechanics",
    "what we observed",
    "the reasoning behind it",
    "field notes on the topic",
]


def _topic_words(n: int, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    nouns = [
        "pricing", "onboarding", "retention", "acquisition", "growth",
        "analytics", "experimentation", "search", "ranking", "content",
        "strategy", "architecture", "metrics", "models", "forecasting",
        "segmentation", "pipelines", "campaigns", "channels", "attribution",
    ]
    qualifiers = [
        "b2b", "enterprise", "self-serve", "freemium", "saas",
        "marketplace", "subscription", "consumer", "platform", "vertical",
    ]
    out = []
    while len(out) < n:
        noun = rng.choice(nouns)
        qual = rng.choice(qualifiers)
        out.append(f"{qual}-{noun}")
    return out[:n]


def _build_urls(n_pages: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    base = "https://example.com"
    urls = [base + "/"]
    for i in range(1, n_pages):
        topic_seed = int(rng.integers(0, 10_000))
        slug = _topic_words(1, seed=topic_seed)[0]
        urls.append(f"{base}/articles/{slug}-{i:04d}")
    return urls


def _assign_commercial(pages_df: pd.DataFrame, n_commercial: int, seed: int) -> list[str]:
    """Pick commercial pages from the leaf layer so that the comparison
    across topologies is fair (commercial pages start as deep leaves in
    every topology rather than as pillars in some).

    Falls back to non-home pages if a topology has no explicit leaves
    (for example the ``flat`` factory, which marks everything as leaf).
    """
    leaf_urls = pages_df.loc[pages_df["page_type"] == "leaf", "url"].tolist()
    if len(leaf_urls) < n_commercial:
        leaf_urls = pages_df.loc[pages_df["page_type"] != "home", "url"].tolist()
    rng = np.random.default_rng(seed + 91)
    indices = rng.choice(len(leaf_urls), size=min(n_commercial, len(leaf_urls)), replace=False)
    return [leaf_urls[int(i)] for i in indices]


def _anchor_pool_for_target(target_keyword: str, rng: np.random.Generator) -> list[str]:
    exact = [target_keyword] * 2
    partial = [
        f"{target_keyword} explained",
        f"{target_keyword} guide",
        f"working notes on {target_keyword}",
    ]
    branded = list(rng.choice(_BRAND_TOKENS, size=3, replace=True))
    generic = list(rng.choice(_GENERIC_TOKENS, size=3, replace=True))
    descriptive = list(rng.choice(_DESCRIPTIVE_TOKENS, size=2, replace=True))
    return exact + partial + branded + generic + descriptive


def generate_site(
    n_pages: int = 500,
    topology: str = "hybrid",
    n_commercial: int = 8,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a synthetic site with a chosen topology.

    Parameters
    ----------
    n_pages : int
        Total number of pages including the home page.
    topology : str
        One of ``hybrid``, ``hub_and_spoke``, ``silo``, ``flat``, ``layered``.
    n_commercial : int
        Number of commercial pages (high value-per-page, seeded for the
        personalized PageRank computation). Mapped onto the first
        ``n_commercial`` non-home pages.
    seed : int
        RNG seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    urls = _build_urls(n_pages, seed)

    if topology in ("hybrid", "layered"):
        n_l1 = max(4, n_pages // 80)
        n_l2_per_l1 = max(3, n_pages // (n_l1 * 12))
        pages_df, links_df = build_layered(
            urls,
            n_l1=n_l1,
            n_l2_per_l1=n_l2_per_l1,
            bridge_fraction=0.12 if topology == "hybrid" else 0.08,
            lateral_fraction=0.10 if topology == "hybrid" else 0.05,
            seed=seed,
        )
    elif topology == "hub_and_spoke":
        n_pillars = max(4, n_pages // 60)
        pages_df, links_df = build_hub_and_spoke(urls, n_pillars=n_pillars, seed=seed)
    elif topology == "silo":
        n_pillars = max(4, n_pages // 60)
        pages_df, links_df = build_silo(urls, n_pillars=n_pillars, seed=seed)
    elif topology == "flat":
        pages_df, links_df = build_flat(urls, avg_out_degree=14, seed=seed)
    else:
        raise ValueError(
            f"unknown topology '{topology}'; must be one of "
            f"hybrid, hub_and_spoke, silo, flat, layered"
        )

    commercial = _assign_commercial(pages_df, n_commercial, seed)
    page_type_map = dict(zip(pages_df["url"], pages_df["page_type"]))
    for c in commercial:
        page_type_map[c] = "commercial"
    pages_df["page_type"] = pages_df["url"].map(page_type_map)

    rng_value = np.random.default_rng(seed + 7)
    values = []
    traffic = []
    word_counts = []
    for url in pages_df["url"]:
        t = pages_df.loc[pages_df["url"] == url, "page_type"].iloc[0]
        if t == "commercial":
            values.append(float(rng_value.uniform(0.85, 1.0)))
            traffic.append(int(rng_value.integers(1_200, 8_400)))
            word_counts.append(int(rng_value.integers(1_400, 3_200)))
        elif t == "hub":
            values.append(float(rng_value.uniform(0.20, 0.45)))
            traffic.append(int(rng_value.integers(800, 6_200)))
            word_counts.append(int(rng_value.integers(1_800, 4_500)))
        elif t == "home":
            values.append(float(rng_value.uniform(0.40, 0.60)))
            traffic.append(int(rng_value.integers(2_400, 12_000)))
            word_counts.append(int(rng_value.integers(600, 1_400)))
        else:
            values.append(float(rng_value.uniform(0.02, 0.18)))
            traffic.append(int(rng_value.integers(40, 1_400)))
            word_counts.append(int(rng_value.integers(900, 4_200)))
    pages_df["value"] = values
    pages_df["traffic"] = traffic
    pages_df["word_count"] = word_counts

    target_keywords = {}
    for url in pages_df["url"]:
        slug = url.split("/")[-1].rsplit("-", 1)[0].replace("-", " ") if "/" in url and url != urls[0] else ""
        if slug:
            target_keywords[url] = slug
        else:
            target_keywords[url] = "home"
    pages_df["target_keyword"] = pages_df["url"].map(target_keywords)

    new_anchors = []
    new_positions = []
    rng_anchor = np.random.default_rng(seed + 13)
    for row in links_df.itertuples(index=False):
        target = getattr(row, "target")
        keyword = target_keywords.get(target, "")
        if keyword:
            pool = _anchor_pool_for_target(keyword, rng_anchor)
            new_anchors.append(str(rng_anchor.choice(pool)))
        else:
            new_anchors.append(getattr(row, "anchor_text"))
        existing_position = getattr(row, "position", "body")
        if rng_anchor.random() < 0.85:
            new_positions.append(existing_position)
        else:
            new_positions.append(str(rng_anchor.choice(["body", "body", "sidebar", "footer", "nav"])))
    links_df = links_df.copy()
    links_df["anchor_text"] = new_anchors
    links_df["position"] = new_positions

    return pages_df.reset_index(drop=True), links_df.reset_index(drop=True)
