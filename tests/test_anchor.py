"""Tests for the anchor portfolio analyser."""

from __future__ import annotations

import pandas as pd
import pytest

from internal_link_pagerank.anchor import anchor_diversity_score, over_optimization_flags


def _varied_links(target: str = "/target") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source": [f"/src{i}" for i in range(10)],
            "target": [target] * 10,
            "anchor_text": [
                "internal linking guide",
                "see this writeup",
                "internal linking",
                "the architecture writeup",
                "field notes on linking",
                "more here",
                "linking architecture explained",
                "the post",
                "see also",
                "context on the topic",
            ],
        }
    )


def _concentrated_links(target: str = "/target", anchor: str = "internal linking architecture") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source": [f"/src{i}" for i in range(10)],
            "target": [target] * 10,
            "anchor_text": [anchor] * 10,
        }
    )


def test_varied_anchors_yield_high_diversity():
    df = anchor_diversity_score(_varied_links())
    row = df.loc[df["target"] == "/target"].iloc[0]
    assert row["diversity"] > 0.85
    assert row["distinct_anchors"] >= 9


def test_concentrated_anchors_yield_zero_diversity():
    df = anchor_diversity_score(_concentrated_links())
    row = df.loc[df["target"] == "/target"].iloc[0]
    assert row["diversity"] == 0.0
    assert row["distinct_anchors"] == 1
    assert row["top_anchor_share"] == 1.0


def test_over_optimization_flagged_on_concentration():
    flags = over_optimization_flags(_concentrated_links())
    row = flags.loc[flags["target"] == "/target"].iloc[0]
    assert row["flagged"]
    assert "top anchor" in row["reasons"]


def test_over_optimization_flagged_on_exact_match_share():
    links = pd.DataFrame(
        {
            "source": [f"/src{i}" for i in range(10)],
            "target": ["/target"] * 10,
            "anchor_text": [
                "money keyword",
                "money keyword",
                "money keyword",
                "money keyword",
                "money keyword",
                "see this writeup",
                "context on the topic",
                "the article",
                "learn more",
                "details here",
            ],
        }
    )
    flags = over_optimization_flags(
        links,
        exact_match_keywords={"/target": "money keyword"},
        exact_match_threshold=0.40,
    )
    row = flags.loc[flags["target"] == "/target"].iloc[0]
    assert row["flagged"]
    assert "exact-match anchor share" in row["reasons"]


def test_varied_anchors_not_flagged():
    flags = over_optimization_flags(
        _varied_links(),
        exact_match_keywords={"/target": "internal linking architecture"},
    )
    row = flags.loc[flags["target"] == "/target"].iloc[0]
    assert not row["flagged"]


def test_low_inbound_count_not_flagged():
    links = pd.DataFrame(
        {
            "source": ["/a", "/b"],
            "target": ["/target", "/target"],
            "anchor_text": ["money keyword", "money keyword"],
        }
    )
    flags = over_optimization_flags(
        links,
        exact_match_keywords={"/target": "money keyword"},
        min_inbound=5,
    )
    row = flags.loc[flags["target"] == "/target"].iloc[0]
    assert not row["flagged"]
