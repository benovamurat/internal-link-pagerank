"""Anchor-text portfolio analysis.

Two analyses are provided:

* :func:`anchor_diversity_score` - normalised entropy of the inbound
  anchor-text distribution per target page. A score near 1 means the
  page is linked to with many distinct anchors (healthy editorial
  linking); a score near 0 means a single anchor phrase dominates
  (likely an automated widget or over-optimised internal-link campaign).

* :func:`over_optimization_flags` - heuristic flagger that returns a
  table of pages whose anchor portfolio looks risky under the gradient
  the companion article describes: exact-match share too high, or one
  anchor phrase exceeding a configurable concentration threshold.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd


def _normalize_anchor(text: str) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _shannon_entropy(counts: Iterable[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    p = np.array([c / total for c in counts if c > 0], dtype=float)
    return float(-(p * np.log(p)).sum())


def anchor_diversity_score(links_df: pd.DataFrame) -> pd.DataFrame:
    """Per-target anchor diversity score, normalised to [0, 1].

    Computed as ``H / log(k_eff)`` where ``H`` is the Shannon entropy of
    the inbound anchor distribution and ``k_eff`` is the count of distinct
    anchors. A single-anchor portfolio yields 0; a uniform portfolio over
    k anchors yields 1.
    """
    if "anchor_text" not in links_df.columns or "target" not in links_df.columns:
        raise ValueError("links_df must contain 'target' and 'anchor_text' columns")
    df = links_df.copy()
    df["anchor_norm"] = df["anchor_text"].map(_normalize_anchor)

    rows = []
    for target, group in df.groupby("target"):
        counts = Counter(group["anchor_norm"])
        total = sum(counts.values())
        k_eff = len(counts)
        if k_eff <= 1 or total <= 1:
            diversity = 0.0
        else:
            h = _shannon_entropy(counts.values())
            diversity = h / math.log(k_eff)
        top_anchor, top_count = counts.most_common(1)[0] if counts else ("", 0)
        rows.append(
            {
                "target": target,
                "n_inbound": total,
                "distinct_anchors": k_eff,
                "diversity": diversity,
                "top_anchor": top_anchor,
                "top_anchor_share": top_count / total if total else 0.0,
            }
        )

    out = pd.DataFrame(rows)
    return out.sort_values("n_inbound", ascending=False).reset_index(drop=True)


def over_optimization_flags(
    links_df: pd.DataFrame,
    exact_match_keywords: dict[str, str] | None = None,
    exact_match_threshold: float = 0.45,
    concentration_threshold: float = 0.60,
    min_inbound: int = 5,
) -> pd.DataFrame:
    """Flag pages whose anchor portfolio looks over-optimised.

    Parameters
    ----------
    links_df : DataFrame
        Must contain ``target`` and ``anchor_text``.
    exact_match_keywords : dict, optional
        Mapping from target URL to its "money keyword". An inbound link is
        counted as exact-match if its normalised anchor equals the
        normalised keyword. Pages whose exact-match share exceeds
        ``exact_match_threshold`` are flagged.
    exact_match_threshold : float
        Threshold for the exact-match share above which a page is flagged.
        The article cites 0.45 as the band where ranking instability under
        algorithm updates becomes likely.
    concentration_threshold : float
        Threshold for the top-anchor share. A page whose single most
        common inbound anchor exceeds this share is flagged regardless of
        exact-match analysis.
    min_inbound : int
        Minimum inbound link count for a page to be considered. Pages
        with very few inbound links produce noisy concentration measures.
    """
    diversity = anchor_diversity_score(links_df)

    if exact_match_keywords:
        exact_normalised = {k: _normalize_anchor(v) for k, v in exact_match_keywords.items()}
        em_rows = []
        df = links_df.copy()
        df["anchor_norm"] = df["anchor_text"].map(_normalize_anchor)
        for target, group in df.groupby("target"):
            keyword = exact_normalised.get(target)
            if not keyword:
                em_rows.append({"target": target, "exact_match_share": np.nan})
                continue
            em_share = (group["anchor_norm"] == keyword).mean()
            em_rows.append({"target": target, "exact_match_share": float(em_share)})
        em_df = pd.DataFrame(em_rows)
        diversity = diversity.merge(em_df, on="target", how="left")
    else:
        diversity["exact_match_share"] = np.nan

    flags = []
    for _, row in diversity.iterrows():
        reasons: list[str] = []
        if row["n_inbound"] < min_inbound:
            flags.append({"target": row["target"], "flagged": False, "reasons": ""})
            continue
        if not np.isnan(row["exact_match_share"]) and row["exact_match_share"] >= exact_match_threshold:
            reasons.append(f"exact-match anchor share {row['exact_match_share']:.2f} >= {exact_match_threshold}")
        if row["top_anchor_share"] >= concentration_threshold:
            reasons.append(
                f"top anchor '{row['top_anchor']}' carries {row['top_anchor_share']:.2f} of inbound (>= {concentration_threshold})"
            )
        flags.append(
            {
                "target": row["target"],
                "flagged": len(reasons) > 0,
                "reasons": "; ".join(reasons),
            }
        )
    flags_df = pd.DataFrame(flags)
    return diversity.merge(flags_df, on="target")
