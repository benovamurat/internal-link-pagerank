"""Link-sculpting recommender.

The sculptor identifies pages that are bleeding internal PageRank for
no commercial return: high outbound link count, high accumulated
in-rank, but low intrinsic value (zero or near-zero ``value_per_page``).
The recommendation is one of three actions, ranked by impact:

* **prune-outbound** - the page is accumulating equity but spending it on
  many outbound links; trim the outbound links to high-value targets and
  the page's equity stays where it has more leverage.
* **consolidate** - the page is a near-duplicate of another higher-value
  page; merging is the highest-leverage move.
* **noindex-or-remove** - the page has effectively no value and is
  consuming a meaningful share of internal PageRank that could route
  elsewhere; remove from the index or delete.

Note: the article explains why nofollow on internal links no longer
sculpts equity the way it once did (since Google's 2009 nofollow
handling change, nofollow does not redistribute the page's equity to
the remaining followed links; it just discards that share). The
sculptor therefore does not recommend nofollow as a sculpting action.
"""

from __future__ import annotations

import math
from typing import Mapping

import networkx as nx
import pandas as pd

from .pagerank import pagerank


def recommend_sculpts(
    graph: nx.DiGraph,
    value_per_page: Mapping[str, float],
    top_n: int = 20,
    alpha: float = 0.85,
) -> pd.DataFrame:
    """Return a ranked list of link-sculpting recommendations.

    The score combines the page's PageRank (how much equity it
    accumulates) with its value-per-page (how much that equity is worth
    where it is). Pages with high accumulated equity and low value get
    the highest sculpting scores: they are leaking equity that could be
    routed to higher-value pages.

    Parameters
    ----------
    graph : DiGraph
        The internal link graph.
    value_per_page : mapping
        URL -> commercial or strategic value of the page. Units are
        arbitrary (revenue, conversions per visit, weight). Pages
        missing from the mapping are assumed to have zero value.
    top_n : int
        Number of recommendations to return.
    alpha : float
        Damping factor for the PageRank computation.

    Returns
    -------
    DataFrame
        Columns: url, pagerank, value, out_links, sculpt_score, action.
        Sorted by sculpt_score descending.
    """
    pr = pagerank(graph, alpha=alpha)
    if not pr:
        return pd.DataFrame(columns=["url", "pagerank", "value", "out_links", "sculpt_score", "action"])

    pr_max = max(pr.values())
    values = {u: float(value_per_page.get(u, 0.0)) for u in graph.nodes}
    v_max = max(values.values()) if values else 1.0
    if v_max == 0:
        v_max = 1.0

    rows = []
    for u in graph.nodes:
        pr_norm = pr[u] / pr_max if pr_max > 0 else 0.0
        v_norm = values[u] / v_max
        wasted_equity = pr_norm * (1.0 - v_norm)
        sculpt_score = wasted_equity * (1.0 + math.log1p(graph.out_degree(u)))
        rows.append(
            {
                "url": u,
                "pagerank": pr[u],
                "value": values[u],
                "out_links": int(graph.out_degree(u)),
                "in_links": int(graph.in_degree(u)),
                "sculpt_score": sculpt_score,
            }
        )

    df = pd.DataFrame(rows).sort_values("sculpt_score", ascending=False).reset_index(drop=True)
    df = df.head(top_n).copy()

    actions = []
    for _, row in df.iterrows():
        if row["value"] == 0 and row["pagerank"] > pr_max * 0.005:
            actions.append("noindex-or-remove")
        elif row["out_links"] >= 20 and row["pagerank"] > pr_max * 0.01:
            actions.append("prune-outbound")
        elif row["value"] < v_max * 0.1 and row["in_links"] >= 5:
            actions.append("consolidate")
        else:
            actions.append("review")
    df["action"] = actions

    return df
