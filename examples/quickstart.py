"""Quickstart: synthesise a 500-page site, run the full audit, print
the headline diagnostics.

Run with::

    python examples/quickstart.py

No external data required.
"""

from __future__ import annotations

import pandas as pd

from internal_link_pagerank import (
    build_graph,
    generate_site,
    internal_link_audit,
    pagerank,
    personalized_pagerank,
)


def _top_n(d: dict, n: int = 10) -> list[tuple[str, float]]:
    return sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:n]


def main() -> None:
    pages, links = generate_site(n_pages=500, topology="hybrid", n_commercial=8, seed=42)
    print(f"Synthesised site: {len(pages):,} pages, {len(links):,} internal links")
    print(f"Page types: {pages['page_type'].value_counts().to_dict()}")
    print()

    commercial_seeds = pages.loc[pages["page_type"] == "commercial", "url"].tolist()
    value_per_page = dict(zip(pages["url"], pages["value"]))
    exact_match_keywords = dict(zip(pages["url"], pages["target_keyword"]))

    report = internal_link_audit(
        pages=pages,
        links=links,
        commercial_seeds=commercial_seeds,
        value_per_page=value_per_page,
        exact_match_keywords=exact_match_keywords,
    )

    print("=" * 72)
    print("INTERNAL LINK AUDIT SUMMARY")
    print("=" * 72)
    print(f"Pages              : {report['n_pages']:,}")
    print(f"Internal links     : {report['n_links']:,}")
    print(f"Distribution shape : {report['in_link_distribution_shape']}")
    print(f"In-link buckets    : {report['in_link_distribution_buckets']}")
    print(f"Median in-links    : {report['median_in_links']:.2f}")
    print(f"P90 in-links       : {report['p90_in_links']:.2f}")
    print(f"Orphan pages       : {report['orphan_count']:,} ({report['orphan_share']:.2%})")
    print(f"Median click depth : {report['median_click_depth']}")
    print(f"Max click depth    : {report['max_click_depth']}")
    print()

    print("-" * 72)
    print("TOP 10 PAGES BY PAGERANK")
    print("-" * 72)
    for url, score in _top_n(report["pagerank"], 10):
        print(f"  {score:.5f}  {url}")
    print()

    print("-" * 72)
    print("TOP 10 PAGES BY PERSONALIZED PAGERANK (commercial seeds)")
    print("-" * 72)
    for url, score in _top_n(report["personalized_pagerank"], 10):
        print(f"  {score:.5f}  {url}")
    print()

    print("-" * 72)
    print("TOP 10 PAGES BY BETWEENNESS CENTRALITY")
    print("-" * 72)
    for url, score in _top_n(report["betweenness"], 10):
        print(f"  {score:.5f}  {url}")
    print()

    print("-" * 72)
    print("LINK-SCULPTING RECOMMENDATIONS")
    print("-" * 72)
    rec = report["sculpting_recommendations"].head(10)
    with pd.option_context("display.max_colwidth", 80, "display.width", 180):
        print(rec.to_string(index=False))
    print()

    flagged = report["anchor_over_optimization_flags"]
    n_flagged = int(flagged["flagged"].sum())
    print(f"Anchor over-optimisation: {n_flagged} pages flagged out of {len(flagged)}")
    if n_flagged > 0:
        sample = flagged.loc[flagged["flagged"]].head(5)
        with pd.option_context("display.max_colwidth", 80, "display.width", 180):
            print(sample[["target", "n_inbound", "top_anchor", "top_anchor_share", "reasons"]].to_string(index=False))


if __name__ == "__main__":
    main()
