"""Internal Link PageRank: graph-based analysis of internal-linking architecture.

A Python library for modeling a content site as a directed link graph,
computing PageRank and personalized PageRank, comparing topology choices
(hub-and-spoke, layered, flat, silo), scoring anchor-text portfolios,
and recommending link-sculpting moves.

Companion to:
    https://productphilosophy.com/articles/internal-linking-architecture-content-moats

Public API:
    build_graph, pagerank, personalized_pagerank,
    betweenness, closeness, eigenvector,
    build_hub_and_spoke, build_silo, build_flat, build_layered,
    anchor_diversity_score, over_optimization_flags,
    recommend_sculpts, internal_link_audit, generate_site
"""

from .graph import build_graph
from .pagerank import pagerank, personalized_pagerank
from .centrality import betweenness, closeness, eigenvector
from .topology import (
    build_hub_and_spoke,
    build_silo,
    build_flat,
    build_layered,
)
from .anchor import anchor_diversity_score, over_optimization_flags
from .sculptor import recommend_sculpts
from .audit import internal_link_audit
from .data import generate_site

__all__ = [
    "build_graph",
    "pagerank",
    "personalized_pagerank",
    "betweenness",
    "closeness",
    "eigenvector",
    "build_hub_and_spoke",
    "build_silo",
    "build_flat",
    "build_layered",
    "anchor_diversity_score",
    "over_optimization_flags",
    "recommend_sculpts",
    "internal_link_audit",
    "generate_site",
    "__version__",
]

__version__ = "0.1.0"
