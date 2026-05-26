"""Graph-centrality wrappers for the internal link graph.

Three centrality measures are exposed because they answer three different
operational questions:

* **Betweenness** - which pages sit on the shortest path between many other
  pages? Removing a high-betweenness page (a delete, a redirect, an
  accidental no-index) fragments the link graph more than removing a
  high-PageRank page.
* **Closeness** - which pages can reach (or be reached by) the rest of the
  site in few hops? A high-closeness leaf is well-connected; a low-closeness
  leaf is buried.
* **Eigenvector** - which pages are linked to by pages that are themselves
  well-linked? Conceptually similar to PageRank but without damping or
  dangling-page handling, useful as a sanity check.

The wrappers normalise output to dicts URL -> score, matching the
PageRank module's contract.
"""

from __future__ import annotations

import networkx as nx
import numpy as np


def betweenness(graph: nx.DiGraph, normalized: bool = True, k: int | None = None) -> dict[str, float]:
    """Betweenness centrality. On graphs larger than a few thousand nodes
    the exact computation is expensive; pass ``k`` to sample ``k`` source
    nodes instead of all of them for an approximation."""
    return nx.betweenness_centrality(graph, k=k, normalized=normalized)


def closeness(graph: nx.DiGraph, normalized: bool = True) -> dict[str, float]:
    """Closeness centrality. For a directed graph this is the closeness of
    a node based on its incoming shortest paths; pages near the root in a
    layered hub topology will dominate."""
    return nx.closeness_centrality(graph.reverse(copy=False) if normalized else graph)


def eigenvector(
    graph: nx.DiGraph,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> dict[str, float]:
    """Eigenvector centrality. Falls back to the dominant left-eigenvector
    of the adjacency matrix via numpy if NetworkX's power-iteration fails
    to converge on a degenerate graph."""
    try:
        return nx.eigenvector_centrality(graph, max_iter=max_iter, tol=tol)
    except (nx.PowerIterationFailedConvergence, nx.NetworkXError):
        nodes = list(graph.nodes)
        n = len(nodes)
        if n == 0:
            return {}
        idx = {u: i for i, u in enumerate(nodes)}
        a = np.zeros((n, n))
        for u, v in graph.edges:
            a[idx[v], idx[u]] = 1.0
        eigvals, eigvecs = np.linalg.eig(a.T)
        dominant = np.argmax(np.abs(eigvals))
        vec = np.real(eigvecs[:, dominant])
        vec = np.abs(vec)
        if vec.sum() > 0:
            vec = vec / np.linalg.norm(vec)
        return dict(zip(nodes, vec))
