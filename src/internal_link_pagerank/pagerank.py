"""PageRank and personalized PageRank for an internal link graph.

Two implementations are provided:

* :func:`pagerank` - the classic power-iteration form, parameterised by a
  damping factor (Brin and Page used 0.85), returning a normalised
  probability distribution over the graph's nodes.
* :func:`personalized_pagerank` - the Haveliwala-style topic-sensitive
  variant where the random-walk restart is biased toward a set of seed
  pages instead of uniformly across the graph. In the internal-linking
  context, the seeds are typically the commercial or money pages whose
  ranking the operator wants to lift.

Both functions optionally weight outbound edges by a Reasonable Surfer
style click-probability proxy: links in the body of an article get more
weight than links in a sidebar, footer, or nav. The proxy is intentionally
crude (the real model is opaque), but it captures the qualitative
direction of the original 2010 patent.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import networkx as nx
import numpy as np


POSITION_WEIGHTS = {
    "body": 1.00,
    "nav": 0.55,
    "footer": 0.25,
    "sidebar": 0.40,
}


def _edge_weight(graph: nx.DiGraph, u: str, v: str, use_position_weights: bool) -> float:
    data = graph[u][v]
    weight = float(data.get("link_count", 1))
    if use_position_weights:
        position = data.get("position", "body")
        weight *= POSITION_WEIGHTS.get(position, 1.00)
    return weight


def _stochastic_matrix(
    graph: nx.DiGraph,
    use_position_weights: bool,
) -> tuple[np.ndarray, list[str]]:
    """Build the column-stochastic transition matrix M for the link graph."""
    nodes = list(graph.nodes)
    n = len(nodes)
    if n == 0:
        return np.zeros((0, 0)), []
    idx = {u: i for i, u in enumerate(nodes)}
    m = np.zeros((n, n), dtype=float)
    for u in nodes:
        weights = np.array(
            [_edge_weight(graph, u, v, use_position_weights) for v in graph.successors(u)]
        )
        if weights.size == 0:
            continue
        weights = weights / weights.sum()
        for w, v in zip(weights, graph.successors(u)):
            m[idx[v], idx[u]] = w
    return m, nodes


def pagerank(
    graph: nx.DiGraph,
    alpha: float = 0.85,
    max_iter: int = 200,
    tol: float = 1e-9,
    use_position_weights: bool = False,
) -> dict[str, float]:
    """Compute the PageRank vector over a directed graph via power iteration.

    Implements::

        pr = alpha * M @ pr + alpha * (1 / n) * dangling_mass + (1 - alpha) * (1 / n)

    where ``M`` is the column-stochastic transition matrix and the dangling
    correction handles sink pages (pages with no outbound links) by
    redistributing their mass uniformly. The (1 - alpha) restart term is
    the random teleport that prevents rank sinks.

    Parameters
    ----------
    graph : DiGraph
        The internal link graph.
    alpha : float
        Damping factor. Brin and Page's original recommendation is 0.85.
        Lower values increase teleport mass (more uniform); higher values
        increase trust in the link graph (less uniform).
    max_iter : int
        Maximum power-iteration steps. Default 200.
    tol : float
        L1-convergence tolerance.
    use_position_weights : bool
        If True, weight outbound edges by their position (Reasonable Surfer
        style: body > sidebar > nav > footer).

    Returns
    -------
    dict[str, float]
        Mapping from URL to PageRank score; the values sum to 1.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")
    m, nodes = _stochastic_matrix(graph, use_position_weights)
    n = len(nodes)
    if n == 0:
        return {}
    pr = np.full(n, 1.0 / n)
    teleport = np.full(n, 1.0 / n)
    dangling_mask = np.array([graph.out_degree(u) == 0 for u in nodes], dtype=bool)

    for _ in range(max_iter):
        dangling_mass = pr[dangling_mask].sum()
        pr_next = (
            alpha * (m @ pr)
            + alpha * dangling_mass * teleport
            + (1.0 - alpha) * teleport
        )
        delta = np.abs(pr_next - pr).sum()
        pr = pr_next
        if delta < tol:
            break

    pr = pr / pr.sum()
    return dict(zip(nodes, pr))


def personalized_pagerank(
    graph: nx.DiGraph,
    seeds: Iterable[str] | Mapping[str, float],
    alpha: float = 0.85,
    max_iter: int = 200,
    tol: float = 1e-9,
    use_position_weights: bool = False,
) -> dict[str, float]:
    """Personalized (topic-sensitive) PageRank biased toward ``seeds``.

    The random-walk restart probability is concentrated on the seed set
    (uniformly if seeds is an iterable, by the provided weights if seeds
    is a mapping). The result is a stationary distribution whose mass
    concentrates near the seeds: pages that are well-connected to the
    seeds via inbound paths get the most equity.

    In the internal-linking context, this is the right calculation for
    "how does my architecture flow equity to the commercial pages?". Seed
    the commercial URLs, run the calculation, sort the rest of the site
    by score: the high-scoring non-seed pages are the ones doing the
    most work for the commercial pages, the low-scoring pages are the
    ones contributing nothing.

    Parameters
    ----------
    graph : DiGraph
        The internal link graph.
    seeds : iterable or mapping
        Either an iterable of URLs (uniform weights) or a mapping
        URL -> weight (will be normalised internally).
    alpha, max_iter, tol, use_position_weights
        Same as :func:`pagerank`.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")
    m, nodes = _stochastic_matrix(graph, use_position_weights)
    n = len(nodes)
    if n == 0:
        return {}
    idx = {u: i for i, u in enumerate(nodes)}

    teleport = np.zeros(n)
    if isinstance(seeds, Mapping):
        for url, w in seeds.items():
            if url in idx:
                teleport[idx[url]] = float(w)
    else:
        for url in seeds:
            if url in idx:
                teleport[idx[url]] = 1.0
    total = teleport.sum()
    if total <= 0:
        raise ValueError("none of the supplied seeds were present in the graph")
    teleport = teleport / total

    pr = teleport.copy()
    dangling_mask = np.array([graph.out_degree(u) == 0 for u in nodes], dtype=bool)

    for _ in range(max_iter):
        dangling_mass = pr[dangling_mask].sum()
        pr_next = (
            alpha * (m @ pr)
            + alpha * dangling_mass * teleport
            + (1.0 - alpha) * teleport
        )
        delta = np.abs(pr_next - pr).sum()
        pr = pr_next
        if delta < tol:
            break

    pr = pr / pr.sum()
    return dict(zip(nodes, pr))
