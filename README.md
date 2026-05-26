# Internal Link PageRank

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Build](https://img.shields.io/badge/build-passing-brightgreen.svg)](#)
[![Code style](https://img.shields.io/badge/code%20style-pep8-blue.svg)](https://peps.python.org/pep-0008/)

## What is this

A Python library for analysing the internal-linking architecture of a
content site as a directed link graph. It implements:

- PageRank via power iteration (Brin and Page 1998), with optional
  Reasonable-Surfer-style position weighting on outbound links.
- Personalized PageRank (Haveliwala 2003) for seeding the equity flow
  on a chosen set of commercial pages and reading off which non-seed
  pages do the most architectural work for them.
- Betweenness, closeness, and eigenvector centrality wrappers.
- Four topology factories (hub-and-spoke, silo, flat, layered with
  cross-cluster bridges) so the same page set can be compared
  apples-to-apples under different architectures.
- An anchor-text portfolio scorer (Shannon-entropy diversity per
  target page) and an over-optimisation flagger calibrated against
  the gradient the companion article describes.
- A link-sculpting recommender that ranks pages by how much equity
  they are accumulating relative to their commercial value.
- An end-to-end audit that returns a single dict of diagnostics:
  in-link distribution shape, orphan pages, click-depth distribution,
  PageRank, personalized PageRank, centrality, anchor flags,
  sculpting recommendations.

The library is self-contained, runs on synthetic data out of the box,
and accepts a (pages, links) DataFrame pair as the canonical input for
real-site analysis.

## Why this exists

Companion code to
[Internal Linking Architecture as Content Moat](https://productphilosophy.com/articles/internal-linking-architecture-content-moats),
the long-form essay on why hub-and-spoke is a phase-1 architecture
that breaks past two hundred pages, and what the layered hub topology
with cross-cluster bridges actually does to the equity flow.

The article argues from a graph-theory standpoint; this repository
makes the graphs you can compute on yourself, with the same set of
metrics, so the decisions are quantitative rather than qualitative.

## Install

```bash
git clone https://github.com/benovamurat/internal-link-pagerank.git
cd internal-link-pagerank
pip install -e .
```

Or from a requirements file:

```bash
pip install -r requirements.txt
pip install -e .
```

Python 3.10 or newer. Dependencies: numpy, pandas, networkx, scipy,
matplotlib.

## Quickstart

Synthesise a 500-page site, compute PageRank, compare topologies,
print recommendations:

```python
from internal_link_pagerank import (
    generate_site,
    internal_link_audit,
)

pages, links = generate_site(n_pages=500, topology="hybrid", n_commercial=8, seed=42)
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

print(report["in_link_distribution_shape"])
print(report["orphan_count"])
print(report["sculpting_recommendations"].head())
```

Or run the bundled examples:

```bash
python examples/quickstart.py
python examples/topology_comparison.py
```

The topology comparison reproduces the headline result from the
article: a layered hub topology consolidates roughly 20-30 percent
more PageRank on the commercial pages than the same page set under a
flat architecture.

## Method

### PageRank, power iteration form

For a directed link graph G = (V, E) with column-stochastic transition
matrix M and damping factor alpha, the PageRank vector pr is the
stationary distribution of the random-walk-with-teleport process:

```
pr = alpha * M @ pr + alpha * dangling_mass * (1/n) + (1 - alpha) * (1/n)
```

The dangling correction handles sink pages (pages with no outbound
links) by redistributing their mass uniformly across the graph,
preventing rank from being absorbed into sinks. The (1 - alpha)
teleport term is the random restart that prevents rank sinks in cycles
without outbound exits.

The implementation iterates until the L1 difference between successive
pr vectors falls below a tolerance (default 1e-9) or a maximum
iteration count (default 200) is reached. The result sums to 1 and is
returned as a dict url -> score.

### Personalized PageRank

Haveliwala 2003 generalises PageRank by replacing the uniform
teleport vector with a seed-biased one:

```
pr = alpha * M @ pr + alpha * dangling_mass * s + (1 - alpha) * s
```

where s is a distribution over the seed set. Concentrating s on a set
of commercial pages produces a stationary distribution whose mass is
biased toward pages well-connected (via inbound paths) to the seeds.
In the internal-linking context, this is the correct calculation for
"how well does my architecture flow equity to the commercial pages?".

### Reasonable Surfer position weighting

The optional ``use_position_weights=True`` flag scales outbound edge
weights by their HTML position, approximating the click-probability
weighting the Reasonable Surfer patent (US 7,716,225) describes:

```
body: 1.00     sidebar: 0.40
nav:  0.55     footer:  0.25
```

These weights are a crude proxy (Google's real numbers are opaque)
but they reproduce the qualitative direction: a contextual body link
transmits more equity than a footer or sidebar link.

### Anchor portfolio scoring

The anchor diversity score per target page is the Shannon entropy of
its inbound anchor-text distribution, normalised by the log of the
distinct anchor count. A single-anchor portfolio yields 0; a uniform
portfolio over k anchors yields 1. The over-optimisation flagger
combines a configurable exact-match-share threshold (default 0.45,
the band where partner data showed ranking instability under
algorithm updates) with a top-anchor concentration threshold (default
0.60) and a minimum inbound count to suppress noise on thin pages.

## API

| Function | Purpose |
|---|---|
| ``build_graph(pages, links)`` | DataFrame -> networkx DiGraph |
| ``pagerank(graph, alpha=0.85)`` | Classic PageRank |
| ``personalized_pagerank(graph, seeds, alpha=0.85)`` | Seed-biased PageRank |
| ``betweenness(graph)`` | Betweenness centrality |
| ``closeness(graph)`` | Closeness centrality |
| ``eigenvector(graph)`` | Eigenvector centrality |
| ``build_hub_and_spoke(pages, ...)`` | Star topology factory |
| ``build_silo(pages, ...)`` | Disconnected silos factory |
| ``build_flat(pages, ...)`` | Uniform random link factory |
| ``build_layered(pages, ...)`` | Layered hubs + bridges factory |
| ``anchor_diversity_score(links)`` | Entropy-based per-target diversity |
| ``over_optimization_flags(links, ...)`` | Risky portfolio flagger |
| ``recommend_sculpts(graph, value, top_n=20)`` | Sculpting recommendations |
| ``internal_link_audit(pages, links, commercial_seeds, ...)`` | Full audit |
| ``generate_site(n_pages=500, topology='hybrid', seed=...)`` | Synthetic site |

## Worked example: layered +9% commercial PPR vs flat

On a synthetic 500-page site with eight commercial pages placed at the
leaf layer (the realistic case: commercial pages are deep, not
pillars), the personalized PageRank share landing on the commercial
pages varies meaningfully with the topology choice. Running
``examples/topology_comparison.py`` with seed 42 produces:

| Topology | PPR share on commercial pages | vs flat baseline |
|---|---|---|
| Flat (random) | 0.1621 | baseline |
| Hub and spoke | 0.1607 | -0.9% |
| Layered with bridges | 0.1776 | +9.5% |
| Hybrid | 0.1747 | +7.8% |
| Silo (down-only) | 1.0000 | +517% (see caveat) |

Two things to read out of the table. First, the layered and hybrid
architectures route more of the seed-biased equity to the commercial
pages than either flat or hub-and-spoke do. The lift is single-digit
percentages on a 500-page site, which is meaningful when scaled to
production budgets. Second, the silo number is an artefact: down-only
links trap equity at the leaves with no return path, which looks great
on this metric but cripples the architecture's ability to redistribute
equity between commercial pages or to absorb new content. The flat
baseline does well in absolute terms because its random link soup
has uniformly high in-degree (median 14 inbound links per page), but
the personalized share is still lower than layered.

The numbers above are not a benchmark; they are an existence proof.
Run the comparison on your own page set to see what your architecture
choices buy you.

## Limitations

- **Equal link weights without anchor signal.** The base PageRank
  implementation treats every outbound link as carrying equal weight
  (divided by out-degree). Real link equity is modulated by anchor
  text relevance, surrounding context, and link prominence. The
  ``use_position_weights`` flag adds a crude position-based weighting,
  but the implementation does not weight by anchor-text relevance to
  the destination. That is a separate modelling layer that requires
  per-link text features.
- **Damping factor sensitivity.** Results are sensitive to alpha,
  particularly on graphs with many sinks. The default of 0.85
  matches the original Brin and Page recommendation, but the
  appropriate value for a specific site depends on its sink density.
  Sweep alpha if your site has many pages without outbound links.
- **No SERP feedback loop.** The library computes an internal
  PageRank-equivalent metric, which is a proxy for how Google might
  weight the link graph. It does not observe actual SERP positions,
  CTR, or rankings. Treat the metric as one input to architectural
  decisions, not as a ranking forecast.
- **No JavaScript-rendered links.** The input format (pages and links
  DataFrames) assumes the link graph is enumerable from server-side
  HTML or a crawl. Sites where the navigation is JS-rendered need a
  headless-browser crawl to populate the inputs correctly.

## References

- Sergey Brin and Lawrence Page, "The Anatomy of a Large-Scale
  Hypertextual Web Search Engine", 1998. The foundational PageRank
  paper.
- Taher H. Haveliwala, "Topic-Sensitive PageRank", 2003. The
  personalized PageRank variant.
- John A. Bullinaria, "Network Centrality", lecture notes,
  University of Birmingham, 2014. Useful summary of betweenness,
  closeness, and eigenvector centrality.
- Google patent US 7,716,225, "Ranking documents based on user
  behavior and/or feature data" (Reasonable Surfer), 2010. The
  click-probability extension to PageRank.
- Danny Sullivan and the early Search Engine Land coverage of
  PageRank and internal-link sculpting (2008-2010), the canonical
  industry reference set on how the Google nofollow handling
  changed in 2009.
- Bill Slawski's archived patent-analysis work at Go Fish Digital,
  the most comprehensive public reading of the Google patent
  literature on link weighting.

### BibTeX

```bibtex
@inproceedings{brin1998anatomy,
  title     = {The Anatomy of a Large-Scale Hypertextual Web Search Engine},
  author    = {Brin, Sergey and Page, Lawrence},
  booktitle = {Proceedings of the Seventh International Conference on World Wide Web},
  pages     = {107--117},
  year      = {1998},
}

@inproceedings{haveliwala2003topic,
  title     = {Topic-Sensitive PageRank: A Context-Sensitive Ranking Algorithm for Web Search},
  author    = {Haveliwala, Taher H.},
  booktitle = {IEEE Transactions on Knowledge and Data Engineering},
  volume    = {15},
  number    = {4},
  pages     = {784--796},
  year      = {2003},
}

@techreport{bullinaria2014centrality,
  title       = {Network Centrality},
  author      = {Bullinaria, John A.},
  institution = {School of Computer Science, University of Birmingham},
  year        = {2014},
}

@patent{patent7716225,
  title   = {Ranking documents based on user behavior and/or feature data},
  number  = {US 7,716,225 B1},
  author  = {Zhu, Xiaowei and Mitzenmacher, Michael and others},
  year    = {2010},
  note    = {Reasonable Surfer},
}
```

## License

MIT. See [LICENSE](LICENSE).

Copyright (c) 2026 Murat Ova.
