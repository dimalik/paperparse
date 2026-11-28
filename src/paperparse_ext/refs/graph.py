"""The citation graph over catalog works and the agent tools that follow it.

Graph scores never enter search ranking: these functions return candidates for an agent to judge.

``Graph`` holds the directed edges between works (``parsed`` and, if present, provider edges; one
edge per ordered pair, ``n_mentions`` = the largest recorded) as CSR arrays (numpy). ``load(cat)``
reads the catalog's ``edge`` table on first use and caches ``graph.npz`` beside the catalog; the
cache is keyed by the table's content (row count + an order-independent CRC-32 sum over every row's
``src, dst, source, meta``, an exact integer ``sum``), so any insert, update, delete or merge rebuilds it. Which works hold a
corpus bundle (a version with a ``paper_id``) is read fresh each time.

Algorithms (``w`` = a work id; ties are broken by work id, so every order is deterministic):

- ``related(w, direction="cites"|"cited-by", limit, in_corpus)``: neighbours by ``n_mentions``;
- ``path(a, b, max_hops, limit, through_hubs, hub_percentile)``: shortest paths on the undirected
  graph (BFS); hubs (in-degree above the ``hub_percentile`` percentile, nearest rank) are not
  passed through unless ``through_hubs`` (end points may be hubs); each edge carries its direction;
- ``co_cited(w, k)``: works cited together with ``w``: Σ over citing papers p of 1 / log(2 + refs(p));
- ``coupled(w, k)``: works sharing references with ``w``: Σ over shared references r of
  1 / log(2 + in-degree(r));
- ``ppr(seeds, k, alpha, iterations=50)``: personalised PageRank by power iteration on the
  undirected graph (restart ``alpha`` to the seeds, dangling mass back to the seeds); seeds excluded;
- ``expand(seeds, hops=1, per_seed=50, damping=1.0, hub_percentile=99.9, k=30)``: one hop both ways
  from every seed; at most ``per_seed`` neighbours per seed (highest ``n_mentions`` first); hubs are
  cut (``hub_percentile`` = 100 keeps them); candidate score = (number of seeds linking it) /
  log(2 + in-degree)^``damping`` (0 = no damping). ``hops=2`` expands the first hop's top
  ``per_seed`` candidates once more: a second-hop candidate gains Σ score(parent) / log(2 +
  in-degree)^``damping`` (the product of scores; its ``via`` entries name the ``parent``, ``hop: 2``);
  seeds are never candidates;
- ``stats()``: nodes, edges, in-corpus share, degree percentiles, the hub threshold.
"""

from __future__ import annotations

import json
import math
import os
import zlib
from collections import deque
from pathlib import Path

__all__ = ["Graph", "load", "corpus_works", "corpus_papers", "CACHE_NAME", "LIMITS", "check_params", "hub_threshold"]

CACHE_NAME = "graph.npz"
CACHE_FORMAT = 3  # 2: content-digest key; 3: integer sum
PPR_ITERATIONS = 50
# Bounds of every user-supplied size (refused outside them: ValueError).
LIMITS = {"limit": (1, 10_000), "k": (1, 10_000), "per_seed": (1, 10_000), "max_hops": (1, 6),
          "path_limit": (1, 100), "seeds": (1, 1_000), "hops": (1, 2)}


def check_params(**kw) -> None:
    """Raise ``ValueError`` when a size or a rate is outside its bounds."""
    for name, v in kw.items():
        if v is None:
            continue
        if name in LIMITS:
            lo, hi = LIMITS[name]
            if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                raise ValueError(f"{name.replace('_', '-')} must be an integer in [{lo}, {hi}]: {v!r}")
        elif name == "alpha":
            if not 0.0 < v < 1.0:
                raise ValueError(f"alpha must be in (0, 1): {v!r}")
        elif name == "damping":
            if not 0.0 <= v <= 10.0:
                raise ValueError(f"damping must be in [0, 10]: {v!r}")
        elif name == "hub_percentile":
            if not 0.0 <= v <= 100.0:
                raise ValueError(f"hub-percentile must be in [0, 100]: {v!r}")


def _nearest_rank(sorted_vals, q: float):
    n = len(sorted_vals)
    if n == 0:
        return 0
    k = max(1, math.ceil(q / 100.0 * n))
    return int(sorted_vals[min(n, k) - 1])


def hub_threshold(indeg, percentile: float) -> int | None:
    """The in-degree above which a node is a hub (nearest-rank percentile); None = no hub cut."""
    if percentile >= 100.0:
        return None
    import numpy as np

    return _nearest_rank(np.sort(np.asarray(indeg)), percentile)


class Graph:
    def __init__(self, nodes: list[str], src, dst, w, in_corpus: set[str] | None = None):
        import numpy as np

        self.nodes = list(nodes)
        self.index = {n: i for i, n in enumerate(self.nodes)}
        n = len(self.nodes)
        src, dst, w = (np.asarray(x, dtype=np.int64) for x in (src, dst, w))
        self.src, self.dst, self.w = src, dst, w
        self.outdeg = np.bincount(src, minlength=n) if n else np.zeros(0, dtype=np.int64)
        self.indeg = np.bincount(dst, minlength=n) if n else np.zeros(0, dtype=np.int64)
        self.out_ptr, self.out_idx, self.out_w = self._csr(src, dst, w, n)
        self.in_ptr, self.in_idx, self.in_w = self._csr(dst, src, w, n)
        corpus = in_corpus or set()
        self.in_corpus = np.array([x in corpus for x in self.nodes], dtype=bool)

    @staticmethod
    def _csr(a, b, w, n):
        import numpy as np

        order = np.lexsort((b, a))
        ptr = np.zeros(n + 1, dtype=np.int64)
        if n:
            np.cumsum(np.bincount(a, minlength=n), out=ptr[1:])
        return ptr, b[order], w[order]

    @classmethod
    def from_edges(cls, edges, in_corpus: set[str] | None = None) -> "Graph":
        """``edges`` = ``[(src_work, dst_work, n_mentions)]``; duplicates keep the largest count,
        self-loops are dropped."""
        best: dict[tuple[str, str], int] = {}
        for s, d, k in edges:
            if s == d:
                continue
            k = int(k or 0)
            if best.get((s, d), -1) < k:
                best[(s, d)] = k
        nodes = sorted({x for p in best for x in p})
        ix = {n: i for i, n in enumerate(nodes)}
        pairs = sorted(best.items())
        return cls(nodes, [ix[s] for (s, _), _ in pairs], [ix[d] for (_, d), _ in pairs], [k for _, k in pairs],
                   in_corpus)

    # --- small helpers ----------------------------------------------------------------------------

    def __contains__(self, wid) -> bool:
        return wid in self.index

    def _out(self, i):
        return self.out_idx[self.out_ptr[i]:self.out_ptr[i + 1]], self.out_w[self.out_ptr[i]:self.out_ptr[i + 1]]

    def _in(self, i):
        return self.in_idx[self.in_ptr[i]:self.in_ptr[i + 1]], self.in_w[self.in_ptr[i]:self.in_ptr[i + 1]]

    def has_edge(self, a: int, b: int) -> bool:
        import numpy as np

        row = self.out_idx[self.out_ptr[a]:self.out_ptr[a + 1]]
        j = int(np.searchsorted(row, b))
        return j < len(row) and int(row[j]) == b

    def _sorted(self, scores: dict[int, float], k: int) -> list[tuple[int, float]]:
        return sorted(scores.items(), key=lambda kv: (-round(kv[1], 12), self.nodes[kv[0]]))[:k]

    # --- tools ----------------------------------------------------------------------------------

    def related(self, wid: str, direction: str = "cites", limit: int = 40, in_corpus: bool = False) -> list[dict]:
        if direction not in ("cites", "cited-by"):
            raise ValueError(f"direction must be cites or cited-by: {direction}")
        check_params(limit=limit)
        i = self.index.get(wid)
        if i is None:
            return []
        idx, w = self._out(i) if direction == "cites" else self._in(i)
        rows = [(int(j), int(k)) for j, k in zip(idx, w) if not in_corpus or self.in_corpus[int(j)]]
        rows.sort(key=lambda r: (-r[1], self.nodes[r[0]]))
        return [{"work_id": self.nodes[j], "n_mentions": k, "in_corpus": bool(self.in_corpus[j])}
                for j, k in rows[:limit]]

    def path(self, a: str, b: str, max_hops: int = 3, limit: int = 5, through_hubs: bool = False,
             hub_percentile: float = 99.9) -> dict:
        check_params(max_hops=max_hops, path_limit=limit, hub_percentile=hub_percentile)
        hub = None if through_hubs else hub_threshold(self.indeg, hub_percentile)
        out = {"paths": [], "hub_threshold": hub}
        ia, ib = self.index.get(a), self.index.get(b)
        if ia is None or ib is None or ia == ib:
            return out
        parents: dict[int, list[int]] = {ia: []}
        depth = {ia: 0}
        q = deque([ia])
        found = False
        while q:
            u = q.popleft()
            if depth[u] >= max_hops or found and depth[u] >= depth[ib]:
                continue
            if u != ia and hub is not None and self.indeg[u] > hub:
                continue  # a hub is an end point, never a way through
            nb = sorted({int(x) for x in self._out(u)[0]} | {int(x) for x in self._in(u)[0]},
                        key=lambda j: self.nodes[j])
            for v in nb:
                if v not in depth:
                    depth[v] = depth[u] + 1
                    parents[v] = [u]
                    q.append(v)
                    found = found or v == ib
                elif depth[v] == depth[u] + 1:
                    parents[v].append(u)
        if ib not in depth:
            return out
        paths: list[list[int]] = []

        def walk(v, acc):
            if len(paths) >= limit:
                return
            if v == ia:
                paths.append(list(reversed(acc + [v])))
                return
            for p in sorted(parents[v], key=lambda j: self.nodes[j]):
                walk(p, acc + [v])

        walk(ib, [])
        for p in paths:
            edges = []
            for u, v in zip(p, p[1:]):
                f, r = self.has_edge(u, v), self.has_edge(v, u)
                edges.append({"from": self.nodes[u], "to": self.nodes[v],
                              "direction": "both" if f and r else ("cites" if f else "cited-by")})
            out["paths"].append({"hops": len(p) - 1, "nodes": [self.nodes[x] for x in p], "edges": edges})
        out["paths"].sort(key=lambda x: x["nodes"])
        return out

    def co_cited(self, wid: str, k: int = 20) -> list[dict]:
        check_params(k=k)
        i = self.index.get(wid)
        if i is None:
            return []
        score: dict[int, float] = {}
        count: dict[int, int] = {}
        for p in self._in(i)[0]:
            p = int(p)
            inc = 1.0 / math.log(2 + int(self.outdeg[p]))
            for r in self._out(p)[0]:
                r = int(r)
                if r != i:
                    score[r] = score.get(r, 0.0) + inc
                    count[r] = count.get(r, 0) + 1
        return [{"work_id": self.nodes[j], "score": round(s, 6), "n_citing": count[j],
                 "in_corpus": bool(self.in_corpus[j])} for j, s in self._sorted(score, k)]

    def coupled(self, wid: str, k: int = 20) -> list[dict]:
        check_params(k=k)
        i = self.index.get(wid)
        if i is None:
            return []
        score: dict[int, float] = {}
        count: dict[int, int] = {}
        for r in self._out(i)[0]:
            r = int(r)
            inc = 1.0 / math.log(2 + int(self.indeg[r]))
            for q in self._in(r)[0]:
                q = int(q)
                if q != i:
                    score[q] = score.get(q, 0.0) + inc
                    count[q] = count.get(q, 0) + 1
        return [{"work_id": self.nodes[j], "score": round(s, 6), "n_shared": count[j],
                 "in_corpus": bool(self.in_corpus[j])} for j, s in self._sorted(score, k)]

    def ppr(self, seeds: list[str], k: int = 20, alpha: float = 0.15, iterations: int = PPR_ITERATIONS) -> list[dict]:
        import numpy as np

        check_params(k=k, alpha=alpha, seeds=len(seeds) or None)
        ids = sorted({self.index[s] for s in seeds if s in self.index})
        n = len(self.nodes)
        if not ids or n == 0:
            return []
        lo, hi = np.minimum(self.src, self.dst), np.maximum(self.src, self.dst)
        und = np.unique(lo * n + hi)
        u, v = und // n, und % n
        a, b = np.concatenate([u, v]), np.concatenate([v, u])
        deg = np.bincount(a, minlength=n).astype(float)
        s = np.zeros(n)
        s[ids] = 1.0 / len(ids)
        r = s.copy()
        safe = np.where(deg > 0, deg, 1.0)
        for _ in range(iterations):
            spread = np.bincount(b, weights=(r / safe)[a], minlength=n)
            dangling = r[deg == 0].sum()
            r = alpha * s + (1 - alpha) * (spread + dangling * s)
        r[ids] = -1.0  # seeds are not candidates
        key = np.round(r, 12)
        order = sorted(np.nonzero(key > 0)[0].tolist(), key=lambda j: (-key[j], self.nodes[j]))[:k] \
            if n <= 50_000 else [int(j) for j in np.lexsort((np.arange(n), -key)) if key[j] > 0][:k]
        return [{"work_id": self.nodes[j], "score": round(float(r[j]), 8), "in_corpus": bool(self.in_corpus[j])}
                for j in order]

    def _hop(self, seeds: dict[int, float], per_seed: int, base, hub, skip: set[int]):
        """``{candidate: (score, [(seed, direction)])}`` one hop from weighted seeds."""
        out: dict[int, list] = {}
        for sd in sorted(seeds, key=lambda j: self.nodes[j]):
            nb: dict[int, list] = {}
            for j, w in zip(*self._out(sd)):
                nb.setdefault(int(j), [0, set()])
                nb[int(j)][0] = max(nb[int(j)][0], int(w))
                nb[int(j)][1].add("cites")
            for j, w in zip(*self._in(sd)):
                nb.setdefault(int(j), [0, set()])
                nb[int(j)][0] = max(nb[int(j)][0], int(w))
                nb[int(j)][1].add("cited-by")
            cand = [(j, m, d) for j, (m, d) in nb.items()
                    if j not in skip and (hub is None or self.indeg[j] <= hub)]
            cand.sort(key=lambda x: (-x[1], self.nodes[x[0]]))
            for j, _, d in cand[:per_seed]:
                e = out.setdefault(j, [0.0, []])
                e[0] += seeds[sd] * base(j)
                e[1].append((sd, "both" if len(d) == 2 else next(iter(d))))
        return out

    def expand(self, seeds: list[str], *, hops: int = 1, per_seed: int = 50, damping: float = 1.0,
               hub_percentile: float = 99.9, k: int = 30) -> list[dict]:
        check_params(hops=hops, per_seed=per_seed, damping=damping, hub_percentile=hub_percentile, k=k,
                     seeds=len(seeds) or None)
        ids = {self.index[s] for s in seeds if s in self.index}
        if not ids:
            return []
        hub = hub_threshold(self.indeg, hub_percentile)

        def base(j):
            return 1.0 / (math.log(2 + int(self.indeg[j])) ** damping) if damping else 1.0

        first = self._hop({i: 1.0 for i in ids}, per_seed, base, hub, set(ids))
        score = {j: v[0] for j, v in first.items()}
        via = {j: [{"seed": self.nodes[s], "direction": d, "hop": 1} for s, d in v[1]] for j, v in first.items()}
        if hops == 2:
            top = dict(self._sorted(score, per_seed))
            second = self._hop(top, per_seed, base, hub, set(ids))
            for j, (sc, links) in second.items():
                score[j] = score.get(j, 0.0) + sc
                via.setdefault(j, []).extend({"parent": self.nodes[s], "direction": d, "hop": 2} for s, d in links)
        res = []
        for j, sc in self._sorted(score, k):
            hop1 = [x for x in via[j] if x["hop"] == 1]
            dirs = {x["direction"] for x in via[j]}
            res.append({"work_id": self.nodes[j], "score": round(sc, 8), "n_seeds": len({x["seed"] for x in hop1}),
                        "hop": 1 if hop1 else 2, "direction": "both" if len(dirs) > 1 or "both" in dirs
                        else next(iter(dirs)), "via": via[j], "in_corpus": bool(self.in_corpus[j])})
        return res

    def stats(self, hub_percentile: float = 99.9) -> dict:
        import numpy as np

        from ..index.stages import percentiles

        n = len(self.nodes)
        ic = int(self.in_corpus.sum())
        both = self.in_corpus[self.src] & self.in_corpus[self.dst] if len(self.src) else np.zeros(0, dtype=bool)
        return {"nodes": n, "edges": int(len(self.src)), "in_corpus_nodes": ic,
                "in_corpus_share": round(ic / n, 6) if n else None,
                "in_corpus_edges": int(both.sum()),
                "indegree": percentiles(self.indeg.tolist(), qs=(50, 90, 99)),
                "outdegree": percentiles(self.outdeg.tolist(), qs=(50, 90, 99)),
                "hub_percentile": hub_percentile, "hub_threshold": hub_threshold(self.indeg, hub_percentile)}


# --- loading from a catalog ---------------------------------------------------------------------

def corpus_works(cat) -> set[str]:
    """The works that hold a corpus bundle (a version with a ``paper_id``, merges followed): the one
    ``in_corpus`` definition of the graph tools."""
    return set(corpus_papers(cat))


def corpus_papers(cat) -> dict[str, list[str]]:
    """``{work_id: [paper_id, …]}`` (sorted) of the works that hold a corpus bundle, merges followed;
    its keys are ``corpus_works`` (PKG-183: graph rows name the corpus paper of a work)."""
    out: dict[str, set] = {}
    for v in cat.versions_by_paper_prefix(""):
        w = cat.get_work(v["work_id"])
        if w:
            out.setdefault(w["work_id"], set()).add(v["paper_id"])
    return {k: sorted(v) for k, v in out.items()}


def _crc32(s) -> int:
    return zlib.crc32((s or "").encode("utf-8"))


def _edge_key(cat) -> str:
    """Content digest of the ``edge`` table: row count + an order-independent sum of a CRC-32 per row
    over ``src>dst|source|meta`` (registered as an SQL function on the connection)."""
    cat.conn.create_function("pp_crc32", 1, _crc32, deterministic=True)
    r = cat.conn.execute("SELECT count(*), coalesce(sum(pp_crc32(src_work || '>' || dst_work || '|' || source || '|' || "
                         "coalesce(meta, ''))), 0) FROM edge").fetchone()
    return json.dumps([CACHE_FORMAT, int(r[0]), int(r[1])])


def load(cat, cache: str | Path | None = None, *, use_cache: bool = True) -> Graph:
    """The graph of the catalog's edges (read-only SQL on the catalog connection). ``cache``
    defaults to ``graph.npz`` beside the catalog; an unwritable directory just skips the cache."""
    import numpy as np

    corpus = corpus_works(cat)
    if cache is None and cat.path is not None:
        cache = Path(cat.path).parent / CACHE_NAME
    key = _edge_key(cat)
    if use_cache and cache and Path(cache).is_file():
        try:
            with np.load(cache, allow_pickle=False) as z:
                if str(z["key"]) == key:
                    return Graph([str(x) for x in z["nodes"]], z["src"], z["dst"], z["w"], corpus)
        except (OSError, ValueError, KeyError):
            pass
    edges = []
    for s, d, meta in cat.conn.execute("SELECT src_work, dst_work, meta FROM edge ORDER BY src_work, dst_work, source"):
        try:
            k = int((json.loads(meta) or {}).get("n_mentions") or 0) if meta else 0
        except (ValueError, TypeError, AttributeError):
            k = 0
        edges.append((s, d, k))
    g = Graph.from_edges(edges, corpus)
    if use_cache and cache:
        tmp = Path(cache).with_name(f".{Path(cache).name}.tmp-{os.getpid()}.npz")
        try:
            np.savez(tmp, key=np.array(key), nodes=np.array(g.nodes, dtype=str), src=g.src, dst=g.dst, w=g.w)
            os.replace(tmp, cache)
        except OSError:
            Path(tmp).unlink(missing_ok=True)
    return g


_corpus_works = corpus_works  # the former private name
