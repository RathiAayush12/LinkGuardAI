"""Temporal heterogeneous graph: application, device, SIM and payout-account nodes (NetworkX)."""
from collections import deque

import networkx as nx

from .entities import RELATIONS, Entities

# Engineering priors for how strongly a relation binds two applications. They only steer Louvain,
# and are integers so that its arithmetic is exact (see louvain below).
EDGE_WEIGHT = {"account": 10, "sim": 9, "device": 8}


class TemporalGraph:
    """Nodes are integers (deterministic hashing): applications first, then entities."""

    def __init__(self, rows, ts):
        self.g = nx.Graph()
        self.ts = ts
        self.n = len(rows)
        self.entities = Entities(rows)
        self.node_of = {}
        for rel in RELATIONS:
            for k in self.entities.members[rel]:
                self.node_of[rel, k] = self.n + len(self.node_of)

    def add(self, i):
        """Insert application i with its typed, timestamped edges."""
        self.g.add_node(i, kind="application", ts=self.ts[i])
        for rel in RELATIONS:
            k = self.entities.keys[rel][i]
            if k is None:
                continue
            e = self.node_of[rel, k]
            if e not in self.g:
                self.g.add_node(e, kind=rel, key=k, first_seen=self.ts[i])
            self.g.add_edge(i, e, relation=rel, ts=self.ts[i], weight=EDGE_WEIGHT[rel])

    @classmethod
    def full(cls, rows, ts):
        """Retrospective graph of the whole file, for ring discovery only."""
        t = cls(rows, ts)
        for i in range(t.n):
            t.add(i)
        return t

    def neighbourhood(self, i, max_hops=5, max_apps=100):
        """Bounded BFS. Returns {application: hop}, one hop being application-entity-application."""
        hops, queue = {i: 0}, deque([i])
        while queue and len(hops) < max_apps:
            a = queue.popleft()
            if hops[a] == max_hops:
                continue
            for e in self.g.adj[a]:
                # Newest neighbours first, so that the cap keeps the most recent evidence.
                for b in reversed(list(self.g.adj[e])):
                    if b not in hops:
                        hops[b] = hops[a] + 1
                        queue.append(b)
                        if len(hops) >= max_apps:
                            return hops
        return hops

    def local(self, apps):
        """Stand-alone graph on the given applications (in the given order) and their entities.

        Nodes are renumbered: applications 0..len(apps)-1, then entities by first appearance.
        Results therefore cannot depend on file size or on applications outside the list.
        """
        h, number = nx.Graph(), {}
        h.add_nodes_from(range(len(apps)))
        for k, a in enumerate(apps):
            for e, d in self.g.adj[a].items():
                x = number.setdefault(e, len(apps) + len(number))
                h.add_edge(k, x, weight=d["weight"], relation=d["relation"])
        return h

    def components(self):
        """Connected components as sorted application lists."""
        out = [sorted(x for x in c if x < self.n) for c in nx.connected_components(self.g)]
        return sorted(out)


def backbone(h, n_apps):
    """The local graph without entities used only once: they link nothing and cost most of the time."""
    return h.subgraph([u for u in h if u < n_apps or h.degree(u) > 1]).copy()


def louvain(h, n_apps):
    """Louvain communities of a local graph, as sorted lists of local application numbers.

    Written here because networkx.community.louvain_communities can loop forever: rounding errors
    in tied gains let nodes swap back and forth. With integer weights every gain below is exact, and
    a node moves only for a strict gain in modularity, so the search always ends. Nodes are visited
    in number order, so no random seed is involved.

    Entities used once are left out: an application's own private identifiers would otherwise pull
    it into a community of one.
    """
    g = backbone(h, n_apps)
    adj = {u: {v: d["weight"] for v, d in g.adj[u].items()} for u in sorted(g)}
    members = {u: [u] for u in adj}
    degree = {u: sum(w.values()) for u, w in adj.items()}
    m2 = sum(degree.values())
    while True:
        com, total, moved_any, moved = {u: u for u in adj}, dict(degree), False, True
        while moved:
            moved = False
            for u in adj:
                links = {com[u]: 0}
                for v, w in adj[u].items():
                    if v != u:
                        links[com[v]] = links.get(com[v], 0) + w
                old, k = com[u], degree[u]
                total[old] -= k
                gain = {c: m2 * w - total[c] * k for c, w in links.items()}
                new = min(gain, key=lambda c: (-gain[c], c))
                if gain[new] == gain[old]:
                    new = old
                total[new] += k
                if new != old:
                    com[u], moved, moved_any = new, True, True
        if not moved_any:
            break
        merged, new_adj, new_degree = {}, {}, {}
        for u in adj:
            c = com[u]
            merged.setdefault(c, []).extend(members[u])
            new_degree[c] = new_degree.get(c, 0) + degree[u]
            row = new_adj.setdefault(c, {})
            for v, w in adj[u].items():
                row[com[v]] = row.get(com[v], 0) + w
        members, adj, degree = merged, new_adj, new_degree
    parts = (sorted(x for x in c if x < n_apps) for c in members.values())
    return sorted(p for p in parts if p)


def density(h, n_local_apps):
    """Links beyond a tree as a share of the most possible (three identifiers per application)."""
    extra = h.number_of_edges() - (h.number_of_nodes() - 1)
    return extra / max(1, 2 * (n_local_apps - 1))
