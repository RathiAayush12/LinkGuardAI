"""Retrospective ring discovery: candidate clusters, cluster features, risk filter, ring ids.

This stage sees the whole file. Its output sets ring_id only and never feeds back into fraud_score.
"""
import math
from collections import Counter

import networkx as nx
import numpy as np

from .entities import RELATIONS, name_similarity
from .features import DAY, burstiness
from .graph import TemporalGraph, backbone, density, louvain

MIN_APPS = 3
MAX_CENTRALITY_APPS = 400
MAX_CUT_APPS = 1000
MAX_CUTS = 24
CLUSTER_FEATURES = [
    "apps", "people_ratio", "device_ratio", "sim_ratio", "account_ratio", "top_device", "top_sim",
    "top_account", "relations", "density", "k_core", "bridge", "span_days", "peak_24h", "peak_7d",
    "burstiness", "pin_ratio", "top_district", "top_surname", "near_dup", "top_amount",
    "top_channel", "p_mean", "p_median", "p_max", "p_late"]
STRUCTURAL = CLUSTER_FEATURES[:-4]       # everything except the fraud probabilities


def cluster_features(t, graph, apps, prob):
    """Describe one candidate cluster (applications in time order)."""
    n = len(apps)
    f = dict.fromkeys(CLUSTER_FEATURES, 0.0)
    h = graph.local(apps)
    f["apps"] = np.log(n)
    f["people_ratio"] = len({t.person[i] for i in apps}) / n
    for r in RELATIONS:
        c = Counter(graph.entities.keys[r][i] or "missing-%d" % i for i in apps)
        f[r + "_ratio"], f["top_" + r] = len(c) / n, max(c.values()) / n
        f["relations"] += max(c.values()) > 1
    f["density"] = density(h, n)
    f["k_core"] = max(nx.core_number(h).values())
    if n <= MAX_CENTRALITY_APPS:
        bc = nx.betweenness_centrality(backbone(h, n))
        f["bridge"] = max((v for x, v in bc.items() if x >= n), default=0.0)
    ts = t.ts[apps]
    f["span_days"] = (ts[-1] - ts[0]) / DAY
    for name, w in (("peak_24h", DAY), ("peak_7d", 7 * DAY)):
        f[name] = (np.searchsorted(ts, ts + w, side="right") - np.arange(n)).max() / n
    f["burstiness"] = burstiness(ts)

    def top(values):
        return Counter(values).most_common(1)[0][1] / n
    f["pin_ratio"] = len({t.pin[i] for i in apps}) / n
    f["top_district"] = top(t.pin[i][:3] for i in apps)
    f["top_surname"] = top(t.surname[i] for i in apps)
    f["top_amount"] = top(t.amount[i] for i in apps)
    f["top_channel"] = top(t.channel[i] for i in apps)
    # Blocked by birth date: a tweaked identity sorts next to its original.
    dated = sorted((i for i in apps if t.dob[i] is not None), key=lambda i: (t.dob[i], t.rank[i]))
    f["near_dup"] = len({x for k, i in enumerate(dated) for j in dated[k + 1:k + 6]
                         if t.near_duplicate(i, j) for x in (i, j)}) / n
    p = prob[apps]
    f["p_mean"], f["p_median"], f["p_max"] = p.mean(), np.median(p), p.max()
    f["p_late"] = p[n // 2:].mean()
    return [float(f[c]) for c in CLUSTER_FEATURES]


def bridge_cuts(h, n):
    """Two-way splits of a cluster at a single link, most balanced first.

    Unrelated groups that touch usually do so through one link: a ring member at a service centre,
    or one supplier serving two rings. Returns [[side, side]] as local application numbers.
    """
    if n > MAX_CUT_APPS:
        return []
    g = backbone(h, n)
    smallest, cuts, done = max(MIN_APPS, math.ceil(n * 0.1)), [], set()
    for u, v in sorted(tuple(sorted(e)) for e in nx.bridges(g)):
        g.remove_edge(u, v)
        side = tuple(sorted(x for x in nx.node_connected_component(g, u) if x < n))
        g.add_edge(u, v, **h.edges[u, v])
        if smallest <= len(side) <= n - smallest and side not in done:
            done.add(side)
            inside = set(side)
            cuts.append([list(side), [x for x in range(n) if x not in inside]])
    cuts.sort(key=lambda c: (abs(len(c[0]) - len(c[1])), c[0]))
    return cuts[:MAX_CUTS]


CUT_FEATURES = ["whole_" + c for c in STRUCTURAL] + ["diff_" + c for c in STRUCTURAL] + [
    "balance", "time_overlap", "time_apart", "link_gap", "shared_districts", "cross_near_dup"]


def cut_features(t, graph, whole, sides, whole_features):
    """Do the two sides of a cut look like different groups? Uses structure, not fraud scores."""
    none = np.zeros(len(t.rows))
    a, b = (cluster_features(t, graph, s, none)[:len(STRUCTURAL)] for s in sides)
    ta, tb = t.ts[sides[0]], t.ts[sides[1]]
    inside = (((ta >= tb[0]) & (ta <= tb[-1])).sum() + ((tb >= ta[0]) & (tb <= ta[-1])).sum())
    district = [{t.pin[i][:3] for i in s} for s in sides]
    first, second = set(sides[0]), sides[1]
    gaps = []                             # time between the applications the link joins
    for i in second:
        for e in graph.g.adj[i]:
            gaps += [abs(t.ts[i] - t.ts[j]) for j in graph.g.adj[e] if j in first]
    return (list(whole_features[:len(STRUCTURAL)]) + [abs(x - y) for x, y in zip(a, b)] + [
        min(len(sides[0]), len(second)) / len(whole), inside / len(whole),
        abs(np.median(ta) - np.median(tb)) / DAY, min(gaps, default=0.0) / DAY,
        len(district[0] & district[1]) / len(district[0] | district[1]),
        sum(t.near_duplicate(i, j) for i in sides[0][:40] for j in second[:40]) / len(whole)])


def split(t, graph, comp, cut_model, threshold, trace=None):
    """Cut a cluster repeatedly while the cut model finds two different groups in it."""
    todo, done = [comp], []
    while todo:
        c = todo.pop()
        cuts = [[[c[k] for k in s] for s in cut] for cut in bridge_cuts(graph.local(c), len(c))]
        if not cuts:
            done.append(c)
            continue
        whole = cluster_features(t, graph, c, np.zeros(len(t.rows)))
        X = [cut_features(t, graph, c, s, whole) for s in cuts]
        if trace is not None:
            trace += zip(cuts, X)
        p = cut_model.predict(X) if cut_model else [0.0]
        best = int(np.argmax(p))
        if p[best] >= threshold:
            todo += cuts[best]
        else:
            done.append(c)
    return sorted(done)


def candidates(t, graph, mode="components", cut_model=None, cut_threshold=1.0):
    """Candidate clusters of MIN_APPS or more, each in time order.

    components: connected components. louvain: their Louvain communities. cuts: components split
    where the learned cut model sees two groups joined by a single link.
    """
    out = []
    for comp in graph.components():
        if len(comp) < MIN_APPS:
            continue
        comp = sorted(comp, key=t.rank.__getitem__)
        if mode == "louvain":
            out += [[comp[k] for k in p] for p in louvain(graph.local(comp), len(comp))]
        elif mode == "cuts":
            out += split(t, graph, comp, cut_model, cut_threshold)
        else:
            out.append(comp)
    return [c for c in out if len(c) >= MIN_APPS]


def describe(t, graph, clusters, prob):
    return np.array([cluster_features(t, graph, c, prob) for c in clusters]).reshape(
        -1, len(CLUSTER_FEATURES))


def assign(rows, clusters, threshold):
    """Deterministic ring ids: riskiest first, ties broken by the earliest application."""
    kept = sorted(((-round(r, 6), rows[c[0]]["application_id"], c) for r, c in clusters
                   if r >= threshold), key=lambda x: x[:2])
    ring_ids, risk = [""] * len(rows), {}
    for k, (r, _, c) in enumerate(kept, 1):
        g = "G%04d" % k
        risk[g] = -r
        for i in c:
            ring_ids[i] = g
    return ring_ids, risk


def evidence(t, graph, apps):
    """Directly observed facts about a cluster, as plain sentences. No model output is used."""
    n, out = len(apps), []
    noun = {"device": "phone", "sim": "SIM", "account": "payout account"}
    for r in RELATIONS:
        shared = graph.entities.shared(apps, r)
        if shared:
            most = max(shared.values(), key=len)
            people = len({t.person[i] for i in most})
            out.append((len(most), "%d %s%s used by more than one application; the busiest one links "
                        "%d applications in %d different names." % (
                            len(shared), noun[r], " is" if len(shared) == 1 else "s are",
                            len(most), people)))
    out = [s for _, s in sorted(out, key=lambda x: -x[0])]
    ts = np.sort(t.ts[apps])
    span = (ts[-1] - ts[0]) / DAY
    peak = int((np.searchsorted(ts, ts + DAY, side="right") - np.arange(n)).max())
    out.append("%d applications in %s; up to %d within 24 hours." % (
        n, "%.1f days" % span if span >= 1 else "%.1f hours" % (span * 24), peak))
    pairs = []
    order = sorted((i for i in apps if t.dob[i] is not None), key=lambda i: (t.dob[i], t.rank[i]))
    for k, i in enumerate(order):
        pairs += [(t.name[i] != t.name[j], name_similarity(t.name[i], t.name[j]), i, j) for j in order[k + 1:k + 6]
                  if t.near_duplicate(i, j)]
    if pairs:
        _, _, i, j = max(pairs)
        out.append("Near-copies of the same identity, such as \"%s\" and \"%s\" with birth dates "
                   "at most three days apart." % (t.rows[i]["name"], t.rows[j]["name"]))
    pins = len({t.pin[i] for i in apps})
    if pins > max(3, n / 3):
        out.append("Applicants give %d different PIN codes, so a shared household is unlikely." % pins)
    return out


def full_graph(rows, t):
    return TemporalGraph.full(rows, t.ts)
