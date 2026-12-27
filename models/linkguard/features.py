"""Point-in-time application features.

Applications are replayed in (ts, application_id) order. Application i is described only by itself
and by applications replayed before it, so no later event can change its features.
"""
import bisect
import math
from datetime import datetime, timezone

import networkx as nx
import numpy as np

from .data_io import parse_ts
from .entities import RELATIONS, name_similarity, norm_name, parse_dob
from .graph import TemporalGraph, backbone, density, louvain

HOUR, DAY = 3600.0, 86400.0
WINDOWS = {"1h": HOUR, "24h": DAY, "7d": 7 * DAY, "30d": 30 * DAY}
NO_GAP = 120 * DAY
OTHER = {"device": ("sim", "account"), "sim": ("device", "account"), "account": ("device", "sim")}
MAX_COMPARED = 40  # most recent neighbours compared per entity: bounds the fuzzy work

APPLICATION = ["amount", "hour", "weekday", "ch_android", "ch_ios", "ch_web", "age"]
ENTITY, TEMPORAL, RELATION = [], [], []
for _r in RELATIONS:
    ENTITY += [f"{_r}_apps", f"{_r}_people"] + [f"{_r}_n_{o}" for o in OTHER[_r]]
    TEMPORAL += [f"{_r}_{w}" for w in WINDOWS] + [f"{_r}_{x}" for x in (
        "gap", "mean_gap", "active_days", "span", "burstiness", "concentration", "acceleration")]
    RELATION += [f"{_r}_{x}" for x in (
        "name_sim", "same_person", "near_dup", "same_surname", "same_pin", "same_ifsc",
        "same_channel", "amount_gap")]
ENTITY += ["linked_relations", "shared_total", "sim_rotation", "device_rotation",
           "account_rotation", "new_sim_old_device", "new_device_old_account"]
CENTRALITY = ["degree_centrality", "betweenness", "pagerank", "bridge_entity", "k_core"]
COMMUNITY = ["community_apps", "community_density", "community_entities"]
STRUCTURE = ["component_apps", "component_entities", "component_density", "hop1", "hop2",
             "hop3plus", "component_people", "component_pins", "component_surname",
             "component_relations", "component_near_dup"]
TEMPORAL += ["component_1h", "component_24h", "component_7d", "component_span",
             "component_burstiness"]
FEATURES = APPLICATION + ENTITY + TEMPORAL + RELATION + STRUCTURE + CENTRALITY + COMMUNITY
GROUPS = {"application": APPLICATION, "entity": ENTITY, "temporal": TEMPORAL,
          "relation": RELATION, "structure": STRUCTURE, "centrality": CENTRALITY,
          "community": COMMUNITY}


def burstiness(times):
    """Goh-Barabasi burstiness of the gaps: -1 regular, 0 random, 1 bursty."""
    if len(times) < 3:
        return 0.0
    gaps = np.diff(times)
    m, s = gaps.mean(), gaps.std()
    return float((s - m) / (s + m)) if s + m > 0 else 1.0


class Table:
    """Parsed columns shared by feature extraction, ring discovery and the dashboard."""

    def __init__(self, rows):
        self.rows, n = rows, len(rows)
        raw = [parse_ts(r["ts"]) for r in rows]
        # An unreadable time sorts last, so it cannot lend evidence to dated applications.
        self.ts = np.array([4e9 if t is None else t for t in raw], dtype=float)
        self.name = [norm_name(r["name"]) for r in rows]
        self.surname = [x.split()[-1] if x else "" for x in self.name]
        self.dob = [parse_dob(r["dob"]) for r in rows]
        self.person = [(a, b) for a, b in zip(self.name, self.dob)]
        self.amount = np.zeros(n)
        for i, r in enumerate(rows):
            try:
                a = float(r["amount"])
                self.amount[i] = a if math.isfinite(a) else 0.0
            except ValueError:
                pass
        self.pin = [r["pin_code"] for r in rows]
        self.bank = [r["ifsc"].upper() for r in rows]
        self.channel = [r["channel"].lower() for r in rows]
        self.order = sorted(range(n), key=lambda i: (self.ts[i], rows[i]["application_id"]))
        self.rank = [0] * n
        for k, i in enumerate(self.order):
            self.rank[i] = k

    def near_duplicate(self, i, j):
        """Similar but not identical identity: a tweaked name or birth date."""
        if self.person[i] == self.person[j]:
            return False
        a, b = self.dob[i], self.dob[j]
        close = a is not None and b is not None and abs(a - b) <= 3
        return close and name_similarity(self.name[i], self.name[j]) >= 0.7


def _entity_features(f, r, t, i, past, seen):
    """Features of one entity of relation r, given its earlier applications."""
    now = t.ts[i]
    times = [t.ts[j] for j in past] + [now]
    counts = {w: len(times) - bisect.bisect_left(times, now - s) for w, s in WINDOWS.items()}
    f[f"{r}_apps"] = len(times)
    f[f"{r}_people"] = len(seen["people"] | {t.person[i]})
    for w, c in counts.items():
        f[f"{r}_{w}"] = c
    if not past:
        f[f"{r}_gap"] = f[f"{r}_mean_gap"] = math.log1p(NO_GAP)
        f[f"{r}_active_days"] = 1
        f[f"{r}_name_sim"] = f[f"{r}_same_person"] = f[f"{r}_same_pin"] = -1
        f[f"{r}_amount_gap"] = -1
        return
    span = now - times[0]
    f[f"{r}_gap"] = math.log1p(now - times[-2])
    f[f"{r}_mean_gap"] = math.log1p(span / len(past))
    f[f"{r}_active_days"] = len({int(x // DAY) for x in times})
    f[f"{r}_span"] = span / DAY
    f[f"{r}_burstiness"] = burstiness(times)
    f[f"{r}_concentration"] = counts["24h"] / counts["30d"]
    # Rate over the last week against the rate over the entity's life so far.
    f[f"{r}_acceleration"] = (counts["7d"] / 7) / (len(times) / max(7.0, span / DAY))
    near = past[-MAX_COMPARED:]
    k = len(near)
    f[f"{r}_name_sim"] = sum(name_similarity(t.name[i], t.name[j]) for j in near) / k
    f[f"{r}_same_person"] = sum(t.person[i] == t.person[j] for j in near) / k
    f[f"{r}_near_dup"] = sum(t.near_duplicate(i, j) for j in near) / k
    f[f"{r}_same_surname"] = sum(t.surname[i] == t.surname[j] for j in near) / k
    f[f"{r}_same_pin"] = sum(t.pin[i] == t.pin[j] for j in near) / k
    f[f"{r}_same_ifsc"] = sum(t.bank[i] == t.bank[j] for j in near) / k
    f[f"{r}_same_channel"] = sum(t.channel[i] == t.channel[j] for j in near) / k
    f[f"{r}_amount_gap"] = sum(abs(math.log1p(t.amount[i]) - math.log1p(t.amount[j]))
                               for j in near) / k


def _graph_features(f, graph, t, i, hops):
    apps = sorted(hops, key=t.rank.__getitem__)
    me = len(apps) - 1                       # the replayed application is always the newest
    n = len(apps)
    h = graph.local(apps)
    ent = [x for x in h if x >= n]
    f["component_apps"], f["component_entities"] = n, len(ent)
    f["component_density"] = density(h, n)
    for v in hops.values():
        if v:
            f["hop1" if v == 1 else "hop2" if v == 2 else "hop3plus"] += 1
    f["component_people"] = len({t.person[j] for j in apps})
    f["component_pins"] = len({t.pin[j] for j in apps}) / n
    surnames = [t.surname[j] for j in apps]
    f["component_surname"] = max(surnames.count(s) for s in set(surnames)) / n
    f["component_relations"] = len({h.edges[x, y]["relation"] for e in ent if h.degree(e) > 1
                                    for x, y in h.edges(e)})
    others = [j for j in apps if j != i][-MAX_COMPARED:]
    f["component_near_dup"] = sum(t.near_duplicate(i, j) for j in others) / len(others)
    times = [t.ts[j] for j in apps]
    now = t.ts[i]
    for w in ("1h", "24h", "7d"):
        f[f"component_{w}"] = sum(now - x <= WINDOWS[w] for x in times)
    f["component_span"] = (now - times[0]) / DAY
    f["component_burstiness"] = burstiness(times)
    # Centrality of the application, and of the entities that tie it to others.
    bc = nx.betweenness_centrality(backbone(h, n))
    f["degree_centrality"] = h.degree(me) / max(1, len(h) - 1)
    f["betweenness"] = bc[me]
    f["bridge_entity"] = max((bc.get(e, 0.0) for e in h.adj[me]), default=0.0)
    f["pagerank"] = nx.pagerank(h, weight="weight")[me] * len(h)
    f["k_core"] = nx.core_number(h)[me]
    mine = next(c for c in louvain(h, n) if me in c)
    sub = graph.local([apps[k] for k in mine])
    f["community_apps"] = len(mine)
    f["community_entities"] = len(sub) - len(mine)
    f["community_density"] = density(sub, len(mine)) if len(mine) > 1 else 0.0


def extract(rows, table=None):
    """Return (X, history); history[i] lists the earlier applications connected to i."""
    t = table or Table(rows)
    graph = TemporalGraph(rows, t.ts)
    keys = graph.entities.keys
    past = {r: {} for r in RELATIONS}
    seen = {}
    X = np.zeros((len(rows), len(FEATURES)))
    history = [[] for _ in rows]
    for i in t.order:
        f = dict.fromkeys(FEATURES, 0.0)
        when = datetime.fromtimestamp(t.ts[i], timezone.utc)
        f["amount"], f["hour"], f["weekday"] = t.amount[i], when.hour, when.weekday()
        for c in ("android", "ios", "web"):
            f["ch_" + c] = t.channel[i] == c
        f["age"] = (t.ts[i] / DAY + 719163 - t.dob[i]) / 365.25 if t.dob[i] else -1
        linked = 0
        for r in RELATIONS:
            k = keys[r][i]
            before = past[r].get(k, []) if k is not None else []
            s = seen.setdefault((r, k), {"people": set(), "device": set(), "sim": set(),
                                         "account": set()}) if k is not None else \
                {"people": set(), "device": set(), "sim": set(), "account": set()}
            _entity_features(f, r, t, i, before, s)
            linked += any(t.person[j] != t.person[i] for j in before)
            for o in OTHER[r]:
                f[f"{r}_n_{o}"] = len(s[o] | {keys[o][i]})
        f["linked_relations"] = linked
        f["shared_total"] = sum(f[f"{r}_apps"] - 1 for r in RELATIONS)
        # Rotation: how fast a second identifier turns over while the first one stays.
        f["sim_rotation"] = f["device_n_sim"] / f["device_apps"] * (f["device_apps"] > 1)
        f["device_rotation"] = f["account_n_device"] / f["account_apps"] * (f["account_apps"] > 1)
        f["account_rotation"] = f["device_n_account"] / f["device_apps"] * (f["device_apps"] > 1)
        f["new_sim_old_device"] = f["sim_apps"] == 1 and f["device_apps"] > 1
        f["new_device_old_account"] = f["device_apps"] == 1 and f["account_apps"] > 1
        graph.add(i)
        hops = graph.neighbourhood(i)
        if len(hops) > 1:
            _graph_features(f, graph, t, i, hops)
            history[i] = [j for j in hops if j != i]
        else:
            f["component_apps"] = f["component_people"] = f["component_pins"] = 1
            f["community_apps"] = f["component_1h"] = f["component_24h"] = f["component_7d"] = 1
            f["component_surname"] = f["pagerank"] = f["k_core"] = 1
            f["component_entities"] = f["community_entities"] = graph.g.degree(i)
        for r in RELATIONS:
            k = keys[r][i]
            if k is None:
                continue
            past[r].setdefault(k, []).append(i)
            s = seen[r, k]
            s["people"].add(t.person[i])
            for o in OTHER[r]:
                s[o].add(keys[o][i])
        X[i] = [f[c] for c in FEATURES]
    return X, history
