"""The starter kit's Union-Find baseline, kept only for comparison."""


def union_find(rows, fields=("device_id", "sim_hash", "payout_account_hash")):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, r in enumerate(rows):
        for field in fields:
            key = (field, r[field])
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    return [find(i) for i in range(len(rows))]


def baseline_scores(rows):
    """Same scores and ring labels as the official template run.py."""
    root = union_find(rows)
    groups = {}
    for i, g in enumerate(root):
        groups.setdefault(g, []).append(i)
    scores = [min(1.0, (len(groups[g]) - 1) / 10) for g in root]
    rings = ["G%05d" % min(groups[g]) if len(groups[g]) >= 3 else "" for g in root]
    return scores, rings
