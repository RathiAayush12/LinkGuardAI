"""Plain-language names for model features, used by the dashboard and the memo."""
from .features import FEATURES
from .entities import RELATIONS

NOUN = {"device": "phone", "sim": "SIM", "account": "payout account"}
PLURAL = {"device": "phones", "sim": "SIMs", "account": "payout accounts", "people": "applicants"}
ENTITY = {
    "apps": "Applications so far on this {n}", "people": "Different applicants on this {n}",
    "1h": "Applications on this {n} in the last hour", "24h": "Applications on this {n} in 24 hours",
    "7d": "Applications on this {n} in 7 days", "30d": "Applications on this {n} in 30 days",
    "gap": "Time since this {n} was last used (log)", "mean_gap": "Average time between uses of this {n} (log)",
    "active_days": "Days on which this {n} was used", "span": "Days since this {n} was first used",
    "burstiness": "How bursty the use of this {n} is",
    "concentration": "Share of this {n}'s 30-day use that fell in 24 hours",
    "acceleration": "Last week's use of this {n} against its usual rate",
    "name_sim": "Name similarity to earlier users of this {n}",
    "same_person": "Share of earlier uses of this {n} by the same person",
    "near_dup": "Share of earlier users of this {n} with a near-copy identity",
    "same_surname": "Share of earlier users of this {n} with the same surname",
    "same_pin": "Share of earlier users of this {n} with the same PIN code",
    "same_ifsc": "Share of earlier users of this {n} with the same bank branch",
    "same_channel": "Share of earlier users of this {n} on the same channel",
    "amount_gap": "Difference in loan amount from earlier users of this {n} (log)"}
OTHER = {
    "amount": "Loan amount", "hour": "Hour of day", "weekday": "Day of week",
    "ch_android": "Applied on Android", "ch_ios": "Applied on iOS", "ch_web": "Applied on the web",
    "age": "Applicant's age", "linked_relations": "Kinds of identifier shared with other people",
    "shared_total": "Earlier uses of all three identifiers",
    "sim_rotation": "New SIMs per application on this phone",
    "device_rotation": "New phones per application on this payout account",
    "account_rotation": "New payout accounts per application on this phone",
    "new_sim_old_device": "New SIM on a phone seen before",
    "new_device_old_account": "New phone on a payout account seen before",
    "component_apps": "Applications in the linked group so far",
    "component_entities": "Phones, SIMs and accounts in the linked group",
    "component_density": "Links in the group beyond the minimum that joins it",
    "hop1": "Applications linked directly", "hop2": "Applications linked through one other",
    "hop3plus": "Applications linked through two or more others",
    "component_people": "Different applicants in the linked group",
    "component_pins": "Different PIN codes per application in the group",
    "component_surname": "Share of the group with its commonest surname",
    "component_relations": "Kinds of identifier that hold the group together",
    "component_near_dup": "Share of the group with a near-copy of this identity",
    "component_1h": "Applications by the group in the last hour",
    "component_24h": "Applications by the group in 24 hours",
    "component_7d": "Applications by the group in 7 days",
    "component_span": "Days since the group's first application",
    "component_burstiness": "How bursty the group's activity is",
    "degree_centrality": "Degree centrality in the linked group",
    "betweenness": "Betweenness of this application",
    "pagerank": "PageRank in the linked group, relative to average",
    "bridge_entity": "How far its identifiers bridge separate parts of the group",
    "k_core": "K-core number", "community_apps": "Applications in its Louvain community",
    "community_density": "Density of its Louvain community",
    "community_entities": "Phones, SIMs and accounts in its Louvain community"}


def feature_text(name):
    if name in OTHER:
        return OTHER[name]
    rel, rest = name.split("_", 1)
    if rest.startswith("n_"):
        return "Different %s seen with this %s" % (PLURAL[rest[2:]], NOUN[rel])
    return ENTITY[rest].format(n=NOUN[rel])


TEXT = {f: feature_text(f) for f in FEATURES}   # fails at import if a feature has no wording
assert set(NOUN) == set(RELATIONS)
