"""Analyst ring view (Streamlit). Start it with:  python run.py --dashboard [--input FILE]"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
import xgboost as xgb  # noqa: E402

from linkguard import rings  # noqa: E402
from linkguard.data_io import SchemaError, read_applications  # noqa: E402
from linkguard.detector import Detector  # noqa: E402
from linkguard.entities import RELATIONS  # noqa: E402
from linkguard.features import FEATURES  # noqa: E402
from linkguard.wording import NOUN, TEXT  # noqa: E402

INK, MUTED, GRID, APP = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
COLOR = {"device": "#257de0", "sim": "#f47230", "account": "#00b894"}   # validated for all pairs
SYMBOL = {"device": "square", "sim": "diamond", "account": "triangle-up"}
LABEL = {"device": "Phone", "sim": "SIM", "account": "Payout account"}
MAX_DRAWN = 80
CHART = {"displayModeBar": False}


@st.cache_resource(show_spinner="Scoring applications and tracing links…")
def analyse(path, _stamp):
    rows = read_applications(path)
    det = Detector()
    return rows, det, det.run(rows)


def style(fig, height, **kw):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), plot_bgcolor="#ffffff",
                      paper_bgcolor="#ffffff", font=dict(color=INK, size=13),
                      hoverlabel=dict(bgcolor="#ffffff", font_color=INK), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def rupees(x):
    """Indian digit grouping: 16,45,000."""
    s = str(int(x))
    head, tail = s[:-3], s[-3:]
    while head:
        head, tail = head[:-2], head[-2:] + "," + tail
    return "₹" + tail


def short(key):
    return key.removeprefix("d_")[:6]


def describe_app(rows, scores, i):
    r = rows[i]
    return "<b>%s</b> %s<br>%s<br>₹%s · %s · PIN %s<br>Fraud score %.2f" % (
        r["application_id"], r["name"], r["ts"].replace("T", " "),
        r["amount"], r["channel"], r["pin_code"], scores[i])


def network(rows, res, apps):
    """Applications and the identifiers at least two of them share."""
    ent, g = res["graph"].entities, nx.Graph()
    g.add_nodes_from(apps)
    shared = {}
    for rel in RELATIONS:
        for k, m in ent.shared(apps, rel).items():
            shared[rel, k] = m
            g.add_edges_from(((rel, k), i) for i in m)
    pos = nx.spring_layout(g, seed=4, k=1.6 / np.sqrt(len(g)), iterations=150)
    fig = go.Figure()
    for rel in RELATIONS:
        x, y = [], []
        for (r, k), m in shared.items():
            if r == rel:
                for i in m:
                    x += [pos[r, k][0], pos[i][0], None]
                    y += [pos[r, k][1], pos[i][1], None]
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=COLOR[rel], width=1.2), opacity=0.5,
                        hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[pos[i][0] for i in apps], y=[pos[i][1] for i in apps], mode="markers",
                    name="Application", hoverinfo="text",
                    marker=dict(size=10, color=APP, line=dict(width=2, color="#ffffff")),
                    text=[describe_app(rows, res["scores"], i) for i in apps])
    for rel in RELATIONS:
        ks = [k for r, k in shared if r == rel]
        if ks:
            big = [len(shared[rel, k]) for k in ks]
            fig.add_scatter(
                x=[pos[rel, k][0] for k in ks], y=[pos[rel, k][1] for k in ks],
                mode="markers+text", name=LABEL[rel], hoverinfo="text", textposition="middle center",
                text=["%d" % n if n >= 4 else "" for n in big], textfont=dict(color=INK),
                hovertext=["<b>%s %s</b><br>shared by %d applications" % (LABEL[rel], short(k), n)
                           for k, n in zip(ks, big)],
                marker=dict(size=[min(34, 12 + 2.5 * n) for n in big], symbol=SYMBOL[rel],
                            color=COLOR[rel], line=dict(width=2, color="#ffffff")))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, 470, legend=dict(orientation="h", y=1.04, x=0, itemsizing="constant"))


def timeline(rows, res, apps):
    """One line per shared identifier, one mark per application that used it."""
    ent = res["graph"].entities
    lines = [(len(m), rel, k, m) for rel in RELATIONS for k, m in ent.shared(apps, rel).items()]
    lines = sorted(lines, key=lambda x: (-x[0], x[1], x[2]))[:12]
    lines.sort(key=lambda x: res["table"].ts[x[3]].min(), reverse=True)
    fig, seen = go.Figure(), set()
    for n, rel, k, m in lines:
        m = sorted(m, key=res["table"].rank.__getitem__)
        fig.add_scatter(
            x=[rows[i]["ts"] for i in m], y=["%s %s" % (LABEL[rel], short(k))] * n,
            mode="lines+markers", name=LABEL[rel], legendgroup=rel, showlegend=rel not in seen,
            line=dict(color=COLOR[rel], width=2), hoverinfo="text",
            marker=dict(size=10, symbol=SYMBOL[rel], color=COLOR[rel],
                        line=dict(width=1, color="#ffffff")),
            text=[describe_app(rows, res["scores"], i) for i in m])
        seen.add(rel)
    fig.update_yaxes(type="category", showgrid=False)
    return style(fig, 110 + 30 * len(lines),
                 legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0))


def contributions(det, res, i):
    """SHAP values of the application model (exact TreeSHAP, built into XGBoost)."""
    c = det.app_model.booster.predict(
        xgb.DMatrix(res["X"][i:i + 1].astype(np.float32)), pred_contribs=True)[0][:-1]
    top = [k for k in np.argsort(-np.abs(c)) if abs(c[k]) > 0.01][:8][::-1]
    fig = go.Figure(go.Bar(
        x=[c[k] for k in top], y=[TEXT[FEATURES[k]] for k in top], orientation="h",
        marker=dict(color=["#ec4647" if c[k] > 0 else "#257de0" for k in top], cornerradius=4),
        customdata=[res["X"][i, k] for k in top],
        hovertemplate="%{y}<br>value %{customdata:.2f}<br>effect %{x:+.2f}<extra></extra>"))
    fig.update_yaxes(automargin=True, showgrid=False)
    fig.update_xaxes(zeroline=True, zerolinecolor=MUTED, title="Lowers risk  ←  effect on score (log-odds)  →  Raises risk")
    return style(fig, 340, bargap=0.35)


def direct_links(rows, res, i):
    """The applications that share an identifier with this one."""
    ent, out = res["graph"].entities, []
    for rel in RELATIONS:
        k = ent.keys[rel][i]
        others = [j for j in ent.members[rel].get(k, []) if j != i]
        if others:
            names = len({res["table"].person[j] for j in others} - {res["table"].person[i]})
            before = sum(res["table"].rank[j] < res["table"].rank[i] for j in others)
            out.append("The same %s appears on **%d other application%s** (%d before this one), "
                       "from %d other applicant%s." % (NOUN[rel], len(others), "s"[:len(others) > 1],
                                                       before, names, "s"[:names != 1]))
    return out


def ring_table(rows, res):
    out, by_ring = [], {}
    for i, g in enumerate(res["ring_ids"]):
        if g:
            by_ring.setdefault(g, []).append(i)
    for g, apps in sorted(by_ring.items()):
        apps.sort(key=res["table"].rank.__getitem__)
        ent = res["graph"].entities
        out.append({"Ring": g, "Risk": res["ring_risk"][g], "Applications": len(apps),
                    "Shared phones": len(ent.shared(apps, "device")),
                    "Shared SIMs": len(ent.shared(apps, "sim")),
                    "Shared accounts": len(ent.shared(apps, "account")),
                    "Loan value (₹)": int(res["table"].amount[apps].sum()),
                    "First seen": rows[apps[0]]["ts"][:10], "Last seen": rows[apps[-1]]["ts"][:10]})
    return pd.DataFrame(out), by_ring


def main():
    st.set_page_config(page_title="LinkGuard AI", layout="wide")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).resolve().parents[2] / "testcases" / "applications.csv"
    try:
        rows, det, res = analyse(str(path), os.path.getmtime(path))
    except (OSError, SchemaError) as e:
        st.error("Cannot read %s: %s" % (path, e))
        return
    st.title("LinkGuard AI: ring view")
    if not rows:
        st.info("The input file has no applications.")
        return
    flag = det.config["flag_threshold"]
    table, by_ring = ring_table(rows, res)
    flagged = res["scores"] >= flag
    in_ring = np.array([bool(g) for g in res["ring_ids"]])
    for col, (k, v) in zip(st.columns(5), (
            ("Applications", format(len(rows), ",")), ("Flagged for review", "%d" % flagged.sum()),
            ("Suspected rings", "%d" % len(by_ring)),
            ("Rings with risk ≥ 0.9", "%d" % (table["Risk"] >= 0.9).sum() if len(table) else "0"),
            ("Loan value in rings", "₹%.1f lakh" % (res["table"].amount[in_ring].sum() / 1e5)))):
        col.metric(k, v)
    explorer, overview = st.tabs(["Rings", "All applications"])

    with explorer:
        if table.empty:
            st.info("No suspected rings in this file.")
        else:
            st.caption("Select a row to inspect that ring.")
            pick = st.dataframe(
                table, hide_index=True, on_select="rerun", selection_mode="single-row",
                height=min(320, 38 + 35 * len(table)), key="rings", column_config={
                    "Risk": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                    "Loan value (₹)": st.column_config.NumberColumn(format="localized")})
            chosen = pick.selection.rows
            show_ring(rows, det, res, table, by_ring, table["Ring"][chosen[0] if chosen else 0])

    with overview:
        st.subheader("Fraud scores")
        counts, edges = np.histogram(res["scores"], bins=np.linspace(0, 1, 26))
        fig = go.Figure(go.Bar(
            x=(edges[:-1] + edges[1:]) / 2, y=counts, marker=dict(color="#257de0", cornerradius=4),
            customdata=np.stack([edges[:-1], edges[1:]], 1),
            hovertemplate="Score %{customdata[0]:.2f} to %{customdata[1]:.2f}<br>"
                          "%{y} applications<extra></extra>"))
        fig.update_yaxes(type="log", title="Applications (log scale)", dtick=1)
        fig.update_xaxes(title="Fraud score", showgrid=False)
        st.plotly_chart(style(fig, 280, bargap=0.08), config=CHART)
        st.caption("Applications scoring %.3f or more are flagged. On development data that line "
                   "sent 2%% of legitimate applications to review." % flag)
        only = st.checkbox("Flagged only", value=True)
        df = pd.DataFrame(rows)[["application_id", "ts", "name", "pin_code", "amount", "channel"]]
        df.insert(1, "score", res["scores"])
        df.insert(2, "ring", res["ring_ids"])
        st.dataframe((df[flagged] if only else df).sort_values("score", ascending=False),
                     hide_index=True, height=360)


def show_ring(rows, det, res, table, by_ring, g):
    apps = by_ring[g]
    t = table.set_index("Ring").loc[g]
    st.subheader("%s: %d linked applications for %s" % (
        g, len(apps), rupees(t["Loan value (₹)"])))
    st.markdown("\n".join("- " + s for s in rings.evidence(res["table"], res["graph"], apps)))
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("**How the applications connect**")
        drawn = sorted(sorted(apps, key=lambda i: -res["graph"].g.degree(i))[:MAX_DRAWN],
                       key=res["table"].rank.__getitem__)
        st.plotly_chart(network(rows, res, drawn), config=CHART)
        st.caption("Numbers show how many applications share that identifier.")
        if len(apps) > MAX_DRAWN:
            st.caption("Showing the %d best-connected of %d applications." % (MAX_DRAWN, len(apps)))
    with right:
        st.markdown("**When each shared identifier was used**")
        st.plotly_chart(timeline(rows, res, apps), config=CHART)
        st.caption("Each mark is one application. The 12 busiest identifiers are shown.")
    st.markdown("**Why one application was flagged**")
    order = sorted(apps, key=lambda i: -res["scores"][i])
    i = st.selectbox("Application", order, label_visibility="collapsed", format_func=lambda i:
                     "%s · %s · score %.2f" % (rows[i]["application_id"], rows[i]["name"],
                                               res["scores"][i]))
    a, b = st.columns([2, 3], gap="large")
    with a:
        for s in direct_links(rows, res, i):
            st.markdown("- " + s)
        if not res["history"][i]:
            st.markdown("- Nothing earlier was linked to it when it arrived, so its own score is "
                        "low. It is in this ring because of later applications.")
        st.caption("The score uses only what was known when the application arrived. "
                   "Ring membership looks back over the whole file.")
    with b:
        st.plotly_chart(contributions(det, res, i), config=CHART)
    with st.expander("Applications in this ring"):
        df = pd.DataFrame([rows[i] for i in apps])
        df.insert(1, "score", [res["scores"][i] for i in apps])
        st.dataframe(df, hide_index=True)


if __name__ == "__main__":
    main()
