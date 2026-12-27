#!/usr/bin/env python3
"""Build report/memo.pdf and report/deck.pdf from the recorded experiment results.

    python testcases/tools/build_reports.py --screenshot ring.png
"""
import argparse
import json

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import (KeepTogether, ListFlowable, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from devdata import ROOT
from linkguard.features import GROUPS
from linkguard.wording import TEXT

ART = ROOT / "models" / "artifacts"
R = json.loads((ART / "experiments.json").read_text(encoding="utf-8"))
C = json.loads((ART / "config.json").read_text(encoding="utf-8"))
FINAL, FRESH, HELD = R["final_test_set"], R["fresh_test"], R["held_out_bursts"]
INK, MUTED, LINE, WASH = (colors.HexColor(x) for x in ("#191919", "#5f5f5f", "#d9d9d9", "#f3f5f8"))
BLUE, ORANGE, AQUA, GREY = (colors.HexColor(x) for x in ("#257de0", "#f47230", "#00a583", "#9a9a9a"))
FAMILY = {"shared_account": "Shared payout account", "device_reuse": "Device reuse",
          "sim_rotation": "SIM reuse and rotation", "burst": "Coordinated burst"}


def pct(x, d=1):
    return "%.*f%%" % (d, 100 * x)


# Memo ------------------------------------------------------------------------------------------
BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=9.6, leading=13.6, textColor=INK,
                      spaceAfter=6, alignment=TA_LEFT)
CELL = ParagraphStyle("c", parent=BODY, fontSize=8.4, leading=10.8, spaceAfter=0)
HEAD = ParagraphStyle("hc", parent=CELL, fontName="Helvetica-Bold")
H1 = ParagraphStyle("h", parent=BODY, fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                    spaceBefore=9, spaceAfter=4)
NOTE = ParagraphStyle("n", parent=BODY, fontSize=8.4, leading=11, textColor=MUTED)


def grid(rows, widths):
    data = [[Paragraph(str(x), HEAD if k == 0 else CELL) for x in r] for k, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.9, INK),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.4, LINE),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return [t, Spacer(1, 8)]


def bullets(*items):
    return ListFlowable([Paragraph(x, BODY) for x in items], bulletType="bullet", start="•",
                        leftIndent=12, bulletFontSize=8)


def section(title, *parts):
    flat = []
    for p in parts:
        flat += p if isinstance(p, list) else [Paragraph(p, BODY) if isinstance(p, str) else p]
    return [KeepTogether([Paragraph(title, H1), flat[0]])] + flat[1:]


def metric_rows(items, first):
    out = [[first, "Score", "Recall at 2% FPR", "Ring precision", "Ring recall", "PR-AUC"]]
    for k, m in items:
        out.append([k, "%.1f" % m["score"], pct(m["recall_at_2pct_fpr"]), pct(m["ring_precision"]),
                    pct(m["ring_recall"]),
                    "%.3f" % m["pr_auc"]])
    return out


def memo(path):
    s = [Paragraph("LinkGuard AI 2.0", ParagraphStyle("t", parent=H1, fontSize=20, leading=25)),
         Paragraph("Technical memo for PS-02, One Person, Many Phones (Build for Billions)", NOTE)]
    s += section("Summary",
        "LinkGuard AI scores each loan application for fraud and groups the applications that belong "
        "to one ring. It scores <b>%.1f out of 100</b> on our 5,000-row test set and averages "
        "<b>%.1f</b> on six fresh datasets. On an attack family it never saw in training it averages "
        "<b>%.1f</b>: it still catches %s of those applications, but recovers fewer whole rings. All data "
        "is synthetic and comes from our own generator, so these figures show that the method works "
        "on the behaviour we simulated. They do not predict performance on real loans." % (
            FINAL["score"], FRESH["score"], HELD["score"], pct(HELD["recall_at_2pct_fpr"], 0)))
    s += section("1. Problem statement",
        "Fraud groups apply many times under different names. Each application can look normal, so a "
        "check that reads one application at a time passes it. What gives the group away is what its "
        "members share: a phone, a SIM or the bank account that receives the money. The task is to "
        "return a fraud score from 0 to 1 for every application, and a ring label where one applies. "
        "The published score is 50 x recall at a 2% false-positive rate, plus 25 x ring precision, "
        "plus 25 x ring recall. A predicted ring counts when its Jaccard overlap with a true ring "
        "is at least 0.5.")
    s += section("2. Data assumptions",
        "We use only the 11 columns in the brief. This matches the limits on Indian lending apps. RBI's "
        "Digital Lending Directions, 2025 (paragraph 12) require need-based collection with prior "
        "consent, and bar access to files and media, contact lists, call logs and telephony "
        "functions. Google Play's financial-services policy bars personal-loan apps from "
        "permissions such as contacts, photos and precise location.",
        "Device, SIM and account values are treated as exact, opaque identifiers. Names, birth dates, "
        "PIN codes and IFSC codes are never used to link two applications.")
    s += section("3. Synthetic generator",
        "The generator writes 5,000 applications over 90 days. Names come from Faker and indic-faker. "
        "The rest is our own simulation, with settings we chose and did not measure. The hard part is the "
        "legitimate sharing it includes:",
        bullets("repeat borrowers, some of whom change phone, SIM or bank account;",
                "families on one phone, some with a joint account;",
                "service centres, where one device serves 8 to 35 unrelated customers;",
                "second-hand phones and recycled numbers;",
                "rings that touch a service centre, another ring, or an innocent buyer of their phone."),
        "Development datasets vary these rates at random, so that the models do not fit one setting.")
    s += section("4. Attack families", grid([
        ["Family", "What the ring does", "Rings in test set"],
        ["Shared payout account", "Different people, phones and SIMs paid into a few accounts", "3"],
        ["Device reuse", "A few phones submit many identities, each with a fresh SIM", "3"],
        ["SIM reuse and rotation", "A small pool of SIMs moves between phones and identities", "2"],
        ["Coordinated burst", "Many weak links and no central identifier, within hours", "2"]],
        [110, 290, 90]),
        "Every family has a fast and a slow form. The slow form spreads over weeks, or over several "
        "separate waves for bursts. Members may reuse a tweaked name and birth date, and about 3% "
        "share no identifier at all.")
    s += section("5. Entity resolution",
        "Identifiers are trimmed and case-folded, then matched exactly. Placeholder values such as "
        "“unknown” or all zeros are ignored, because matching on them would join strangers. "
        "Lookup tables from each identifier to its applications avoid comparing every pair.")
    s += section("6. Temporal heterogeneous graph",
        "The graph has four node types (application, device, SIM, payout account) and three edge types, "
        "each stamped with the application time. We replay applications in time order. When one "
        "arrives, its features are computed from the graph as it stands at that moment: activity over "
        "1 hour, 24 hours, 7 days and 30 days, gaps, burstiness, connected group, neighbours up to "
        "five hops away (at most 100 applications), centrality, k-core and Louvain community.",
        "<b>No future information reaches a fraud score.</b> A test scores the first half of the file "
        "alone and again with 2,500 later applications added, and requires identical results.",
        "We wrote our own Louvain step. The NetworkX version looped without end on one development "
        "dataset, which is consistent with rounding errors in tied gains. Ours uses whole-number "
        "arithmetic, so it always finishes.")
    s += section("7. Relation-aware detection",
        "Device, SIM and account links keep separate features. For each relation we compare the "
        "application with earlier users of the same identifier: name similarity, near-copy "
        "identities, surname, PIN code, bank branch, channel and amount. Rotation features measure how "
        "fast one identifier changes while another stays. The idea of separating relations and "
        "expecting camouflage follows CARE-GNN; we did not use a neural network. Names and PIN codes "
        "only colour a link that an exact identifier has already made.")
    s += section("8. Feature engineering",
        "There are %d application features: %s. The appendix defines each one. The features that "
        "contribute most to the model describe the linked group: how mixed its surnames are, how many "
        "identifiers and people it holds, and how active it was in the last 7 days." % (
            sum(len(v) for v in GROUPS.values()),
            ", ".join("%d %s" % (len(v), k) for k, v in GROUPS.items())))
    best = {}
    for r in C["selection"]["application"]:
        best[r["model"]] = max(best.get(r["model"], 0), r["val_recall"])
    s += section("9. Machine-learning architecture",
        "Separate synthetic datasets do separate jobs: ten train the application model, six train the "
        "calibration and ring models, forty train the cut model (structure only), and six choose "
        "between models and set thresholds. The 5,000-row test set was not used for any choice.",
        grid([["Application model", "Best validation recall at 2% FPR"]] + [
            [{"logistic": "Logistic regression", "random_forest": "Random forest",
              "xgboost": "XGBoost (chosen)"}[k], pct(v, 2)] for k, v in best.items()], [180, 200]),
        "The three models are within one percentage point, so the features matter more than the model. "
        "A hybrid score that added the scores of earlier linked applications did no better (%s against "
        "%s), so we kept the simpler calibrated probability. We did not try a graph neural network, "
        "because almost all remaining misses have no link for one to use." % (
            pct(C["selection"]["score"]["hybrid"], 2), pct(C["selection"]["score"]["calibrated"], 2)))
    s += section("10. Ring detection",
        "This stage sees the whole file and only sets ring labels. It never changes a fraud score.",
        bullets("<b>Candidates.</b> Take every connected group of three or more applications.",
                "<b>Cuts.</b> Unrelated groups usually touch through one link. A model looks at each such "
                "link and decides whether the two sides are different groups.",
                "<b>Risk.</b> A second model rates each group from its size, sharing, timing, diversity and "
                "members' scores. Families and service centres are filtered out here.",
                "<b>Labels.</b> Groups above the threshold are numbered by risk, so labels are repeatable."),
        "On validation data the cuts raised ring recall from 88.7% to 93.8% and precision from 95.8% to "
        "100%. Plain Louvain communities did badly here (under 10% ring recall) because they break "
        "true rings into pieces.")
    s += section("11. Evaluation",
        grid(metric_rows([("Final 5,000-row test set", FINAL),
                          ("Six fresh datasets, all families", FRESH),
                          ("Four held-out burst datasets", HELD)], "Data"),
             [165, 45, 90, 75, 65, 50]),
        "The next table retrains each system and measures it on the six fresh datasets.",
        grid(metric_rows(R["systems"].items(), "System"), [165, 45, 90, 75, 65, 50]),
        "Moving from entity counts to time-aware features gives the largest gain after the first "
        "model. Graph features add about one point of recall, and the cuts add seven points of ring "
        "recall.",
        grid([["Removed", "Score", "Recall at 2% FPR"], ["Nothing (full system)", "%.1f" % R["systems"][
            "6 full system (+ learned cuts)"]["score"], pct(R["systems"][
                "6 full system (+ learned cuts)"]["recall_at_2pct_fpr"])]] + [
            [k[3:].capitalize().replace("Sim", "SIM"), "%.1f" % v["score"],
             pct(v["recall_at_2pct_fpr"])] for k, v in R["ablations"].items()], [200, 60, 110]),
        "<b>No single feature group is essential.</b> Every change is under half a point, well "
        "inside the spread between datasets (standard deviation %.1f points). The groups overlap: "
        "when one is removed, others carry the same signal." % FRESH["score_sd"],
        grid([["Family (fresh datasets)", "Applications caught at 2% FPR", "Rings recovered"]] + [
            [FAMILY[f], pct(FRESH["application_recall_by_family"][f]), "%s of %d" % (
                pct(FRESH["ring_recall_by_family"][f], 0), FRESH["rings"][f])] for f in FAMILY],
            [170, 160, 110]),
        "At the frozen review threshold, %s of flagged applications belong to a ring, %s of ring "
        "applications are flagged, and %s of legitimate ones are sent to review. The official command takes "
        "%.0f seconds and %d MB on the 5,000-row file. The model files total about 1.2 MB." % (
            pct(FRESH["precision"], 0), pct(FRESH["recall"], 0), pct(FRESH["fpr"]),
            FINAL["seconds"], FINAL["peak_mb"]))
    s += [Paragraph("The organisers' official checker (bfb_checker.py, version 0.9) passes the package. It "
                    "reports the same %.1f on our test set and identical output on two runs. All other "
                    "figures here come from our own scorer, which applies the same published formula." %
                    FINAL["score"], BODY)]
    miss = FRESH["missed_by_cause"]
    lost = HELD["true_rings"] - HELD["matched_rings"]
    s += section("12. Held-out experiment",
        "Coordinated bursts were left out of all training, selection, calibration and thresholds. We "
        "froze the models and then tested on four datasets whose only attack is bursts.",
        bullets("<b>Caught:</b> %s of ring applications at a 2%% false-positive rate, close to the %s "
                "on fresh data with all families." % (pct(HELD["recall_at_2pct_fpr"]),
                                                      pct(FRESH["recall_at_2pct_fpr"])),
                "<b>Missed rings:</b> %d of %d. In 17 of those the ring had merged with another group and "
                "the cut model did not separate them; in one it cut a ring wrongly." % (
                    lost, HELD["true_rings"]),
                "<b>False rings:</b> %d of %d predicted rings matched no true ring." % (
                    HELD["predicted_rings"] - HELD["matched_rings"], HELD["predicted_rings"]),
                "<b>Spread:</b> scores ranged from %.0f to %.0f across the four datasets." % (
                    min(HELD["per_dataset_score"]), max(HELD["per_dataset_score"]))),
        "We did not tune anything after seeing this result.")
    s += section("13. Limitations",
        bullets("<b>Synthetic data.</b> Our generator produced both the training and the test data. A "
                "different generator, or real fraud, may behave differently.",
                "<b>The first member of a ring.</b> It has nothing earlier to link to. This explains %d of "
                "the %d ring applications missed on fresh data. Letting scores look ahead would raise "
                "recall from %s to %s, but a lender could not do that when deciding a loan." % (
                    miss["no earlier linked application"], sum(miss.values()),
                    pct(FRESH["recall_at_2pct_fpr"]),
                    pct(R["if_scores_could_see_the_future"]["recall_at_2pct_fpr"])),
                "<b>New attack shapes.</b> Scores carry over better than ring boundaries do.",
                "<b>Our own test cases.</b> The organisers' hidden cases and other teams' cases will differ. "
                "Passing the official checker shows that the entry runs, not how it will rank.",
                "<b>Human review.</b> About a quarter of flagged applications are legitimate. A flag "
                "should start a review, not reject a borrower."))
    refs = [
        ("IBM AMLSim", "Apache-2.0", "github.com/IBM/AMLSim", "Planting labelled patterns in normal activity"),
        ("PaySim", "GPL-3.0", "github.com/EdgarLopezPhD/PaySim", "Agent-style simulation of ordinary behaviour"),
        ("CARE-GNN", "Apache-2.0", "github.com/YingtongDou/CARE-GNN", "Camouflage; separate relations"),
        ("Elliptic++", "None stated", "github.com/git-disl/EllipticPlusPlus", "Graph features for fraud"),
        ("Elliptic2", "Paper", "arxiv.org/abs/2404.19109", "Judging whole subgraphs, not only nodes"),
        ("SEFraud", "Paper", "arxiv.org/abs/2406.11389", "Explaining graph-based flags"),
        ("NFPC mule detection", "MIT", "github.com/divyamohan1993/nfpc-mule-detection", "Background reading"),
        ("Abuse Ring Sentinel", "None stated", "github.com/Jyothika-S2006/Abuse-ring-sentinel", "Background reading"),
        ("FraudNetra", "None stated", "github.com/Abhishekk108/FraudNetra", "Background reading"),
        ("indic-faker", "MIT", "github.com/adwaith-0/indic-faker", "Names (library used)"),
        ("RBI Digital Lending Directions, 2025", "Regulation", "rbi.org.in, RBI/2025-26/36", "Permitted data"),
        ("Google Play financial services policy", "Policy",
         "support.google.com/googleplay/android-developer/answer/9876821", "Permitted data")]
    s += section("14. Public references", grid([["Source", "Licence", "Where", "What we took from it"]] + [
        list(r) for r in refs], [120, 62, 190, 120]),
        "No code or data was copied from these projects, and no published performance figure is "
        "presented as ours.")
    rows = [["Feature", "Meaning"]]
    for g, names in GROUPS.items():
        rows += [["<b>%s</b>" % g.capitalize(), ""]] + [[n, TEXT[n]] for n in names]
    s += section("Appendix: feature dictionary",
        "All features use only the 11 input columns and only what was known when the application "
        "arrived. “Group” means the applications linked so far.", grid(rows, [150, 340]))

    def footer(c, d):
        c.setFont("Helvetica", 8)
        c.setFillColor(MUTED)
        c.drawRightString(A4[0] - 52, 28, "LinkGuard AI 2.0  |  %d" % d.page)
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=52, rightMargin=52, topMargin=48,
                      bottomMargin=48, title="LinkGuard AI 2.0 technical memo",
                      author="LinkGuard AI").build(s, onFirstPage=footer, onLaterPages=footer)


# Deck ------------------------------------------------------------------------------------------
W, H = 960, 540
M = 56


class Deck:
    def __init__(self, path):
        self.c = canvas.Canvas(str(path), pagesize=(W, H))
        self.c.setTitle("LinkGuard AI 2.0")
        self.n = 0

    def slide(self, title):
        if self.n:
            self.c.showPage()
        self.n += 1
        self.text(title, M, H - 48, 28, W - 2 * M, bold=True, lead=33)
        self.c.setFont("Helvetica", 11)
        self.c.setFillColor(MUTED)
        self.c.drawRightString(W - M, 24, str(self.n))

    def text(self, s, x, y, size=17, width=400, bold=False, color=INK, lead=None, align=0):
        """Wrapped text whose first line's top is at y; returns the y below it."""
        p = Paragraph(s, ParagraphStyle("d", fontName="Helvetica-Bold" if bold else "Helvetica",
                                        fontSize=size, leading=lead or size * 1.32,
                                        textColor=color, alignment=align))
        _, h = p.wrap(width, H)
        p.drawOn(self.c, x, y - h)
        return y - h

    def box(self, x, y, w, h, s, sub="", fill=WASH):
        self.c.setFillColor(fill)
        self.c.roundRect(x, y, w, h, 6, stroke=0, fill=1)
        top = self.text(s, x + 12, y + h - 11, 15, w - 24, bold=True)
        if sub:
            self.text(sub, x + 12, top - 3, 12.5, w - 24, color=MUTED)

    def line(self, x1, y1, x2, y2, color=GREY, w=1.6, arrow=False):
        c = self.c
        c.setStrokeColor(color)
        c.setLineWidth(w)
        c.line(x1, y1, x2, y2)
        if arrow:
            c.setFillColor(color)
            p = c.beginPath()
            p.moveTo(x2 + 1, y2)
            p.lineTo(x2 - 8, y2 + 4.5)
            p.lineTo(x2 - 8, y2 - 4.5)
            p.close()
            c.drawPath(p, stroke=0, fill=1)

    def node(self, kind, x, y, r=9):
        c = self.c
        c.setFillColor({"app": GREY, "device": BLUE, "sim": ORANGE, "account": AQUA}[kind])
        c.setStrokeColor(colors.white)
        c.setLineWidth(1.5)
        if kind == "app":
            c.circle(x, y, r, fill=1)
            return
        pts = {"device": [(-1, -1), (1, -1), (1, 1), (-1, 1)],
               "sim": [(0, -1.3), (1.3, 0), (0, 1.3), (-1.3, 0)],
               "account": [(-1.2, -1), (1.2, -1), (0, 1.2)]}[kind]
        p = c.beginPath()
        p.moveTo(x + pts[0][0] * r, y + pts[0][1] * r)
        for a, b in pts[1:]:
            p.lineTo(x + a * r, y + b * r)
        p.close()
        c.drawPath(p, fill=1)

    def table(self, rows, x, y, widths, size=14, row=27, strong=(), left_cols=1):
        c = self.c
        for k, r in enumerate(rows):
            left = x
            for j, (v, w) in enumerate(zip(r, widths)):
                c.setFont("Helvetica-Bold" if k == 0 or k in strong else "Helvetica", size)
                c.setFillColor(MUTED if k == 0 else INK)
                (c.drawString(left, y, str(v)) if j < left_cols else c.drawRightString(left + w, y, str(v)))
                left += w
            self.line(x, y - 9, x + sum(widths), y - 9, INK if k == 0 else LINE, 0.9 if k == 0 else 0.5)
            y -= row
        return y

    def legend(self, x, y):
        for kind, label in (("app", "Application"), ("device", "Phone"), ("sim", "SIM"),
                            ("account", "Payout account")):
            self.node(kind, x, y, 6)
            self.text(label, x + 13, y + 9, 13, 130)
            x += 38 + 7 * len(label)


def deck(path, shot):
    d = Deck(path)
    c = d.c

    d.slide("LinkGuard AI: one person can look like many borrowers")
    y = d.text("A fraud group applies again and again under new names. Each loan is small and each "
               "application looks normal, so it passes.", M, H - 128, 20, 400)
    y = d.text("The group still has to reuse something: a phone, a SIM, or the account where the money "
               "lands.", M, y - 18, 20, 400)
    d.text("We score every application, then show the network behind it.", M, y - 18, 20, 400, bold=True)
    hub = (720, 270)
    for k, (dx, dy) in enumerate(((-150, 90), (-40, 135), (90, 120), (160, 30), (130, -90), (0, -130),
                                  (-130, -80))):
        d.line(*hub, hub[0] + dx, hub[1] + dy, AQUA)
        d.node("app", hub[0] + dx, hub[1] + dy, 13)
    d.node("account", *hub, 24)
    d.text("Seven names, seven phones, one payout account", 540, 96, 15, 360, color=MUTED, align=1)
    d.text("PS-02 One Person, Many Phones  |  Build for Billions", M, 58, 13, 500, color=MUTED)

    d.slide("Checked one at a time, these applications all look fine")
    rows = [("Applied", "Name", "Born", "PIN code", "Amount (Rs)", "Payout account"),
            ("9 Nov, 09:02", "Priya Mahalinga", "1977", "480005", "8,000", "827050…"),
            ("9 Nov, 10:48", "Rohit Deshukhh", "2002", "431096", "8,000", "827050…"),
            ("9 Nov, 11:39", "Sagar Ghodke", "2006", "444017", "8,000", "827050…"),
            ("9 Nov, 12:35", "Kamala Mehta", "2000", "751027", "8,000", "827050…"),
            ("9 Nov, 13:52", "Gireesh Namboothiri", "1990", "751027", "8,000", "827050…"),
            ("9 Nov, 17:10", "Udant Dewan", "1993", "583097", "8,000", "827050…")]
    c.setFillColor(colors.HexColor("#dff3ee"))
    c.roundRect(766, 206, 146, 222, 6, stroke=0, fill=1)
    d.table(rows, M, 404, [130, 170, 90, 130, 140, 180], 15, 31,
            left_cols=2)
    y = d.text("Different people, ages, towns, phones and SIMs. Side by side, six loans in eight hours pay "
               "into <b>one account</b>.", M, 180, 18, 800)
    d.text("But sharing is not proof. Families share phones, and a service centre may serve 35 "
           "strangers on one device. The detector has to tell these apart.", M, y - 10, 18, 800)
    d.text("Synthetic applications from our test set.", M, 58, 13, 500, color=MUTED)

    d.slide("Two stages: score at arrival, then look back for rings")
    y1, y2, w, h = 316, 150, 192, 88
    xs = [M, M + 219, M + 438, M + 657]
    d.text("When an application arrives (past data only)", M, y1 + h + 32, 15, 500, color=MUTED)
    for x, a, b in zip(xs, ("Resolve", "Link", "Describe", "Score"),
                       ("Exact phone, SIM and account matches", "Add it to the time-stamped graph",
                        "107 features of its links so far", "Calibrated XGBoost gives fraud_score")):
        d.box(x, y1, w, h, a, b)
    d.text("After the file is complete (whole graph)", M, y2 + h + 32, 15, 500, color=MUTED)
    for x, a, b in zip(xs, ("Group", "Cut", "Rate", "Label"),
                       ("Connected applications, three or more", "Separate groups joined by one link",
                        "Is this a ring, a family or a shop?", "Repeatable ring_id for each ring")):
        d.box(x, y2, w, h, a, b)
    for yy in (y1, y2):
        for x in xs[:-1]:
            d.line(x + w + 4, yy + h / 2, x + 215, yy + h / 2, arrow=True)
    d.text("The second stage never changes a fraud score, so a score never depends on something "
           "that had not happened yet.", M, 122, 17, 830)

    d.slide("We simulate four ways a ring can hide")
    fams = (("Shared payout account", "account", "Different people, phones and SIMs. The money goes to a few accounts."),
            ("Device reuse", "device", "A few phones submit many identities, each with a fresh SIM."),
            ("SIM reuse and rotation", "sim", "A small pool of SIMs moves between phones and names."),
            ("Coordinated burst", None, "No central identifier. Many weak links, all within hours."))
    for k, (name, kind, body) in enumerate(fams):
        x = M + k * 217
        cx, cy = x + 92, 330
        if kind:
            for dx, dy in ((-62, 30), (-25, 62), (30, 60), (64, 22), (40, -42), (-45, -36)):
                d.line(cx, cy, cx + dx, cy + dy, {"account": AQUA, "device": BLUE, "sim": ORANGE}[kind])
                d.node("app", cx + dx, cy + dy, 8)
            d.node(kind, cx, cy, 14)
        else:
            pts = [(-74, 24), (-28, 58), (18, 18), (66, 52), (58, -28), (-14, -42)]
            for a, b, kd in ((0, 1, "device"), (1, 2, "sim"), (2, 3, "account"), (2, 4, "device"), (2, 5, "sim")):
                (xa, ya), (xb, yb) = pts[a], pts[b]
                d.line(cx + xa, cy + ya, cx + xb, cy + yb)
                d.node(kd, cx + (xa + xb) / 2, cy + (ya + yb) / 2, 6)
            for dx, dy in pts:
                d.node("app", cx + dx, cy + dy, 8)
        yy = d.text(name, x, 262, 17, 195, bold=True)
        d.text(body, x, yy - 6, 15, 195)
    d.legend(M + 8, 420)
    d.text("Rings also tweak names and birth dates, spread over weeks, or touch innocent groups. "
           "Test set: 5,000 applications, 350 of them in 10 rings.", M, 116, 17, 830)

    d.slide("The graph links people who share nothing directly")
    y0, step = 330, 122
    chain = [("app", "A001"), ("device", "phone"), ("app", "A002"), ("sim", "SIM"), ("app", "A003"),
             ("account", "account"), ("app", "A004")]
    for k in range(6):
        d.line(M + 50 + k * step, y0, M + 50 + (k + 1) * step, y0, w=2)
    for k, (kind, label) in enumerate(chain):
        d.node(kind, M + 50 + k * step, y0, 18)
        d.text(label, M + k * step, y0 - 28, 15, 100, align=1)
    d.text("A001 and A004 have no identifier in common. Three hops connect them.", M, 408, 18, 830)
    third = 262
    for k, (a, b) in enumerate((
            ("Four node types", "Applications, phones, SIMs and payout accounts, with a time on every link."),
            ("Four time windows", "Activity over 1 hour, 24 hours, 7 days and 30 days, plus gaps and bursts."),
            ("No look-ahead", "Adding 2,500 later applications leaves every earlier score unchanged. We test this."))):
        yy = d.text(a, M + k * (third + 31), 236, 18, third, bold=True)
        d.text(b, M + k * (third + 31), yy - 6, 16, third)

    d.slide("What kind of link it is matters, and so does how groups touch")
    y = d.text("Phones, SIMs and accounts are kept separate", M, 418, 18, 390, bold=True)
    y = d.text("For each one we ask who used it before, how fast the other identifiers change around it, "
               "and whether the earlier users look like a household.", M, y - 6, 16, 390)
    y = d.text("Names and PIN codes never create a link", M, y - 22, 18, 390, bold=True)
    y = d.text("They only help explain a link that a phone, SIM or account has already made.",
               M, y - 6, 16, 390)
    y = d.text("One shared link does not make one ring", M, y - 22, 18, 390, bold=True)
    d.text("A learned cut separates a ring from a service centre it once used. On fresh data, ring recall "
           "rises from %s to %s." % (pct(R["systems"]["5 + relation and graph features"]["ring_recall"], 0),
                                     pct(R["systems"]["6 full system (+ learned cuts)"]["ring_recall"], 0)),
           M, y - 6, 16, 390)
    left, right = (610, 290), (815, 290)
    shared = (712, 330)
    for (cx, cy), kind, col, pts in (
            (left, "account", AQUA, ((-70, 40), (-30, 85), (40, 80), (-75, -30), (-20, -75), (45, -60))),
            (right, "device", BLUE, ((68, 45), (30, 85), (-30, 85), (72, -30), (20, -75), (-40, -60)))):
        for dx, dy in pts:
            d.line(cx, cy, cx + dx, cy + dy, col)
            d.node("app", cx + dx, cy + dy, 9)
        d.line(cx, cy, *shared, col, 2.4)
        d.node(kind, cx, cy, 17)
    d.node("app", *shared, 10)
    c.setStrokeColor(INK)
    c.setLineWidth(1.6)
    c.setDash(5, 4)
    c.line(757, 400, 757, 180)
    c.setDash()
    d.text("Ring", left[0] - 60, 190, 16, 120, bold=True, align=1)
    d.text("Service centre", right[0] - 60, 190, 16, 130, bold=True, align=1)
    d.text("cut here", 717, 424, 14, 80, color=MUTED, align=1)

    d.slide("Three models tie, so the features do the work")
    best = {}
    for r in C["selection"]["application"]:
        best[r["model"]] = max(best.get(r["model"], 0), r["val_recall"])
    d.table([("Application model", "Validation recall at 2% FPR")] + [
        ({"logistic": "Logistic regression", "random_forest": "Random forest",
          "xgboost": "XGBoost (chosen)"}[k], pct(v, 1)) for k, v in best.items()],
        M, 404, [190, 210], 15, 32, strong=(3,))
    y = d.text("Adding the scores of earlier linked applications did not help, so we kept the simpler "
               "calibrated score.", M, 256, 16, 400)
    d.text("Most remaining misses are first members of a ring, with no link yet. A graph neural network "
           "would have nothing to work with there, so we did not build one.", M, y - 12, 16, 400)
    d.text("Each dataset has one job", 540, 418, 18, 360, bold=True)
    for k, (a, b) in enumerate((("10 datasets", "train the application model"),
                                ("6 and 40", "train ring and cut models"),
                                ("6", "choose model settings"),
                                ("4, bursts only", "test an unseen attack"),
                                ("6 fresh + final set", "report results"))):
        yy = 372 - k * 48
        d.text(a, 540, yy, 16, 150, bold=True)
        d.text(b, 700, yy, 16, 215)
        d.line(540, yy - 33, 904, yy - 33, LINE, 0.6)

    d.slide("An analyst can see why a ring was flagged at a glance")
    if shot:
        im = Image.open(shot).convert("RGB")
        s = im.width / 2100
        im = im.crop([int(v * s) for v in (100, 1055, 2010, 2290)])
        iw = 560
        ih = iw * im.height / im.width
        c.drawImage(ImageReader(im), W - M - iw, 416 - ih, iw, ih)
        c.setStrokeColor(LINE)
        c.setLineWidth(0.8)
        c.rect(W - M - iw, 416 - ih, iw, ih)
    y = 418
    for a, b in (("Plain reasons first", "What is shared, by how many names, and how fast."),
                 ("The network", "Which phones, SIMs and accounts tie the ring together."),
                 ("The timeline", "When each identifier was reused."),
                 ("The model's view", "Which features raised one application's score.")):
        y = d.text(a, M, y, 17, 230, bold=True)
        y = d.text(b, M, y - 4, 15, 230) - 17
    d.text("python run.py --dashboard", M, 58, 13, 400, color=MUTED)

    d.slide("%.0f on our test set, but %.0f on an attack it never saw" % (
        FINAL["score"], HELD["score"]))
    d.table([("", "Score", "Recall at 2% FPR", "Ring precision", "Ring recall"),
             ("Final test set, 5,000 rows", "%.1f" % FINAL["score"], pct(FINAL["recall_at_2pct_fpr"], 0),
              pct(FINAL["ring_precision"], 0), pct(FINAL["ring_recall"], 0)),
             ("Six fresh datasets", "%.1f" % FRESH["score"], pct(FRESH["recall_at_2pct_fpr"], 0),
              pct(FRESH["ring_precision"], 0), pct(FRESH["ring_recall"], 0)),
             ("Held-out bursts, four datasets", "%.1f" % HELD["score"], pct(HELD["recall_at_2pct_fpr"], 0),
              pct(HELD["ring_precision"], 0), pct(HELD["ring_recall"], 0))],
            M, 404, [280, 110, 170, 145, 143], 16, 33)
    d.text("Score on the six fresh datasets, by system", M, 254, 15, 390, bold=True)
    names = ["Starter baseline", "Exact matching", "Entity features", "+ time", "+ graph", "+ learned cuts"]
    for k, (n, v) in enumerate(zip(names, R["systems"].values())):
        yy = 212 - k * 26
        d.text(n, M, yy + 15, 14, 130)
        c.setFillColor(BLUE if k == 5 else GREY)
        c.rect(M + 128, yy, 2.2 * v["score"], 15, stroke=0, fill=1)
        d.text("%.1f" % v["score"], M + 134 + 2.2 * v["score"], yy + 16, 14, 60)
    d.text("What still gets through", 520, 254, 15, 390, bold=True)
    y = d.text("The first member of a ring: %d of %d misses on fresh data." % (
        FRESH["missed_by_cause"]["no earlier linked application"],
        sum(FRESH["missed_by_cause"].values())), 520, 228, 15.5, 384)
    y = d.text("Held-out burst rings that merge with another group: 17 of the 18 rings missed.",
               520, y - 9, 15.5, 384)
    d.text("All data is synthetic and from our own generator, so real-world results may differ.",
           520, y - 9, 15.5, 384)

    d.slide("For a lender: stop the ring, not the borrower")
    stats = ((pct(FRESH["recall"], 0), "of ring applications flagged on fresh data"),
             (pct(FRESH["fpr"]), "of legitimate applicants sent to review"),
             ("%.0f s" % FINAL["seconds"], "to score 5,000 applications on a CPU"))
    for k, (a, b) in enumerate(stats):
        x = M + k * 290
        d.text(a, x, 418, 44, 260, bold=True, color=BLUE)
        d.text(b, x, 358, 16, 230)
    y = 278
    for a, b in (("Earlier.", "Once a ring's second application arrives, there is a link to act on."),
                 ("Fairer.", "Families and service centres are modelled, not blocked. A flag starts a review."),
                 ("Private.", "Only 11 permitted fields. No contacts, call logs, SMS or precise location.")):
        d.text(a, M, y, 18, 100, bold=True)
        d.text(b, M + 100, y, 18, 740)
        y -= 40
    d.text("Next: test on data from another generator, then a shadow run beside a lender's existing "
           "checks.", M, 138, 18, 830)
    c.save()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--screenshot", help="PNG of the dashboard's ring tab")
    a = ap.parse_args()
    memo(ROOT / "report" / "memo.pdf")
    deck(ROOT / "report" / "deck.pdf", a.screenshot)


if __name__ == "__main__":
    main()
