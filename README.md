# 2Girls1bug · PS-02 One Person, Many Phones

Team ID: TB-069

**LinkGuard AI 2.0** scores loan applications for fraud and groups the ones that belong to the same ring. It links applications through the phones, SIMs and payout accounts they share, then learns which kinds of sharing are suspicious.

## How to run

Python 3.11, CPU only. Scoring needs no network access.

```bash
pip install -r requirements.txt
python run.py --input applications.csv --output scores.csv
```

`scores.csv` has one row per application, in input order: `application_id,fraud_score,ring_id`.

Optional analyst dashboard:

```bash
python run.py --dashboard --input testcases/applications.csv
```

## Results

All data is synthetic and comes from our own generator. These figures show that the method works on the behaviour we simulated. They do not predict results on real loans.

| Data | Score | Recall at 2% FPR | Ring precision | Ring recall |
| --- | --- | --- | --- | --- |
| Our 5,000-row test set | 98.0 | 96.0% | 100% | 100% |
| Six fresh datasets, all attack families (mean) | 95.4 | 94.0% | 96.3% | 97.6% |
| Held-out family: four datasets of bursts only (mean) | 83.6 | 92.1% | 78.6% | 71.4% |
| Starter baseline on our 5,000-row test set | 26.1 | 0% | 4.2% | 100% |

- **Official checker:** version 0.9 passes this package and reports the same 98.0 on our own test set, with identical output on two runs.
- **Speed:** about 12 seconds and 350 MB of memory for 5,000 rows. A first run can take longer (we saw 34 seconds) while libraries load. The model files total about 1.2 MB.
- **Held-out test:** bursts were excluded from training, selection, calibration and thresholds. The system still catches the applications, but 18 of 64 rings were not recovered. In 17 of those cases the ring had merged with another group.
- **Ablations:** removing any one feature group changes the score by less than half a point, because the groups overlap. The large gains come from time-aware features (+6 points over entity counts) and learned ring cuts (+1.6).

Full tables are in `report/memo.pdf` and `models/artifacts/experiments.json`.

## How it works

**1. Entity resolution.** Device, SIM and payout account values are cleaned and matched exactly. Placeholders such as "unknown" are ignored. Names, birth dates, PIN codes and IFSC codes never create a link.

**2. Temporal graph.** Applications, devices, SIMs and accounts are nodes, and every edge carries a time. Applications are replayed in time order. Each one is described using only what came before it, so later events cannot change its score. A test enforces this.

**3. Features.** There are 107, and each is defined in the memo's appendix:

| Group | Examples |
| --- | --- |
| Application (7) | amount, hour, weekday, channel, age |
| Entity (19) | applications and people per device, SIM and account; identifier rotation |
| Temporal (38) | activity in 1 h, 24 h, 7 d and 30 d; gaps; burstiness; acceleration |
| Relation (24) | per relation: name similarity, near-copy identities, shared PIN code or branch |
| Structure (11) | size, density and make-up of the linked group; neighbours at 1, 2 and 3+ hops |
| Centrality (5) | degree, betweenness, PageRank, bridging identifiers, k-core |
| Community (3) | Louvain community size, density and identifiers |

Keeping the relations separate, and expecting rings to rotate identifiers, are ideas from CARE-GNN. We did not use a neural network.

**4. Fraud score.** We compared logistic regression, random forest and XGBoost on separate validation data (92.6%, 92.8% and 93.2% recall). XGBoost was chosen and calibrated. A hybrid that also used the scores of earlier linked applications did no better, so it was dropped.

**5. Rings.** This stage looks back over the whole file and sets only `ring_id`:

- take connected groups of three or more applications;
- cut a group where a model finds two different groups joined by one link;
- rate each group with a second model, which filters out families and service centres;
- number the remaining rings by risk.

**6. Dashboard.** For each ring it shows plain-language evidence, the network, a timeline of identifier reuse, and SHAP contributions for any application.

## Attack families and test data

We simulate shared payout accounts, device reuse, SIM reuse and rotation, and coordinated bursts, each in fast and slow forms. Legitimate families, repeat borrowers, service centres and second-hand phones share identifiers too. See `testcases/README.md`.

## Reproduce

```bash
python testcases/tools/generator.py --out testcases     # test set, seed 42
python testcases/tools/validate.py --scores scores.csv  # format rules
python testcases/tools/score.py --scores scores.csv --labels testcases/labels.csv
python testcases/tools/tests.py                         # full test suite
python testcases/tools/train.py                         # retrain, about 3 minutes
python testcases/tools/experiments.py                   # every reported number, after train.py
```

Before submitting, run the organisers' checker from the [official starter kit](https://buildforbillions.truebalance.net/starter-kit.zip):

```bash
python path/to/starter-kit/bfb_checker.py --problem PS-02 --repo . --run
```

`validate.py` and `score.py` are our own tools for development. They check the same rules and add detail such as the frozen review threshold. Some of our tests also expect the kit's `ps02-one-person-many-phones` folder beside this one.

## Limitations

- The same generator made the training and test data. Another generator, or real fraud, may behave differently.
- The first application in a ring has nothing to link to. That accounts for 127 of 128 misses on fresh data.
- Ring boundaries carry over to new attack types less well than scores do.
- About a quarter of flagged applications are legitimate, so a flag should start a review, not a rejection.
- The organisers' hidden cases and other teams' cases will differ from ours. Passing the official checker shows that the entry runs, not how it will rank.

## Data, models and tools used

**Data.** Synthetic only. No public dataset and no pretrained model is used.

**Libraries.** NumPy, SciPy, NetworkX, pandas, scikit-learn, joblib, psutil and ReportLab (BSD); XGBoost and Streamlit (Apache-2.0); Plotly, [Faker](https://github.com/joke2k/faker) and [indic-faker](https://github.com/adwaith-0/indic-faker) (MIT).

**AI tools.** Code, tests and documents were written with Claude Code (Anthropic).

**References studied; no code or data copied.**

- [IBM AMLSim](https://github.com/IBM/AMLSim) (Apache-2.0) and [PaySim](https://github.com/EdgarLopezPhD/PaySim) (GPL-3.0): simulation ideas
- [CARE-GNN](https://github.com/YingtongDou/CARE-GNN) (Apache-2.0): camouflage and relation-aware detection
- [Elliptic++](https://github.com/git-disl/EllipticPlusPlus) (no licence stated), [Elliptic2](https://arxiv.org/abs/2404.19109) and [SEFraud](https://arxiv.org/abs/2406.11389): graph-based detection and explanation
- [NFPC mule detection](https://github.com/divyamohan1993/nfpc-mule-detection) (MIT), [Abuse Ring Sentinel](https://github.com/Jyothika-S2006/Abuse-ring-sentinel) and [FraudNetra](https://github.com/Abhishekk108/FraudNetra) (no licence stated): background
- [RBI Digital Lending Directions, 2025](https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=12848) and the [Google Play financial services policy](https://support.google.com/googleplay/android-developer/answer/9876821): what a lending app may collect
