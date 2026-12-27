LinkGuard AI finds loan-fraud rings through the phones, SIMs and payout accounts that applications share. It scores each application using only what was known on arrival, then looks back over the file to label rings. A dashboard shows the evidence.

Results use synthetic data from our own generator. Our 5,000-row test set scores 98.0/100 (starter baseline: 26.1); six fresh datasets average 95.4. On coordinated bursts, an attack held out of training, the average is 83.6: recall stays at 92%, but ring recall falls to 71%.

Left out deliberately: graph neural networks, real customer data, and linking people by name or PIN code alone. A ring's first application usually goes undetected.

Tools: Python 3.11, XGBoost, scikit-learn, NetworkX, NumPy, SciPy, pandas, Streamlit, Plotly, Faker, indic-faker, joblib, psutil, ReportLab. AI tool: Claude Code wrote the code, tests and documents.
