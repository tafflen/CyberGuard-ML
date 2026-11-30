# CyberGuard ML (Level 1 — Insider Threat Detection)

CyberGuard ML is a software-only Python machine learning mini project for detecting suspicious insider behaviour on a **user-day** level using the public **CMU CERT Insider Threat dataset (release r4.2)**. It compares simple baselines, linear models, tree ensembles, and unsupervised anomaly detection, and includes an interactive Streamlit dashboard.

## Dataset & Citation
Place the CERT r4.2 files in `data/raw/` (`logon.csv`, `device.csv`, `file.csv`, `email.csv`, `http.csv`, `LDAP/`, and `answers/insiders.csv`). Large files are read in chunks with `usecols`, dropping all `content` columns.

> **Citation placeholder:** CERT Insider Threat Dataset (release r4.2), Software Engineering Institute / CERT Division, Carnegie Mellon University.

### Activity Types
1. **Normal**: routine daily employee logons, emails, file access, and web browsing.
2. **Suspicious but authorized**: unusual volume, off-hours activity, or policy-adjacent actions (e.g., visiting job sites or cloud storage) by an authorized user.
3. **Unauthorized / malicious**: insider attack sequences labeled in `answers/insiders.csv` (e.g., data exfiltration via removable USB or Wikileaks, sabotage via keylogger).

## Folder Structure
```text
cyberguard-ml/
  README.md
  requirements.txt
  config.py            # seeds, paths, keywords, split settings, sampling
  data/raw/            # place CERT r4.2 CSVs, LDAP/, and answers/ here
  data/processed/      # cached user_day.csv
  src/
    load_data.py       # chunked CSV loading and source summaries
    labels.py          # user-day labels and scenario IDs from insiders.csv
    features.py        # Model A (individual), Model B (role context), Level 2 stubs
    train.py           # chronological & user splits, 6 models, train-only thresholds
    evaluate.py        # metrics, plots, scenario recall, 5-seed stability
  models/              # saved .joblib model bundles
  outputs/             # metrics.csv, flagged_user_days.csv, PNG plots
  app/dashboard.py     # Streamlit visualization app
  run_all.py           # end-to-end pipeline runner
```

## Installation & Running
```bash
pip install -r requirements.txt
python run_all.py
```
For low-memory machines, sample a subset of users (all insider users are always preserved):
```bash
python run_all.py --sample-users 300 --rebuild
```
Launch the Streamlit dashboard (reads only from `data/processed/` and `outputs/`):
```bash
streamlit run app/dashboard.py
```

## Models Compared
1. **Rule Baseline (99th Pct)**: flags user-days exceeding the 99th percentile of training `total_activity`.
2. **Logistic Regression (Model B)**: scaled & one-hot encoded linear baseline with balanced class weights.
3. **LightGBM (Model A)**: gradient-boosted trees using individual counts, off-hours ratio, and causal past-only self z-scores.
4. **LightGBM (Model B)**: LightGBM with Model A features plus LDAP role/department, same-day peer z-scores, and role-median ratios.
5. **Random Forest (Model B)**: balanced-subsample random forest on Model B features.
6. **Isolation Forest (Model B)**: unsupervised anomaly detector trained on training data only.

## Limitations
- **Synthetic dataset**: CERT r4.2 is a simulated corporate environment, not real production telemetry.
- **Approximate labels**: user-day labels mark every day within an insider's `[start, end]` window as positive, even if malicious actions occurred only at specific hours.
- **Not deployment-ready**: reported precision/recall reflect benchmark splits and do not represent real SOC alert performance.
- **Telemetry scope**: Level 1 aggregates host/network activity counts and lacks API record-level ownership or multi-tenant context.

## Future Work (Level 2)
- Implement `build_features_C` and `build_features_D` in `src/features.py` using a custom API simulator covering **record ownership**, **tenant boundaries**, **data sensitivity**, **response outcomes**, and **cumulative cross-session record access**.
- Evaluate generalization on held-out attack scenario types.
- Add SHAP explanations for flagged user-days and a FastAPI scoring service.
