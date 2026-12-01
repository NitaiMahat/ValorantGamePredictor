# Predicting professional Valorant map winners

**Problem:** Can earlier team and individual-player performance predict which team wins a professional Valorant map?

The project is organized around **three main files**, with short notebook cells patterned after the supplied Lab 4 and Lab 5 exercises. No extra model classes, pipeline objects, grid-search framework, database, or web app are needed.

| File | Purpose |
|---|---|
| `scraper.py` | Optional collection extension: requests + BeautifulSoup to collect completed competitive maps and their player stats |
| `prepare_data.py` | pandas cleaning, earlier team/player histories, and plain pandas/NumPy correctness checks |
| `analysis.ipynb` | The main lab-style analysis: inspection, charts, holdout split, scaling, k selection, Bayes, entropy tree/pruning, evaluation, and takeaways |

`events.csv`, `data/`, and `reports/` contain inputs and generated artifacts, not additional programs. The previous implementation is backed up locally in `archive/previous_version.zip`, which Git ignores. Obsolete scripts and old report folders were removed from the active project.

## Run

Python 3.9+:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python prepare_data.py
```

Open **analysis.ipynb** in VS Code or Jupyter, select this project's `.venv` Python kernel, and choose **Restart Kernel and Run All**. The notebook already contains verified executed outputs. In Colab, upload the notebook and the generated `data/` and `reports/data_quality.csv` files with those paths, or run from a checkout of the repository.

The included CSVs are ready; scraping again is unnecessary. To collect again, review `events.csv`, adjust `MAX_MAPS` near the top of `scraper.py`, and run `python scraper.py`. It waits 1–2 seconds between requests, caches HTML, records parsing failures, and excludes exhibitions. It stops on access errors instead of bypassing restrictions.

## For reviewers

Start with `analysis.ipynb`: GitHub displays the executed tables and plots without requiring you to run anything. The main files are the two Python scripts and this notebook.

To reproduce locally:

```sh
git clone https://github.com/NitaiMahat/ValorantGamePredictor.git
cd ValorantGamePredictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python prepare_data.py
```

Then open `analysis.ipynb`, select the `.venv` kernel, and choose **Restart Kernel and Run All**. No login, API key, or new scraping is needed. Source data and the prepared CSV are included.

Please review whether the feature definitions are clear, all predictors use earlier days, fold/holdout boundaries remain chronological, and the conclusions reflect the small baseline advantage. Check the optional NB player-history comparison as well. You do not need the ignored local cache or backup archive.

## How this matches the labs

| Studied example | Where it appears here |
|---|---|
| pandas `read_csv`, DataFrames, `head`, data types | Notebook data inspection and preparation |
| NumPy arrays, indexing, counting prediction errors | Feature assignment, manual KNN check, and evaluation sanity check |
| StandardScaler and Euclidean KNN | KNN training, with training-only scaling |
| Lab 5 loop over k=1 through 30 | Five-fold k-selection loop and validation-accuracy curve |
| Holdout testing | Oldest approximately 80% for training, newest approximately 20% for testing |
| Entropy, max_depth, max_leaf_nodes | Readable tree with depth at most 3 and at most 6 leaves |
| Choosing pruning alpha with CV | Four candidate alpha values evaluated on training folds |
| `plot_tree` | Full fitted tree plotted in original feature units |
| Accuracy, macro precision and recall | Final comparison table using scikit-learn metrics |
| Training versus test errors / overfitting | Training-versus-test accuracy table and chart |

Bayes classification is in the syllabus. Gaussian NB is used because these attributes are numerical; its distribution and conditional-independence assumptions are explained in the notebook.

Two reference-example practices are deliberately corrected: **scaling is fitted after splitting, within each training fold**, and predictions are evaluated on held-out maps rather than treating training accuracy as evidence of generalization.

## Necessary project-specific explanations

**Historical features:** Both score history and player history must come from earlier UTC days. For each day, construct all feature rows first, then update history with that day's results. This prevents current-map, same-series, same-day, and future-data leakage. The full day is frozen because exact map completion times are unavailable.

**Chronological CV:** Lab 5 uses KFold. Ordinary KFold can train on newer matches while validating older ones. We use TimeSeriesSplit on unique UTC days, keeping the same familiar index-based loop while ensuring training always precedes validation. The separate final test is never used to choose k or alpha.

**Player histories:** Track stable player IDs and each team's last observed five-player lineup. Each player contributes their last 10 observed maps, including earlier appearances on other teams. The current map's post-match roster is never treated as a known starting lineup. This estimate can miss a new substitute or transfer.

**Missing values:** Cleaning removes rows missing essential map fields. Historical player differences can be unavailable for unseen teams. The notebook fills them using medians learned only from the relevant training partition; an entirely missing training column falls back to zero.

**Extensions:** The scraper, player-history feature engineering, chronological adaptation, F1/confusion matrices, and optional player-feature comparison add project-specific value. Whether any earns bonus credit is the instructor's decision. The manual KNN-distance example reinforces Lab 4 rather than adding another complex model.

## Data and predictors

There are **2,002 competitive maps from 787 series and 49 teams**, April 3, 2024 through October 5, 2025, with **20,020 player rows**. Seven exhibitions were excluded. Every retained map has five players per team. The collection limit stops partway through the older season; 2023 events in the manifest are not included in this run.

| File | Meaning |
|---|---|
| `data/maps.csv` | One played map: stable IDs, teams, date, actual event/stage, map, pick, final score, source URL |
| `data/players.csv` | Individual player IDs, stable team IDs, ACS, kills/deaths/assists, ADR, KAST, agents |
| `data/model_data.csv` | Numerical historical predictors, identifiers, and target generated by preparation |
| `data/source_checks.csv` | Three random rows reviewed by AI against independently retrieved VLR page text |
| `data/score_checks.csv` | All five 13-0 maps checked as played maps rather than assumed forfeits |
| `data/manual_check.csv` | Additional source-review checklist for your own checks |
| `data/excluded_matches.csv` | Excluded exhibition entries |
| `data/parse_failures.csv` | Parser failures, empty in the supplied collection |
| `data/parser_fixture.html` | Small factual source fixture used to verify teams, picks, scores, player ownership and timestamp conversion |

Stable IDs preserve identity through sponsor/name changes. VLR's explicit aliases are handled when checking team order. UTC dates are converted from the displayed timestamp and timezone because the source's legacy `data-utc-ts` attribute was not UTC on checked pages. Both source timestamp forms are preserved for auditing. LAN metadata is unverified and excluded.

Final scores define the target and update later history. Current-map player statistics never enter that map's predictors. ADR, KAST, assists, and agents are collected for source/audit context; the model uses earlier ACS and K/D.

The nine inputs are:

- Earlier overall win-rate difference; last-10-map form difference; map-specific win-rate difference.
- Earlier head-to-head record; map-pick advantage; whether pick ownership is known.
- Earlier average player ACS difference; average player K/D difference; player-history coverage.

Win rates use `(wins+1)/(maps+2)`, giving an unseen team 0.5. Player K/D uses `(total kills+1)/(total deaths+1)`. These small smoothing choices prevent undefined or extreme values from tiny histories. Team A/B is assigned using a NumPy random generator with seed 325 in chronological row order. IDs/names are metadata, not arbitrary numerical model predictors.

## Current verified results

The notebook was executed from a fresh kernel. Training uses **1,599 maps** and final testing uses **403 maps**, beginning July 25, 2025. Five expanding validation folds use only the older training portion. They select **k=17** and **alpha=0.0**; the entropy tree remains limited to depth 3 and six leaves. The alpha result means none of the positive penalties improved mean CV accuracy under those fixed limits.

| Model | Training accuracy | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| KNN | 59.6% | 54.8% | 54.9% | 54.8% | 54.8% |
| Gaussian NB | 56.0% | 55.6% | 55.7% | 55.6% | 55.3% |
| Decision Tree | 57.2% | **56.3%** | 56.3% | 56.3% | 56.3% |
| Prior win rate baseline | 56.5% | 55.1% | 55.1% | 55.1% | 55.1% |
| Training majority baseline | 50.3% | 49.9% | 24.9% | 50.0% | 33.3% |

The tree gets **five additional test maps correct** relative to prior win rate. This is modest evidence, not proof of reliable prediction. The test period has been inspected during earlier development; these results are exploratory. A new later holdout is needed for fresh confirmation. Macro metrics average both classes, so they should not be compared directly with the earlier implementation's positive-class-only precision/recall/F1.

The optional NB comparison examines whether player history helps on the same split. Report what it shows even if player features do not improve accuracy. No new predictor was selected using this final test.

## Outputs and checks

The notebook produces a comparison table, five-fold details, k-selection scores/curve, pruning scores, three confusion matrices, full tree diagram, feature importances, training/test comparison, settings and summary. `reports/player_comparison.csv` contains the optional NB player-history comparison.

Preparation uses plain assertions and pandas/NumPy checks for cleaning, duplicate conflicts, hand-calculated player features, future and same-day leakage, player/team ownership, and the factual parser fixture. Notebook checks verify chronological fold/holdout separation, the NumPy error-count identity, and agreement between one manually calculated KNN vote and scikit-learn.

For presentation, discuss noisy outcomes, roster changes, incomplete historical coverage, patches/map pools, missing player details, correlated maps within a series, and the small baseline advantage. Feature importance is an association within one fitted tree, not a causal statement.

## Submission and attribution

The project was developed with generative AI assistance. The supplied syllabus prohibits generative AI on labs and programming projects. Clarify permitted use with the instructor before submission; a simpler implementation does not change its origin. The reference notebooks were used to match familiar techniques, not copied as project solutions.

The final course submission also requires the writeup (up to five pages), presentation slides, code/dataset, accurate team contributions, and source attribution. The notebook is supporting code and evidence, not a replacement for those deliverables. Neither this implementation nor its accuracy guarantees an A.
