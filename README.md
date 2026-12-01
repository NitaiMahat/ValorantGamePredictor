# Predicting professional Valorant map winners

A small CSC-325 project: requests + BeautifulSoup, CSV files, and three scikit-learn classifiers. The question is: **using information available before a series starts, can we predict which team wins each played map?** This is a conservative version of pre-map prediction. No web app, deep learning, or database is needed.

## Included result

The included dataset has **2,002 competitive maps from 787 series and 49 teams**, April 3, 2024 through October 5, 2025. Seven exhibitions were excluded. The 2,000-map cap stops collection partway through the older season; the manifest also lists 2023 events, but no 2023 maps are included in this run. Every retained map has 10 player rows. Three random records and all five 13-0 scores were checked against VLR page text.

The original team-only run uses 1,599 training maps and 403 test maps starting July 25, 2025. KNN (k=11) and Gaussian NB tie at **55.1% accuracy**, compared with **54.3%** for the historical rating baseline. That is only **three additional correct test maps**: a modest result that needs more data and testing before claiming dependable predictive performance. Gaussian NB has higher F1 than KNN; the tree has higher F1 than both but lower accuracy. The majority baseline's higher positive-class F1 comes from predicting A for every map, with only 46.2% accuracy.

The original team-only depth-3 tree assigns most importance to historical rating difference (66.4%), followed by map-specific form (15.5%). This describes this fitted tree, not a causal claim about winning.

The current version adds individual-player history. On the same split, Gaussian NB improves to **56.3% accuracy** (F1 54.4%), the tree reaches **54.1%** (F1 53.6%), and KNN reaches **53.3%** (F1 51.0%). The rating baseline remains 54.3%. NB gains five correct predictions over its team-only version and eight over the rating baseline. This is an exploratory comparison on a previously inspected test period, not a fresh confirmation. The current tree uses rating difference (70.9%), player K/D difference (22.4%), and head-to-head history (6.7%); zero importance for other features means this particular shallow tree did not use them.

## Run

Python 3.9+:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python discover_events.py
python scraper.py --max-maps 3000
python audit.py
python train.py --team-only
python train.py
python -m unittest discover -s tests -v
```

The event discovery script selects main-circuit 2023–2025 VCT events, excluding Challengers, Ascension, and Game Changers. Exhibition, All-Star, and showmatch entries embedded within selected event pages are also excluded. Check `events.csv` before collecting. Event IDs, not URL slugs, determine which event VLR returns. The match header supplies the actual event name. Discovery archive page numbers may change over time.

Scraping waits 1–2 seconds before each HTTP request, caches HTML, and saves after each series. Rerunning uses cached pages, so an interrupted run can resume. Stop on access errors; do not bypass access restrictions. The map limit is approximate because complete series are collected. Aim for 2,000–4,000 maps; inspect actual counts rather than assuming the target was reached. More matches may be needed if source pages are unavailable. `data/excluded_matches.csv` records exhibition entries skipped from event listings. `data/parse_failures.csv` records pages needing inspection; review it even when collection finishes.

## What each row means

**Unit of analysis: one completed map**, not a best-of-three series, player, round, or aggregated "all maps" stats table. Two maps from the same series are distinct observations but remain on the same side of each date split.

`data/maps.csv` stores:

| Field | Meaning and use |
|---|---|
| `match_id`, `map_id`, `map_number` | Stable series/map identifiers and order; deduplication and auditing, never model inputs |
| `date_utc` | Series start converted from displayed date/time and explicit timezone to UTC; not an exact map start/end time |
| `source_datetime_raw`, `source_datetime_display` | Original timestamp attribute and visible date/time, retained to audit timezone conversion |
| `team1_id`, `team2_id`, `team1`, `team2` | Source-page left/right team identities; IDs keep name changes from creating new teams |
| `map` | Played map; used to look up prior performance on that map |
| `picker_id`, `veto_note` | Who chose the map, plus source text for verification; blank picker means decider or unavailable |
| `score1`, `score2` | Final round totals; define the target and update later history; never current-row predictors |
| `stage` | Group, playoff, or exhibition context from the header; used to exclude showmatches |
| `event` | Actual event name from the match header; scope and coverage checks |
| `is_lan` | Optional event metadata: 1 LAN, 0 online, blank unknown; do not infer from names |
| `source_url` | Original page for manual checks |

`data/players.csv` is a separate table with one player per map: map ID, stable team ID, player ID/name, team tag, agent(s), ACS, kills, deaths, assists, ADR, and KAST. **Earlier ACS, kills, and deaths now contribute to prediction features.** Current-map player performance is never used to predict that map. The stable team ID comes from the first/second five-player source table aligned to the corresponding match-header team, rather than guessing from abbreviations. Other player fields remain available for auditing.

Existing CSVs without `team_id` can be upgraded using `python backfill_player_teams.py`; this reads cached HTML and makes no network requests. Newly scraped player rows already contain team IDs.

The parser converts the visible timestamp using its explicit timezone abbreviation. On checked pages, VLR's legacy `data-utc-ts` value was not UTC despite its name; it is preserved but not used for chronology. An unrecognized displayed timezone causes a logged parsing failure instead of guessing.

The cleaner removes duplicate maps, missing essential fields, exhibitions/showmatches, unfinished/invalid scores, and explicitly marked forfeits. Some source maps lack detailed player statistics; these remain blank in the audit-only player table and do not remove an otherwise valid map from modeling. Conflicting duplicates raise an error. Review unusual 13–0 scores and administrative results manually; a round score alone cannot reliably identify every forfeit. Unseen teams/maps are retained with neutral smoothed history, not invented past results.

## What the models analyze

`data/features.csv` gives each map a reproducible random Team A/Team B orientation (SHA-256 with seed 325). This avoids assigning the source's favorite or left-hand team to A every time. Class balance is approximate; actual proportions are reported. No resampling uses test labels.

| Feature | Exact interpretation |
|---|---|
| `rating_diff` | A minus B historical Elo-style strength; start at 1500, K=20 per map; rating changes are accumulated with frozen ratings and applied after the UTC day |
| `form_diff` | Difference in smoothed win rates over each team's last 10 maps |
| `map_form_diff` | Difference in smoothed win rates on this particular map, using all earlier collected maps |
| `h2h_diff` | A's smoothed prior head-to-head win rate across maps, centered at 0 |
| `pick_advantage` | +1 A picked, -1 B picked, 0 decider/unavailable |
| `pick_known` | 1 if ownership is identified; otherwise 0 |
| `player_acs_diff` | A minus B mean historical player ACS: average each player's last 10 observed maps, then average the last observed lineup |
| `player_kd_diff` | A minus B mean player K/D: each player's `(total kills + 1)/(total deaths + 1)` over their last 10 observed maps, averaged across the last observed lineup |
| `player_history_coverage` | Smaller of the two teams' average history counts divided by 10, from 0 to 1; indicates how much player history supports the comparison |
| `target` | 1 A wins, 0 B wins; label only |

Smoothing is `(wins + 1) / (maps + 2)`, so no history means 0.5. All history is frozen at the beginning of each UTC day. A map's result, later maps, other maps in its series, and same-day results cannot enter its predictors. Histories come only from the selected dataset, not the team's entire career. The first portion of the data is therefore a cold start.

Player histories follow stable player IDs, including past appearances for other teams. For each team, the lineup is the five players from its most recently observed map **before the current UTC day**. The current map's player list is read only after predictions for that day have been constructed. This avoids learning an otherwise unknown starting roster from post-match data. It can miss a newly announced substitute or transfer, so the feature is a last-observed-lineup estimate, not a verified current starting roster. Missing ACS is ignored within personal averages; unavailable player differences remain missing and are filled with training-partition medians inside the model pipeline. Coverage is zero without prior history.

**Historical ranking is not scraped from today's team pages.** The rating feature is a transparent proxy calculated from earlier results, not an official historical VLR rank. The baseline is named "Historical rating baseline" for that reason. LAN/online is collected only when explicitly verified in the manifest and is excluded from the model: the source pages do not provide a consistently verified flag, and unknown values should not be called online. These choices keep the project small and prevent fabricated metadata.

## Fair comparison

The newest approximately 20% of maps form the final test set, with complete UTC days kept together. The older 80% supplies training and an inner chronological validation split. KNN chooses among k=3,5,7,11; the tree chooses depth 3,5,7 with at least 10 observations per leaf. Gaussian NB uses numeric features. Hyperparameters are chosen by validation accuracy, then each model is refit on all training data. Median imputation and scaling are fitted inside each pipeline, only on its training partition.

The player extension uses a previously inspected test period, so its before/after comparison is exploratory. A new, later holdout is needed for a fresh confirmation.

Models remain fixed during testing. Historical features can update with results from **earlier test days**, as in daily real-world prediction; no future labels are available. This is a sequential evaluation protocol, not a forecast of an entire season made on a single day.

Outputs:

- `reports/team_only/`: the original six-feature model, reproducible with `python train.py --team-only`.
- `reports/player_feature_comparison.csv`: side-by-side original and extended model results on the same map IDs and chronological split.
- `reports/comparison.csv`: accuracy, precision, recall, F1 for each model and two baselines.
- `reports/comparison.png`: one comparison bar chart.
- `reports/*_confusion.png`: confusion matrices; positive class is an A win.
- `reports/feature_importance.csv` and `.png`: tree feature importances; association, not causal evidence.
- `reports/summary.txt`: observed best classifier, baseline comparison, and limitations.
- `reports/run_details.json`: dataset size, class balance, split date, selected settings, and protocol.

For interpretation, KNN uses similarity between scaled historical profiles; Gaussian NB assumes features are conditionally independent, which is imperfect because form and rating overlap; a shallow tree can capture simple thresholds and interactions. These are possible explanations to discuss alongside observed results, not proof of why a model performs better.

The script refuses a substantive model comparison with fewer than 100 training maps or 30 test maps. Small-data smoke tests are not final findings. There is no guaranteed winning model or accuracy until collection and evaluation finish.

## Data quality and presentation

1. Review `data/parse_failures.csv` and event/date coverage. Confirm no amateur, unplayed, all-maps, or out-of-scope rows were included.
2. `data/source_checks.csv` records three random interim records checked by AI against independently retrieved VLR page text, including scores, picks/deciders, player stats, and timezone conversions. For an additional human review, open the 10 randomly selected source URLs in `data/manual_check.csv`. Check team identities, UTC date, actual event, map, score, pick, and a few player stats against the webpage. Fill `checked` and `notes`. Do not mark unreviewed records as correct.
3. Inspect missing picker metadata, unknown LAN metadata, duplicate IDs, and suspicious scorelines. Check that a normal map has 10 player rows. Correct source/parsing issues before interpreting results.
4. Present the research question, scraper and manual checks, feature definitions, chronological split, metrics/chart, baseline comparison, and limitations. Call a result stronger only if it beats the baselines on the untouched test period.
5. Explain the best observed model without assuming the cause. Use tree importance as exploratory evidence. Discuss noisy outcomes, roster changes, cold starts, correlated maps within series, different map pools/patches, geographic strength differences, and incomplete historical coverage.

This follows the supplied lecture's HTTP request -> HTML parsing -> extraction/evaluation workflow and its instruction to compare randomly selected parsed records with the source. The lecture's survey/IRB material and unrelated project examples are context, not requirements for this scraper project.
