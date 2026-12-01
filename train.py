"""Chronological pre-series features and a small classifier comparison."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from player_features import PlayerHistory, PLAYER_FEATURES
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

TEAM_FEATURES = ['rating_diff', 'form_diff', 'map_form_diff', 'h2h_diff', 'pick_advantage', 'pick_known']
FEATURES = TEAM_FEATURES + PLAYER_FEATURES

def clean(raw):
    """Keep valid completed maps and reject ambiguous duplicate records."""
    d = raw.copy()
    for c in ['match_id', 'map_id', 'team1_id', 'team2_id', 'picker_id']:
        d[c] = d[c].fillna('').astype(str).str.replace(r'\.0$', '', regex=True)
    d['date_utc'] = pd.to_datetime(d.date_utc, utc=True, errors='coerce')
    for c in ['score1', 'score2']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    # Conflicting duplicate records should be investigated, not silently selected.
    if d.drop_duplicates().duplicated('map_id').any():
        raise ValueError('Conflicting duplicate map IDs')
    if 'stage' in d:
        d = d[~d.stage.fillna('').str.contains(r'all[- ]?star|show[- ]?match|exhibition', case=False, regex=True)]
    if 'source_url' in d:
        d = d[~d.source_url.fillna('').str.contains(r'all[- ]?star|show[- ]?match|exhibition', case=False, regex=True)]
    d = d.drop_duplicates('map_id').dropna(subset=['date_utc', 'map', 'score1', 'score2'])
    d = d[(d.team1_id != '') & (d.team2_id != '') & (d.team1_id != d.team2_id)]
    d = d[(d[['score1', 'score2']].max(axis=1) >= 13) & ((d.score1-d.score2).abs() >= 2)]
    d = d[~d.veto_note.fillna('').str.contains(r'forfeit|walkover|\bff\b', case=False, regex=True)]
    return d.sort_values(['date_utc', 'match_id', 'map_number']).reset_index(drop=True)

def features(raw, players=None):
    """Build each row before adding that UTC day to historical results."""
    d = clean(raw)
    player_state = PlayerHistory(players, d) if players is not None else None
    history = defaultdict(list); maps = defaultdict(list); h2h = defaultdict(list)
    rating = defaultdict(lambda: 1500.0); output = []
    def rate(values):
        return (sum(values) + 1) / (len(values) + 2)  # Laplace smoothing, 0.5 for unseen teams.
    # Freeze all history for the UTC day. No same-series or uncertain completion-time leakage.
    for _, batch in d.groupby(d.date_utc.dt.floor('D'), sort=True):
        for r in batch.itertuples():
            swap = int(hashlib.sha256(f'325:{r.map_id}'.encode()).hexdigest(), 16) % 2
            a, b = (r.team2_id, r.team1_id) if swap else (r.team1_id, r.team2_id)
            output.append(dict(match_id=r.match_id, map_id=r.map_id, date_utc=r.date_utc,
                team_a=r.team2 if swap else r.team1, team_b=r.team1 if swap else r.team2,
                map=r.map, rating_diff=rating[a]-rating[b],
                form_diff=rate(history[a][-10:])-rate(history[b][-10:]),
                map_form_diff=rate(maps[(a,r.map)])-rate(maps[(b,r.map)]),
                h2h_diff=2*rate(h2h[(a,b)])-1,
                pick_advantage=1 if r.picker_id == a else -1 if r.picker_id == b else 0,
                pick_known=int(r.picker_id in (a,b)),
                target=int(r.score2 > r.score1) if swap else int(r.score1 > r.score2)))
            output[-1].update(player_state.snapshot(a,b) if player_state else
                              dict(player_acs_diff=float('nan'), player_kd_diff=float('nan'), player_history_coverage=0.0))
        changes = defaultdict(float)
        for r in batch.itertuples():
            a,b = r.team1_id,r.team2_id; win = int(r.score1 > r.score2)
            if player_state:
                player_state.update(r.map_id)
            history[a].append(win); history[b].append(1-win)
            maps[(a,r.map)].append(win); maps[(b,r.map)].append(1-win)
            h2h[(a,b)].append(win); h2h[(b,a)].append(1-win)
            delta = 20*(win-1/(1+10**((rating[b]-rating[a])/400)))
            changes[a] += delta; changes[b] -= delta
        for team, delta in changes.items():
            rating[team] += delta
    return pd.DataFrame(output)

def split(d, fraction):
    """Approximate a row-based fraction without splitting a UTC day."""
    dates = sorted(d.date_utc.dt.floor('D').unique())
    if len(dates) < 5:
        raise ValueError('Need at least five distinct match days; collect more data')
    cutoff = d.sort_values('date_utc').iloc[min(len(d)-1, max(1, int(len(d)*fraction)))].date_utc.floor('D')
    if cutoff == dates[0]:
        cutoff = dates[1]
    return d[d.date_utc < cutoff], d[d.date_utc >= cutoff]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--team-only', action='store_true', help='Reproduce the original comparison without player inputs')
    args = parser.parse_args()
    model_features = TEAM_FEATURES if args.team_only else FEATURES
    out = Path('reports/team_only' if args.team_only else 'reports'); out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv('data/maps.csv', dtype={'picker_id':str})
    players = None if args.team_only else pd.read_csv('data/players.csv', dtype=str)
    d = features(raw, players); d.to_csv('data/features_team_only.csv' if args.team_only else 'data/features.csv', index=False)
    train, test = split(d, .8); fit, val = split(train, .8)
    if not args.team_only:
        quality = {col:int(d[col].isna().sum()) for col in ['player_acs_diff','player_kd_diff']}
        quality['maps_missing_history_for_at_least_one_team'] = int(d.player_history_coverage.eq(0).sum())
        quality['test_maps'] = len(test)
        (out/'player_feature_quality.json').write_text(json.dumps(quality, indent=2))
    if len(train) < 100 or len(test) < 30:
        raise ValueError('Features saved, but collect at least 100 training and 30 test maps for a useful comparison')
    if train.target.nunique() < 2 or fit.target.nunique() < 2:
        raise ValueError('Training needs both winner classes')
    def pipe(model): return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), model)
    candidates = {
        'KNN':[pipe(KNeighborsClassifier(n_neighbors=k)) for k in [3,5,7,11] if k <= len(fit)],
        'Gaussian NB':[pipe(GaussianNB())],
        'Decision Tree':[pipe(DecisionTreeClassifier(max_depth=k, min_samples_leaf=10, random_state=325)) for k in [3,5,7]]}
    results=[]; chosen={}
    def evaluate(name, pred):
        results.append(dict(model=name, accuracy=accuracy_score(test.target,pred),
            precision=precision_score(test.target,pred,zero_division=0),
            recall=recall_score(test.target,pred,zero_division=0),
            f1=f1_score(test.target,pred,zero_division=0)))
        ConfusionMatrixDisplay.from_predictions(test.target,pred,labels=[0,1], display_labels=['B wins','A wins'])
        plt.title(name); plt.tight_layout(); plt.savefig(out/(name.replace(' ','_')+'_confusion.png')); plt.close()
    for name, models in candidates.items():
        scores=[]
        for model in models:
            model.fit(fit[model_features],fit.target)
            scores.append(accuracy_score(val.target,model.predict(val[model_features])))
        best=models[max(range(len(scores)), key=scores.__getitem__)]
        chosen[name]=str(best.steps[-1][1]); best.fit(train[model_features],train.target)
        evaluate(name,best.predict(test[model_features]))
        if name == 'Decision Tree':
            pd.Series(best.steps[-1][1].feature_importances_,index=model_features).sort_values(ascending=False).to_csv(out/'feature_importance.csv',header=['importance'])
    evaluate('Historical rating baseline',(test.rating_diff >= 0).astype(int))
    evaluate('Training majority baseline',[int(train.target.mean() >= .5)]*len(test))
    result=pd.DataFrame(results); result.to_csv(out/'comparison.csv',index=False)
    result.set_index('model').plot.bar(ylim=(0,1),rot=20,figsize=(10,5))
    plt.ylabel('Score'); plt.tight_layout(); plt.savefig(out/'comparison.png'); plt.close()
    metadata=dict(sklearn_version=sklearn.__version__, pandas_version=pd.__version__, raw_maps=len(raw),clean_maps=len(d),train_maps=len(train),test_maps=len(test),
        test_start=str(test.date_utc.min()),train_a_win_rate=float(train.target.mean()),
        test_a_win_rate=float(test.target.mean()),selected_models=chosen,features=model_features,
        player_protocol=('Not used' if args.team_only else 'Last observed lineup from earlier UTC days; each player uses their last 10 observed maps. No current-map roster lookup.'),
        validation='Newest approximately 20% of training maps, grouped by UTC day; select by accuracy.',
        protocol='Fixed models; histories update only using results from earlier UTC days, including earlier test days.')
    (out/'run_details.json').write_text(json.dumps(metadata,indent=2))
    classifiers = result.iloc[:3]
    winner = classifiers.sort_values('accuracy', ascending=False).iloc[0]
    tied = classifiers[classifiers.accuracy == winner['accuracy']]
    winner_names = ', '.join(tied.model)
    baseline = result[result.model == 'Historical rating baseline'].iloc[0]
    importance = pd.read_csv(out/'feature_importance.csv', index_col=0).iloc[:,0]
    importance.sort_values().plot.barh(figsize=(7,4))
    plt.xlabel('Tree feature importance'); plt.tight_layout()
    plt.savefig(out/'feature_importance.png'); plt.close()
    summary = (f"Dataset: {len(d)} maps; {len(train)} training and {len(test)} test.\n"
        f"Highest observed test accuracy among the three classifiers: {winner_names} "
        f"({winner['accuracy']:.1%}). See comparison.csv for each model's F1.\n"
        f"Historical rating baseline accuracy: {baseline['accuracy']:.1%}. "
        f"Difference: {100*(winner['accuracy']-baseline['accuracy']):+.1f} percentage points "
        f"({round((winner['accuracy']-baseline['accuracy'])*len(test)):+d} correct test maps).\n"
        'The majority baseline can have high positive-class F1 by always predicting A; assess it alongside accuracy.\n'
        f"Tree's most-used feature: {importance.idxmax()} (importance {importance.max():.3f}).\n"
        'Feature importance describes associations within the fitted tree; it does not explain why another model wins.\n'
        'Results apply to this time period and selected events. Roster changes, patch/map-pool changes, cold starts,\n'
        'correlated maps within series, and esports variability limit generalization. Small accuracy gaps may be noise.\n'
        + ('' if args.team_only else 'Player features use the last observed lineup, which may miss an unannounced roster change.\n') +
        'This test period has already been inspected during development; follow-up comparisons are exploratory.\n')
    (out/'summary.txt').write_text(summary)
    if not args.team_only and (Path('reports/team_only/comparison.csv')).exists():
        original = pd.read_csv('reports/team_only/comparison.csv')
        joined = original.merge(result, on='model', suffixes=('_team_only','_with_players'))
        joined['accuracy_change_pp'] = (100*(joined.accuracy_with_players-joined.accuracy_team_only)).round(6)
        joined.to_csv(out/'player_feature_comparison.csv', index=False)
    print(result.to_string(index=False))

if __name__ == '__main__': main()
