"""Summarize scraped data; manual source checks are still required."""
import json
from pathlib import Path
import pandas as pd
from train import clean

def main():
    Path('reports').mkdir(exist_ok=True)
    raw=pd.read_csv('data/maps.csv',dtype=str)
    d=clean(raw)
    players=pd.read_csv('data/players.csv',dtype=str)
    counts=players.groupby('map_id').size()
    bad=d.assign(player_rows=d.map_id.map(counts).fillna(0))
    bad=bad[bad.player_rows != 10]
    bad.to_csv('data/player_count_issues.csv',index=False)
    d.groupby('event').size().sort_values(ascending=False).to_csv('reports/event_coverage.csv',header=['maps'])
    report=dict(raw_maps=len(raw),clean_maps=len(d),removed_maps=len(raw)-len(d),
        series=d.match_id.nunique(),teams=pd.unique(d[['team1_id','team2_id']].values.ravel()).size,
        earliest=str(d.date_utc.min()),latest=str(d.date_utc.max()),
        missing_picker=int(d.picker_id.eq('').sum()),
        unknown_lan=int(raw.is_lan.isna().sum()),player_rows=len(players),
        maps_without_10_player_rows=len(bad),
        missing_player_stats={c:int((players[c].isna() | players[c].eq('')).sum()) for c in ['acs','kills','deaths','assists','adr','kast']})
    Path('reports').mkdir(exist_ok=True)
    Path('reports/data_quality.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__ == '__main__': main()
