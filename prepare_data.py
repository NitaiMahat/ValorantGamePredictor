"""Prepare the project CSV using pandas, NumPy, and ordinary loops.
Run: python prepare_data.py
All historical features are computed before adding the current day's results.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

TEAM_FEATURES = ['overall_win_rate_diff', 'form_diff', 'map_form_diff',
                 'h2h_diff', 'pick_advantage', 'pick_known']
PLAYER_FEATURES = ['player_acs_diff', 'player_kd_diff', 'player_history_coverage']

# PART 1: Clean the scraped data.
def clean(raw):
    data = raw.copy()

    # 1. Keep IDs as text, including IDs read from a CSV as numbers like '14.0'.
    id_columns = ['match_id', 'map_id', 'team1_id', 'team2_id', 'picker_id']
    for column in id_columns:
        data[column] = data[column].fillna('').astype(str)
        data[column] = data[column].str.replace(r'\.0$', '', regex=True)

    # 2. Convert dates and scores. Unreadable values become missing values.
    data['date_utc'] = pd.to_datetime(data['date_utc'], utc=True, errors='coerce')
    data['map'] = data['map'].replace('', pd.NA)
    for column in ['score1', 'score2', 'map_number']:
        data[column] = pd.to_numeric(data[column], errors='coerce')

    # 3. Exact duplicates are safe to remove; conflicting copies need investigation.
    data = data.drop_duplicates()
    if data.duplicated('map_id').any():
        raise ValueError('Conflicting duplicate map IDs')
    data = data.dropna(subset=['date_utc', 'map', 'map_number', 'score1', 'score2'])
    essential_ids = ['match_id', 'map_id', 'team1_id', 'team2_id']
    valid_ids = data[essential_ids].ne('').all(axis=1)
    different_teams = data['team1_id'] != data['team2_id']
    data = data[valid_ids & different_teams]

    # 4. Exclude exhibition names wherever the source identifies them.
    exhibition_words = r'all[- ]?star|show[- ]?match|exhibition'
    for column in ['stage', 'source_url']:
        if column in data:
            exhibition = data[column].fillna('').str.contains(exhibition_words, case=False, regex=True)
            data = data[~exhibition]

    # 5. A completed map needs at least 13 winning rounds and a two-round lead.
    winning_score = data[['score1', 'score2']].max(axis=1)
    score_gap = (data['score1'] - data['score2']).abs()
    whole_rounds = data[['score1', 'score2']].mod(1).eq(0).all(axis=1)
    data = data[(winning_score >= 13) & (score_gap >= 2) & whole_rounds]
    forfeit = data['veto_note'].fillna('').str.contains(r'forfeit|walkover|\bff\b', case=False, regex=True)
    data = data[~forfeit]

    # 6. Chronological order is needed before building past-performance features.
    return data.sort_values(['date_utc', 'match_id', 'map_number']).reset_index(drop=True)

# PART 2: Keep each player's earlier statistics and last observed team lineup.
def make_player_history(players, maps):
    players = players.copy()
    for column in ['map_id', 'team_id', 'player_id']:
        if column not in players:
            raise ValueError('Missing player IDs; run backfill_player_teams.py')
        players[column] = players[column].fillna('').astype(str).str.replace(r'\.0$', '', regex=True)
    players = players[players['map_id'].isin(maps['map_id'])]
    if players.duplicated(['map_id', 'player_id']).any():
        raise ValueError('Duplicate player/map rows')
    for column in ['acs', 'kills', 'deaths']:
        players[column] = pd.to_numeric(players[column], errors='coerce')
        if players[column].lt(0).any():
            raise ValueError('Negative player statistics')

    by_map = {}
    for map_id, rows in players.groupby('map_id'):
        by_map[map_id] = rows.to_dict('records')
    for row in maps.itertuples():
        records = by_map.get(row.map_id, [])
        teams = pd.Series([record['team_id'] for record in records], dtype=str)
        counts = teams.value_counts().to_dict()
        if counts != {row.team1_id: 5, row.team2_id: 5}:
            raise ValueError('Expected five players per team: ' + row.map_id)
    return {'by_map': by_map, 'past_stats': {}, 'last_lineups': {}}


def team_player_average(state, team_id):
    acs_values = []
    kd_values = []
    coverage = []
    lineup = state['last_lineups'].get(team_id, [])
    for player_id in lineup:
        recent = pd.DataFrame(state['past_stats'][player_id][-10:])
        coverage.append(len(recent) / 10)
        if recent['acs'].notna().any():
            acs_values.append(recent['acs'].mean())
        known_kd = recent.dropna(subset=['kills', 'deaths'])
        if not known_kd.empty:
            kd = (known_kd['kills'].sum() + 1) / (known_kd['deaths'].sum() + 1)
            kd_values.append(kd)
    average_acs = np.mean(acs_values) if acs_values else np.nan
    average_kd = np.mean(kd_values) if kd_values else np.nan
    average_coverage = np.mean(coverage) if coverage else 0.0
    return average_acs, average_kd, average_coverage


def player_snapshot(state, team_a, team_b):
    acs_a, kd_a, coverage_a = team_player_average(state, team_a)
    acs_b, kd_b, coverage_b = team_player_average(state, team_b)
    return {
        'player_acs_diff': acs_a - acs_b,
        'player_kd_diff': kd_a - kd_b,
        'player_history_coverage': min(coverage_a, coverage_b)
    }


def update_player_history(state, map_id):
    lineups = {}
    for row in state['by_map'][map_id]:
        player_id = row['player_id']
        team_id = row['team_id']
        state['past_stats'].setdefault(player_id, []).append(row)
        state['past_stats'][player_id] = state['past_stats'][player_id][-10:]
        lineups.setdefault(team_id, []).append(player_id)
    state['last_lineups'].update(lineups)

# PART 3: Build each map's numerical feature row.
def win_rate(results):
    # One imaginary win and loss prevent extreme rates from very little history.
    # An unseen team has (0 + 1) / (0 + 2) = 0.5.
    return (np.sum(results) + 1) / (len(results) + 2)


def build_features(raw, players=None):
    maps = clean(raw)
    player_state = None
    if players is not None:
        player_state = make_player_history(players, maps)
    rng = np.random.default_rng(325)
    maps['swap_teams'] = rng.integers(0, 2, len(maps))
    team_history = defaultdict(list)
    map_history = defaultdict(list)
    head_to_head = defaultdict(list)
    rows = []

    for day, today in maps.groupby(maps['date_utc'].dt.floor('D'), sort=True):
        # STEP A: Construct ALL of today's features using earlier days only.
        for match in today.itertuples():
            if match.swap_teams:
                team_a, team_b = match.team2_id, match.team1_id
                name_a, name_b = match.team2, match.team1
                target = int(match.score2 > match.score1)
            else:
                team_a, team_b = match.team1_id, match.team2_id
                name_a, name_b = match.team1, match.team2
                target = int(match.score1 > match.score2)
            pick = 0
            if match.picker_id == team_a:
                pick = 1
            elif match.picker_id == team_b:
                pick = -1
            row = {
                'match_id': match.match_id, 'map_id': match.map_id, 'date_utc': match.date_utc,
                'team_a': name_a, 'team_b': name_b, 'team_a_id': team_a, 'team_b_id': team_b,
                'map': match.map, 'target': target,
                'overall_win_rate_diff': win_rate(team_history[team_a]) - win_rate(team_history[team_b]),
                'form_diff': win_rate(team_history[team_a][-10:]) - win_rate(team_history[team_b][-10:]),
                'map_form_diff': win_rate(map_history[(team_a, match.map)]) - win_rate(map_history[(team_b, match.map)]),
                'h2h_diff': 2 * win_rate(head_to_head[(team_a, team_b)]) - 1,
                'pick_advantage': pick,
                'pick_known': int(match.picker_id in [team_a, team_b])
            }
            if player_state is not None:
                row.update(player_snapshot(player_state, team_a, team_b))
            rows.append(row)

        # STEP B: Only now add today's scores, statistics, and observed lineups.
        for match in today.itertuples():
            first, second = match.team1_id, match.team2_id
            won = int(match.score1 > match.score2)
            team_history[first].append(won)
            team_history[second].append(1 - won)
            map_history[(first, match.map)].append(won)
            map_history[(second, match.map)].append(1 - won)
            head_to_head[(first, second)].append(won)
            head_to_head[(second, first)].append(1 - won)
            if player_state is not None:
                update_player_history(player_state, match.map_id)

    result = pd.DataFrame(rows)
    return result


# PART 4: Small pandas/NumPy correctness checks, using made-up rows only.
def check_history():
    example = []
    people = []
    for i in range(12):
        example.append({'match_id': str(i), 'map_id': str(i), 'map_number': 1,
                        'date_utc': f'2024-01-{i+1:02d} 12:00:00', 'team1_id': '1',
                        'team2_id': '2', 'team1': 'Alpha', 'team2': 'Beta', 'map': 'Ascent',
                        'picker_id': '1', 'score1': 13, 'score2': 7, 'veto_note': ''})
        for team in ['1','2']:
            for player in range(5):
                people.append({'map_id': str(i), 'team_id': team, 'player_id': team+'p'+str(player),
                               'acs': 200 if team == '1' else 150,
                               'kills': 20 if team == '1' else 10, 'deaths': 10})
    example = pd.DataFrame(example)
    people = pd.DataFrame(people)
    original = build_features(example, people)
    assert len(clean(pd.concat([example, example.iloc[[0]]]))) == 12
    invalid = example.copy()
    invalid.loc[0, 'map'] = ''
    invalid.loc[1, ['score1','score2']] = [0,0]
    assert len(clean(invalid)) == 10
    conflict = example.iloc[[0]].copy()
    conflict['score2'] = 5
    try:
        clean(pd.concat([example, conflict]))
        raise AssertionError('Conflicting duplicates were not rejected')
    except ValueError:
        pass
    assert pd.isna(original.iloc[0].player_acs_diff)
    sign = 1 if original.iloc[1].team_a == 'Alpha' else -1
    np.testing.assert_allclose(original.iloc[1].player_acs_diff, sign*50)
    np.testing.assert_allclose(original.iloc[1].player_kd_diff, sign*(21/11-1))
    future_maps = example.copy()
    future_maps.loc[9:, ['score1','score2']] = [7,13]
    future_people = people.copy()
    future = future_people.map_id.astype(int) >= 9
    future_people.loc[future,'acs'] = 999
    future_people.loc[future,'player_id'] = 'new-'+future_people.loc[future,'player_id']
    pd.testing.assert_frame_equal(original.iloc[:9], build_features(future_maps,future_people).iloc[:9])
    same_day = example.copy()
    same_day.loc[5,'date_utc'] = same_day.loc[4,'date_utc']
    before = build_features(same_day,people)
    same_day.loc[4,['score1','score2']] = [7,13]
    current = people.map_id.eq('4')
    people.loc[current,'acs'] = 999
    people.loc[current,'player_id'] = 'new-'+people.loc[current,'player_id']
    after = build_features(same_day,people)
    columns = TEAM_FEATURES + PLAYER_FEATURES
    pd.testing.assert_frame_equal(before.loc[:5,columns], after.loc[:5,columns])
    invalid_people = people.copy()
    invalid_people.loc[0,'team_id'] = 'unknown'
    try:
        build_features(example,invalid_people)
        raise AssertionError('Invalid team assignment was not rejected')
    except ValueError:
        pass
    from scraper import parse_match
    parsed, players = parse_match(Path('data/parser_fixture.html').read_text(),
                                 'https://www.vlr.gg/296735/t1-vs-bleed')
    assert [(row['map'],row['score1'],row['score2']) for row in parsed] == [('Breeze',18,16),('Lotus',13,6)]
    assert [row['team_id'] for row in players[:10]] == ['14']*5+['6387']*5
    assert parsed[0]['date_utc'] == '2024-02-17T06:00:00+00:00'
    print('Checks passed: cleaning, duplicate conflicts, player arithmetic, future/same-day leakage, player IDs, parser.')


def main():
    check_history()
    raw = pd.read_csv('data/maps.csv', dtype=str)
    players = pd.read_csv('data/players.csv', dtype=str)
    maps = clean(raw)
    data = build_features(maps, players)
    assert len(data) == len(maps)
    assert data['map_id'].is_unique
    assert data['target'].isin([0,1]).all()
    data.to_csv('data/model_data.csv', index=False)

    # Keep an easy-to-read audit table for the report.
    player_counts = players.groupby('map_id').size()
    assert maps['map_id'].map(player_counts).eq(10).all()
    quality = pd.DataFrame({
        'check': ['raw maps','clean maps','series','teams','player rows','first date','last date',
                  'missing historical player ACS','missing historical player K/D'],
        'value': [len(raw),len(maps),maps.match_id.nunique(),
                  len(pd.unique(maps[['team1_id','team2_id']].values.ravel())),len(players),
                  str(maps.date_utc.min()),str(maps.date_utc.max()),
                  int(data.player_acs_diff.isna().sum()),int(data.player_kd_diff.isna().sum())]
    })
    Path('reports').mkdir(exist_ok=True)
    quality.to_csv('reports/data_quality.csv', index=False)
    maps.groupby('event').size().to_csv('reports/event_coverage.csv', header=['maps'])
    print(quality.to_string(index=False))
    print('Saved data/model_data.csv. Next: open analysis.ipynb and Run All.')


if __name__ == '__main__':
    main()
