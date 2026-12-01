"""Three small features from individual players' earlier performance."""
from collections import defaultdict
import math
import pandas as pd

PLAYER_FEATURES = ['player_acs_diff', 'player_kd_diff', 'player_history_coverage']


class PlayerHistory:
    def __init__(self, players, maps):
        p = players.copy()
        for col in ['map_id', 'team_id', 'player_id']:
            if col not in p:
                raise ValueError('Player data needs stable team IDs: run backfill_player_teams.py')
            p[col] = p[col].fillna('').astype(str).str.replace(r'\.0$', '', regex=True)
        p = p[p.map_id.isin(maps.map_id)]
        if p.duplicated(['map_id', 'player_id']).any():
            raise ValueError('Duplicate player/map rows')
        for col in ['acs', 'kills', 'deaths']:
            p[col] = pd.to_numeric(p[col], errors='coerce')
            if p[col].lt(0).any():
                raise ValueError('Negative player stat: ' + col)
        self.by_map = {mid: frame.to_dict('records') for mid, frame in p.groupby('map_id')}
        for r in maps.itertuples():
            rows = self.by_map.get(r.map_id, [])
            counts = pd.Series([row['team_id'] for row in rows], dtype=str).value_counts().to_dict()
            if counts != {r.team1_id: 5, r.team2_id: 5}:
                raise ValueError('Expected five players per stable team ID for map ' + r.map_id)
        self.history = defaultdict(list)
        self.lineup = {}  # Most recently observed five players, never today's post-match roster.

    def team_summary(self, team):
        acs, kd, coverage = [], [], []
        for player in self.lineup.get(team, []):
            recent = self.history[player][-10:]
            coverage.append(len(recent) / 10)
            observed_acs = [row['acs'] for row in recent if pd.notna(row['acs'])]
            observed_kd = [row for row in recent if pd.notna(row['kills']) and pd.notna(row['deaths'])]
            if observed_acs:
                acs.append(sum(observed_acs) / len(observed_acs))
            if observed_kd:
                kd.append((sum(row['kills'] for row in observed_kd) + 1) /
                          (sum(row['deaths'] for row in observed_kd) + 1))
        return (sum(acs) / len(acs) if acs else math.nan,
                sum(kd) / len(kd) if kd else math.nan,
                sum(coverage) / 5 if coverage else 0.0)

    def snapshot(self, a, b):
        acs_a, kd_a, cov_a = self.team_summary(a)
        acs_b, kd_b, cov_b = self.team_summary(b)
        return dict(player_acs_diff=acs_a-acs_b, player_kd_diff=kd_a-kd_b,
                    player_history_coverage=min(cov_a, cov_b))

    def update(self, map_id):
        lineups = defaultdict(list)
        for row in self.by_map[map_id]:
            player = row['player_id']
            self.history[player].append(row)
            self.history[player] = self.history[player][-10:]
            lineups[row['team_id']].append(player)
        self.lineup.update(lineups)
