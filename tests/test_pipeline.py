import unittest
from pathlib import Path
import pandas as pd
from train import features, split
from scraper import parse_match, team_names_match

class PipelineTests(unittest.TestCase):
    def rows(self):
        return pd.DataFrame([dict(match_id=str(i),map_id=str(i),map_number=1,
            date_utc=f'2024-01-{i+1:02d} 12:00:00',team1_id='1',team2_id='2',
            team1='Alpha',team2='Beta',map='Ascent',picker_id='1',score1=13,
            score2=7,veto_note='') for i in range(10)])

    def players(self):
        rows = []
        for r in self.rows().itertuples():
            for team in ['1', '2']:
                for i in range(5):
                    rows.append(dict(map_id=r.map_id, team_id=team, player_id=team+'p'+str(i),
                                     acs=200 if team=='1' else 150, kills=20 if team=='1' else 10, deaths=10))
        return pd.DataFrame(rows)

    def test_individual_player_history_is_used(self):
        d = features(self.rows(), self.players())
        self.assertTrue(pd.isna(d.iloc[0].player_acs_diff))
        self.assertEqual(d.iloc[0].player_history_coverage, 0)
        sign = 1 if d.iloc[1].team_a == 'Alpha' else -1
        self.assertAlmostEqual(d.iloc[1].player_acs_diff, sign*50)
        self.assertAlmostEqual(d.iloc[1].player_kd_diff, sign*(21/11-11/11))
        self.assertAlmostEqual(d.iloc[1].player_history_coverage, .1)

    def test_future_player_stats_and_rosters_are_hidden(self):
        raw = self.rows(); p = self.players(); before = features(raw,p)
        future = p.map_id.astype(int) >= 8
        p.loc[future,'acs'] = 999
        p.loc[future,'kills'] = 100
        p.loc[future,'player_id'] = 'future-'+p.loc[future,'player_id']
        pd.testing.assert_frame_equal(before.iloc[:8], features(raw,p).iloc[:8])

    def test_same_day_player_stats_and_current_roster_are_hidden(self):
        raw = self.rows(); raw.loc[5,'date_utc'] = raw.loc[4,'date_utc']
        p = self.players(); before = features(raw,p)
        changed = p.map_id.eq('4')
        p.loc[changed,'acs'] = 999
        p.loc[changed,'player_id'] = 'new-'+p.loc[changed,'player_id']
        cols = ['player_acs_diff','player_kd_diff','player_history_coverage']
        pd.testing.assert_frame_equal(before.loc[:5,cols], features(raw,p).loc[:5,cols])

    def test_ambiguous_player_team_assignment_rejected(self):
        p = self.players(); p.loc[0,'team_id'] = 'unknown'
        with self.assertRaises(ValueError): features(self.rows(),p)

    def test_future_results_do_not_change_earlier_features(self):
        raw=self.rows(); before=features(raw)
        raw.loc[8:,['score1','score2']]=[7,13]
        after=features(raw)
        pd.testing.assert_frame_equal(before.iloc[:8],after.iloc[:8])

    def test_same_day_results_are_hidden(self):
        raw=self.rows(); raw.loc[1,'date_utc']=raw.loc[0,'date_utc']
        before=features(raw); raw.loc[0,['score1','score2']]=[7,13]
        after=features(raw)
        columns=['rating_diff','form_diff','map_form_diff','h2h_diff']
        pd.testing.assert_frame_equal(before.loc[:1,columns],after.loc[:1,columns])

    def test_split_has_no_overlap(self):
        train,test=split(features(self.rows()),.8)
        self.assertLess(train.date_utc.max(),test.date_utc.min())
        self.assertFalse(set(train.match_id) & set(test.match_id))

    def test_conflicting_duplicates_rejected(self):
        raw=self.rows(); duplicate=raw.iloc[[0]].copy(); duplicate['score2']=5
        with self.assertRaises(ValueError): features(pd.concat([raw,duplicate]))

    def test_sponsored_team_aliases(self):
        self.assertTrue(team_names_match('VISA KRÜ (KRÜ Esports)', 'KRÜ Esports'))
        self.assertFalse(team_names_match('VISA KRÜ (KRÜ Esports)', 'MIBR'))

    def test_exhibition_excluded(self):
        raw=self.rows(); raw['source_url']='https://www.vlr.gg/123/competitive'
        raw.loc[0,'source_url']='https://www.vlr.gg/123/vct-all-star-match'
        self.assertEqual(len(features(raw)),9)

    def test_real_parser_fixture(self):
        fixture=Path('tests/fixtures/match.html')
        if not fixture.exists(): self.skipTest('No live-page fixture')
        maps,players=parse_match(fixture.read_text(),'https://www.vlr.gg/296735/t1-vs-bleed')
        self.assertEqual([(m['map'],m['score1'],m['score2']) for m in maps], [('Breeze',18,16),('Lotus',13,6)])
        self.assertEqual([m['map_number'] for m in maps],[1,2])
        self.assertEqual([m['picker_id'] for m in maps],['6387','14'])
        self.assertEqual(maps[0]['date_utc'],'2024-02-17T06:00:00+00:00')
        self.assertEqual(len(players),20)
        self.assertEqual(players[0]['kills'],'36')
        self.assertEqual([p['team_id'] for p in players[:10]], ['14']*5+['6387']*5)

if __name__ == '__main__': unittest.main()
