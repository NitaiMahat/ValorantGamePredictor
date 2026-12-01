"""Refresh existing player rows from cached team tables; no network requests."""
import hashlib
from pathlib import Path
import pandas as pd
from scraper import parse_match


def main():
    maps = pd.read_csv('data/maps.csv', dtype=str)
    wanted = set(maps.map_id)
    rows = []
    for i, url in enumerate(maps.source_url.unique(), 1):
        path = Path('data/cache') / (hashlib.sha256(url.encode()).hexdigest() + '.html')
        if not path.exists():
            raise ValueError('Missing cached source: ' + url)
        _, players = parse_match(path.read_text(), url)
        rows.extend(p for p in players if p['map_id'] in wanted)
        if i % 100 == 0:
            print(f'Checked {i} cached series', flush=True)
    result = pd.DataFrame(rows)
    if result.duplicated(['map_id', 'player_id']).any():
        raise ValueError('Duplicate player/map rows')
    if set(result.map_id) != wanted or not result.groupby('map_id').size().eq(10).all():
        raise ValueError('Expected exactly 10 players for every retained map')
    temp = Path('data/players.tmp.csv')
    result.to_csv(temp, index=False)
    temp.replace('data/players.csv')
    print(f'Saved {len(result)} player rows with stable team IDs')


if __name__ == '__main__':
    main()
