"""Small, resumable VLR scraper. Event URLs are explicitly selected in events.csv."""
import argparse
import hashlib
import random
import re
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urlparse
import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = 'https://www.vlr.gg'

def text(node):
    return node.get_text(' ', strip=True) if node else ''

def team_names_match(header_name, map_name):
    # VLR may show a sponsored name plus an explicit older alias in parentheses.
    aliases = [header_name] + re.findall(r'\(([^)]+)\)', header_name)
    return map_name.casefold() in [name.casefold() for name in aliases]

def parse_match(html, url, lan=''):
    s = BeautifulSoup(html, 'html.parser')
    teams = s.select('.match-header-link')
    if len(teams) != 2:
        raise ValueError('Expected two team links')
    ids = [re.search(r'/team/(\d+)', t['href']).group(1) for t in teams]
    names = [text(t.select_one('.wf-title-med')) for t in teams]
    stamp = s.select_one('.match-header-date [data-utc-ts]')
    if stamp is None:
        raise ValueError('Missing match timestamp')
    displayed = s.select('.match-header-date .moment-tz-convert')
    # The legacy data-utc-ts attribute is not UTC on verified live pages.
    # Prefer the displayed date/time with its explicit timezone abbreviation.
    local_time = text(displayed[1]) if len(displayed) > 1 else ''
    zone = local_time.rsplit(' ', 1)[-1]
    offsets = {'UTC':0, 'GMT':0, 'CST':-6, 'CDT':-5, 'EST':-5,
               'EDT':-4, 'PST':-8, 'PDT':-7, 'KST':9, 'JST':9,
               'CET':1, 'CEST':2, 'BST':1}
    if zone not in offsets:
        raise ValueError('Unrecognized displayed timezone: ' + zone)
    local = datetime.strptime(text(displayed[0]) + ' ' + local_time.rsplit(' ',1)[0],
                              '%B %d, %Y %I:%M %p')
    utc = local.replace(tzinfo=timezone(timedelta(hours=offsets[zone]))).astimezone(timezone.utc)
    event = s.select_one('.match-header-event')
    event_name = text(event.select_one('div > div')) if event else ''
    stage = text(s.select_one('.match-header-event-series'))
    if re.search(r'all[- ]?star|show[- ]?match|exhibition', stage, re.I):
        return [], []
    note = text(s.select_one('.match-header-note'))
    if re.search(r'forfeit|walkover|\bff\b', note + ' ' + text(s.select_one('.match-header-vs')), re.I):
        return [], []
    maps, players = [], []
    for number, game in enumerate(s.select('.vm-stats-game'), 1):
        gid = game.get('data-game-id', '')
        if not gid.isdigit() or gid == '0':
            continue  # Exclude the series-level "all maps" table.
        header = game.select_one('.vm-stats-game-header')
        if header is None:
            continue
        map_teams = [text(n) for n in header.select('.team-name')]
        if len(map_teams) != 2 or not all(team_names_match(name, shown) for name,shown in zip(names,map_teams)):
            raise ValueError('Map team order differs from series header / explicit aliases')
        scores = [text(n) for n in header.select('.score')]
        if len(scores) != 2 or not all(v.isdigit() for v in scores):
            continue
        a, b = map(int, scores)
        if max(a, b) < 13 or abs(a-b) < 2:
            continue  # Unplayed, unfinished, or administrative map.
        name_node = header.select_one('.map-name')
        if name_node is None:
            raise ValueError('Missing map name')
        map_name = ' '.join(name_node.stripped_strings).replace('PICK', '').strip()
        picked = name_node.select_one('.picked')
        picker = ''
        if picked:
            picker = ids[0] if 'mod-1' in picked.get('class', []) else ids[1] if 'mod-2' in picked.get('class', []) else ''
        row = dict(match_id=re.search(r'vlr.gg/(\d+)', url).group(1), map_id=gid,
                   map_number=len(maps)+1, date_utc=utc.isoformat(), stage=stage,
                   source_datetime_raw=stamp['data-utc-ts'], source_datetime_display=text(displayed[0])+' '+local_time, event=event_name,
                   team1_id=ids[0], team1=names[0], team2_id=ids[1], team2=names[1],
                   map=map_name, picker_id=picker, score1=a, score2=b, is_lan=lan,
                   source_url=url, veto_note=note)
        maps.append(row)
        tables = [t for t in game.select('.ovw-table') if t.select('.ovw-player')]
        if len(tables) != 2 or any(len(t.select('.ovw-player')) != 5 for t in tables):
            raise ValueError('Expected two five-player team tables')
        for team_id, table in zip(ids, tables):
            for p in table.select('.ovw-row'):
                link = p.select_one('a[href^="/player/"]')
                if not link:
                    continue
                pr = dict(map_id=gid, team_id=team_id, player_id=link['href'].split('/')[2],
                          player=text(p.select_one('.ovw-player-name')),
                          team_tag=text(p.select_one('.ovw-player-tag')),
                          agents=';'.join(n.get('alt', '') for n in p.select('.mod-agents img')))
                for col in ['acs', 'kills', 'deaths', 'assists', 'adr', 'kast']:
                    pr[col] = text(p.select_one(f'[data-col="{col}"] .mod-both'))
                players.append(pr)
    return maps, players

class Client:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers['User-Agent'] = 'CSC325 academic map-outcome project (requests)'
        self.cache = Path('data/cache'); self.cache.mkdir(parents=True, exist_ok=True)

    def get(self, url):
        if urlparse(url).hostname != 'www.vlr.gg':
            raise ValueError('Only public www.vlr.gg URLs are supported')
        path = self.cache / (hashlib.sha256(url.encode()).hexdigest() + '.html')
        if path.exists():
            return path.read_text()
        time.sleep(random.uniform(1, 2))
        r = self.session.get(url, timeout=40)
        r.raise_for_status()  # Stop on access restrictions; do not bypass them.
        path.write_text(r.text)
        return r.text

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--events', default='events.csv')
    ap.add_argument('--max-maps', type=int, default=3000); args = ap.parse_args()
    client = Client(); rows, players, failures, excluded = [], [], [], []
    seen = set()
    for event in pd.read_csv(args.events, keep_default_na=False).to_dict('records'):
        html = client.get(event['url'])
        soup = BeautifulSoup(html, 'html.parser')
        links = soup.select('a.match-item')
        if not links:
            raise ValueError('No match links found: ' + event['url'])
        for link in links:
            if 'Completed' not in text(link):
                continue
            if re.search(r'all[- ]?star|show[- ]?match|exhibition', link['href']+' '+text(link), re.I):
                excluded.append(dict(source_url=ROOT+link['href'], reason='Exhibition / All-Star / showmatch in event listing'))
                continue
            url = ROOT + link['href']
            mid = re.search(r'^/(\d+)/', link['href'])
            if not mid or mid.group(1) in seen:
                continue
            seen.add(mid.group(1))
            try:
                m, p = parse_match(client.get(url), url, event.get('is_lan', ''))
                rows.extend(m); players.extend(p)
            except requests.RequestException:
                raise
            except (ValueError, AttributeError, IndexError) as exc:
                failures.append(dict(url=url, error=str(exc)))
            pd.DataFrame(rows).to_csv('data/maps.csv', index=False)
            pd.DataFrame(players).to_csv('data/players.csv', index=False)
            pd.DataFrame(failures, columns=['url', 'error']).to_csv('data/parse_failures.csv', index=False)
            print(f'{len(rows)} maps, {len(failures)} failures', flush=True)
            if len(rows) >= args.max_maps:
                break
        if len(rows) >= args.max_maps:
            break
    pd.DataFrame(excluded, columns=['source_url','reason']).to_csv('data/excluded_matches.csv', index=False)
    if rows:
        sample = pd.DataFrame(rows).sample(min(10, len(rows)), random_state=325)
        sample['checked'] = ''; sample['notes'] = ''
        sample.to_csv('data/manual_check.csv', index=False)
    print('Review data/manual_check.csv against source URLs before interpreting results.')

if __name__ == '__main__':
    main()
