"""Build a narrowly scoped manifest: 2023-2025 main-circuit VCT events only."""
import re
import pandas as pd
from bs4 import BeautifulSoup
from scraper import Client, ROOT

def main():
    c=Client(); events={}
    # Archive pagination changes over time. Stop once 2022 events are reached.
    for page in range(1, 65):
        soup=BeautifulSoup(c.get(f'{ROOT}/events/?page={page}'),'html.parser')
        links=soup.select('a.event-item')
        if not links:
            break
        for a in links:
            path=a['href']
            if not re.search(r'/(?:champions-tour-202[345]|vct-2025|valorant-champions-202[345]|valorant-masters-[a-z-]+-2025)',path):
                continue
            if any(word in path for word in ['challengers','ascension','game-changers','china-evolution']):
                continue
            if not any(word in path for word in ['americas','emea','pacific','china','masters','champions','lock-in']):
                continue
            events[path] = dict(url=ROOT+path.replace('/event/','/event/matches/')+'/?series_id=all',is_lan='')
        print(f'Archive page {page}: {len(events)} selected events',flush=True)
        if any('/2022' in a['href'] or '-2022-' in a['href'] for a in links) and page > 30:
            break
    pd.DataFrame(events.values()).to_csv('events.csv', index=False)
    print('Review events.csv before scraping. LAN is unknown until verified.')

if __name__ == '__main__': main()
