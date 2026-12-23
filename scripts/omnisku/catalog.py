"""Build a resumable cache of processed PMS anchors and real-photo URLs."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

from images import downloads

DEFAULT = Path('data/omnisku120k')


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_catalog(path):
    rows = {}
    names, codes = defaultdict(set), defaultdict(set)
    placeholder = set()
    bad_title = re.compile(r'其他|\bothers?\b|^(?:unknown|test|n/?a|none|null|未知|占位符|测试|无)$', re.I)
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            sku = row['SkuId'].strip()
            if not sku or sku in rows:
                raise ValueError(f'Expected unique nonempty SkuId: {sku}')
            title = row['SKUName'].strip()
            code = row['BarCode'].strip()
            if code:
                codes[code].add(sku)
            if title:
                names[title].add(sku)
            if bad_title.search(title):
                placeholder.add(sku)
            urls = dict.fromkeys(row[f'url{i}'].strip() for i in range(13))
            rows[sku] = (title, [u for u in urls if urlsplit(u).scheme in {'http', 'https'}])
    banned = set(placeholder)
    stats = dict(input_skus=len(rows), placeholder_skus=len(placeholder))
    for field, groups in [('barcode', codes), ('title', names)]:
        repeated = [v for v in groups.values() if len(v) > 1]
        members = set().union(*repeated)
        stats[field + '_groups'] = len(repeated)
        stats[field + '_skus'] = len(members)
        banned.update(members)
    stats.update(total_blacklisted_skus=len(banned), retained_skus=len(rows)-len(banned))
    return {k: v for k, v in rows.items() if k not in banned}, stats


def build(root, processes, threads, limit=None):
    catalog = root/'sku_pms_export.csv'
    rows, stats = load_catalog(catalog)
    print(stats, flush=True)
    save(root/'blacklist_stats.json', stats)
    state = root/'work'
    state.mkdir(exist_ok=True)
    db = sqlite3.connect(state/'catalog.db', timeout=90)
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS anchors(sku TEXT PRIMARY KEY, title TEXT, url TEXT,
                                            jpeg BLOB, metadata TEXT, real_urls TEXT);
        CREATE TABLE IF NOT EXISTS failures(url TEXT PRIMARY KEY, reason TEXT);
    ''')
    signature = {'pms': fingerprint(catalog), 'limit': limit}
    marker = state/'catalog_input.json'
    if marker.exists() and json.loads(marker.read_text()) != signature:
        raise ValueError('PMS input changed. Choose a fresh output directory.')
    save(marker, signature)
    done = {s for s, in db.execute('SELECT sku FROM anchors')}
    selected = sorted(rows)[:limit]
    owners = Counter(url for sku in selected for url in rows[sku][1])
    todo = [s for s in selected if s not in done]
    with downloads(processes, threads) as run:
        for start in range(0, len(todo), 2048):
            batch = todo[start:start+2048]
            # Ambiguous catalog URLs cannot safely label either SKU.
            urls = {s: [u for u in rows[s][1] if owners[u] == 1] for s in batch}
            results = iter(run([(u, True) for s in batch for u in urls[s]]))
            for i,sku in enumerate(batch,1):
                real = []
                anchor = (None, None, None)
                for url in urls[sku]:
                    jpeg, meta = next(results)
                    if 'error' in meta:
                        db.execute('INSERT OR REPLACE INTO failures VALUES (?,?)', (url, meta['error']))
                    elif not meta['is_clean_bg']:
                        real.append(url)
                    elif anchor[0] is None:
                        anchor = url, jpeg, json.dumps(meta)
                db.execute('INSERT INTO anchors VALUES (?,?,?,?,?,?)',
                           (sku, rows[sku][0], *anchor, json.dumps(real)))
                if i % 128 == 0 or i == len(batch):
                    db.commit()
                    print(f'PMS {len(done)+start+i}/{len(selected)}', flush=True)
    summary = dict(db.execute('SELECT "white",count(jpeg) FROM anchors UNION ALL SELECT "errors",count(*) FROM failures'))
    summary['shared_urls_excluded'] = sum(n > 1 for n in owners.values())
    save(state/'catalog_complete.json', summary)
    print(summary)
    db.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--threads', type=int, default=10)
    parser.add_argument('--limit', type=int)
    build(**vars(parser.parse_args()))
