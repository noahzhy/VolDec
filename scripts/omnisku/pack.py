"""Transactional WebDataset writer. A commit points only at fsynced tar prefixes."""
import itertools
import json
import os
import shutil
import sqlite3
import tarfile

from images import downloads
from plan import TESTS

SPLITS = ('catalog_white', 'train_full', 'val_seen', *TESTS)
SHARD_SIZE = 4000
MAX_TAR = 48_000_000_000


class TarSink:
    def __init__(self, root, split, state):
        self.folder = root/'wds'/split
        self.folder.mkdir(parents=True, exist_ok=True)
        self.number, self.count, self.pos = state
        self.file = None
        for path in self.folder.glob('shard-*.tar'):
            num = int(path.stem.split('-')[1])
            if num > self.number or (num == self.number and not self.pos):
                path.unlink()
        if self.pos:
            if self.path.stat().st_size < self.pos:
                raise IOError(f'Missing committed data: {self.path}')
            self.file = self.path.open('r+b')
            self.file.truncate(self.pos)
            self.file.seek(self.pos)

    @property
    def path(self):
        return self.folder/f'shard-{self.number:06d}.tar'

    def flush(self):
        if self.file:
            self.file.flush()
            os.fsync(self.file.fileno())
        return self.number, self.count, self.pos

    def finish(self):
        if self.file:
            self.file.write(bytes(1024))
            self.flush()
            self.file.close()
            self.number += 1
            self.file = None
            self.pos = self.count = 0

    def append(self, key, jpeg, meta):
        if self.count == SHARD_SIZE:
            self.finish()
        if not self.file:
            self.file = self.path.open('xb')
        offset = self.pos + 512
        payload = json.dumps(meta, separators=(',', ':'), ensure_ascii=False).encode()
        for suffix, data in [('jpg', jpeg), ('json', payload)]:
            header = tarfile.TarInfo(key+'.'+suffix)
            header.size = len(data)
            self.file.write(header.tobuf(format=tarfile.USTAR_FORMAT))
            self.file.write(data)
            self.file.write(bytes(-len(data) % 512))
        self.count += 1
        self.pos = self.file.tell()
        return 'wds/'+self.folder.name+'/'+self.path.name, offset, len(jpeg), len(payload)


def records(job, db, results, failures, hashes, stats):
    sku = job['sku_id']
    base = {k:job[k] for k in ('sku_id','cluster_id','cluster_type','subtype','delta_ar','fg_ar')}
    base['partition'] = job['role']
    base['availability'] = 'has_both' if job['has_white'] else 'real_only'
    real = []
    local = set()
    anchor = None
    if job['has_white']:
        url, jpeg, meta = db.execute('SELECT url,jpeg,metadata FROM anchors WHERE sku=?', (sku,)).fetchone()
        anchor = jpeg, dict(base, **json.loads(meta), domain='catalog_white', split='catalog_white',
                            source_url=url, origin='pms', scene_id=None, one_shot_role=None)
        local.add(anchor[1]['image_hash'])
    for sample in job['samples']:
        jpeg, meta = next(results)
        if 'error' in meta:
            failures.append((sample['source_url'], meta['error']))
            continue
        h = meta['image_hash']
        if h in hashes or h in local:
            stats['duplicate_images'] += 1
            continue
        local.add(h)
        real.append((jpeg, dict(base, **sample, **meta, domain='real_crop', one_shot_role=None)))
    needed = 1 if anchor else 2
    if sum(m['split'] == job['role'] for _,m in real) < needed:
        stats['dropped_after_download'] += 1
        return []
    if job['role'] == 'test_coldstart' and len(real) == 2:
        for (_, meta), role in zip(real, ('support','query')):
            meta['one_shot_role'] = role
    hashes.update(local)
    if anchor:
        real.append(anchor)
    return real


def pack(root, source, plan, processes, threads):
    work = root/'work'
    if not (work/'pack.db').exists() and any((root/'wds').glob('*/*.tar')):
        raise ValueError('Output already contains shards without a checkpoint')
    db = sqlite3.connect(work/'pack.db')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS progress(state TEXT);
        CREATE TABLE IF NOT EXISTS samples(key TEXT PRIMARY KEY,shard TEXT,offset INT,
                                           size INT,json_size INT,metadata TEXT);
        CREATE TABLE IF NOT EXISTS errors(url TEXT PRIMARY KEY,reason TEXT);
    ''')
    row = db.execute('SELECT state FROM progress').fetchone()
    state = json.loads(row[0]) if row else dict(cursor=0, samples=0, bytes=0, sinks={},
                                              dropped_after_download=0, duplicate_images=0)
    if state.get('complete'):
        db.close()
        return
    # Do not let identical PMS pixels re-enter a different split via a crop URL.
    hashes = {json.loads(m)['image_hash'] for m, in source.execute(
        'SELECT metadata FROM anchors WHERE metadata IS NOT NULL')}
    hashes.update(json.loads(m)['image_hash'] for m, in db.execute('SELECT metadata FROM samples'))
    sinks = {s:TarSink(root, s, state['sinks'].get(s, (0,0,0))) for s in SPLITS}

    def checkpoint():
        state['sinks'] = {k:sink.flush() for k,sink in sinks.items()}
        db.execute('DELETE FROM progress')
        db.execute('INSERT INTO progress VALUES (?)', (json.dumps(state),))
        db.commit()

    with plan.open() as f, downloads(processes, threads) as run:
        lines = itertools.islice(f, state['cursor'], None)
        while window := [json.loads(line) for line in itertools.islice(lines, 8192)]:
            if shutil.disk_usage(root).free < 3_000_000_000:
                raise OSError('Disk reserve reached. Resume after freeing space.')
            results = iter(run([(s['source_url'],False) for j in window for s in j['samples']]))
            for start in range(0, len(window), 256):
                jobs = window[start:start+256]
                failures = []
                for job in jobs:
                    for jpeg, meta in records(job, source, results, failures, hashes, state):
                        key = f"{state['samples']:010d}"
                        meta['sample_key'] = key
                        sink = sinks[meta['split']]
                        shard, offset, size, json_size = sink.append(key, jpeg, meta)
                        state['bytes'] += 1024 + (size+511)//512*512 + (json_size+511)//512*512
                        if state['bytes'] > MAX_TAR-1_000_000:
                            raise OSError('48 GB tar budget reached. No partial build will be marked ready.')
                        db.execute('INSERT INTO samples VALUES (?,?,?,?,?,?)',
                                   (key, shard, offset, size, json_size, json.dumps(meta)))
                        state['samples'] += 1
                    state['cursor'] += 1
                db.executemany('INSERT OR REPLACE INTO errors VALUES (?,?)', failures)
                checkpoint()
                print('Pack', state['cursor'], 'SKUs', state['samples'], 'images',
                      round(state['bytes']/1e9, 3), 'GB', flush=True)
    for sink in sinks.values():
        sink.finish()
    state['complete'] = True
    checkpoint()
    db.close()
