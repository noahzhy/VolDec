"""Repartition the last two tar files without decoding or duplicating JPEGs."""
import json
import os
import sqlite3

from pack import SPLITS


def balance(root):
    db = sqlite3.connect(root/'work/pack.db')
    state = json.loads(db.execute('SELECT state FROM progress').fetchone()[0])
    if not state.get('complete'):
        raise ValueError('Packing must finish before rebalancing')
    db.execute('CREATE INDEX IF NOT EXISTS sample_shard ON samples(shard,offset)')
    for split in SPLITS:
        paths = sorted((root/'wds'/split).glob('shard-*.tar'))
        # The last file may already have been removed in an interrupted merge.
        saved = sorted((root/'wds'/split).glob('shard-*.tar.backup'))
        if saved:
            paths = sorted(set(paths) | {p.with_suffix('') for p in saved})
        if len(paths) < 2:
            continue
        pair = paths[-2:]
        names = [str(p.relative_to(root)) for p in pair]
        backups = [p.with_suffix('.tar.backup') for p in pair]
        rows = db.execute('SELECT key,shard,offset,size,json_size FROM samples '
                          'WHERE shard IN (?,?) ORDER BY shard,offset', names).fetchall()
        tail = sum(row[1] == names[1] for row in rows)
        if 0 < tail < 2000:
            # Hardlinks preserve committed bytes until SQLite commits the new offsets.
            for path, backup in zip(pair,backups):
                if not backup.exists():
                    os.link(path,backup)
            cut = len(rows) if len(rows)<=5000 else len(rows)//2
            updates = []
            for part, seq in enumerate((rows[:cut],rows[cut:])):
                path = pair[part]
                if not seq:
                    path.unlink(missing_ok=True)
                    continue
                tmp = path.with_suffix('.partial')
                with tmp.open('wb') as dest, backups[0].open('rb') as a, backups[1].open('rb') as b:
                    for key, old, offset, size, json_size in seq:
                        source = a if old == names[0] else b
                        source.seek(offset-512)
                        n = 1024+(size+511)//512*512+(json_size+511)//512*512
                        blob = source.read(n)
                        if len(blob)!=n or not blob.startswith((key+'.jpg').encode()):
                            raise IOError(f'Corrupt source {old} at {offset}')
                        updates.append((names[part],dest.tell()+512,key))
                        dest.write(blob)
                    dest.write(bytes(1024))
                    dest.flush()
                    os.fsync(dest.fileno())
                tmp.replace(path)
            with db:
                db.executemany('UPDATE samples SET shard=?,offset=? WHERE key=?', updates)
            print('Balanced',split,len(rows)-tail,tail,'->',cut,len(rows)-cut,flush=True)
        for backup in backups:
            backup.unlink(missing_ok=True)
    db.close()
