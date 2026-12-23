"""Create the VolDec WebDataset. Run from the repository root."""
import argparse
import fcntl
import json
from pathlib import Path
import sqlite3

from balance import balance
from catalog import DEFAULT, build as catalog, fingerprint, save
from cluster import cluster
from pack import pack
from plan import make_plan
from verify import verify


def build(root, model_dir, device, seed, processes, threads, production, cleanup):
    work = root/'work'
    work.mkdir(parents=True, exist_ok=True)
    lock = (work/'builder.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root/'READY').exists():
        print((root/'report.json').read_text())
        return
    if not (work/'catalog_complete.json').exists():
        catalog(root, processes, threads)
    db = sqlite3.connect(work/'catalog.db')
    inputs = json.loads((work/'catalog_input.json').read_text())
    if inputs['limit'] is not None or inputs['pms'] != fingerprint(root/'sku_pms_export.csv'):
        raise ValueError('Catalog cache does not match the complete input')
    n = json.loads((root/'blacklist_stats.json').read_text())
    if production and n['input_skus'] != 120563:
        raise ValueError('Unexpected PMS size')
    if db.execute('SELECT count(*) FROM anchors').fetchone()[0] != n['retained_skus']:
        raise ValueError('Incomplete catalog')
    config = dict(**inputs, crops=fingerprint(root/'crops.csv'), model=str(model_dir),
                  seed=seed, production=production)
    manifest = root/'inputs.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError('Inputs or settings changed. Use a fresh output directory.')
    save(manifest, config)
    clusters = cluster(db, work, model_dir, device, seed)
    plan = make_plan(db, root, clusters, seed, 21771675 if production else None)
    pack(root, db, plan, processes, threads)
    db.close()
    balance(root)
    verify(root, seed, production)
    (root/'READY').write_text('All checks passed. See report.json.\n')
    if cleanup:
        for path in [root/'crops.csv', root/'sku_pms_export.csv']:
            path.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--model-dir', type=Path, default=Path('models/siglip2-base-patch16-224'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--production', action='store_true', help='Require the full master table counts and all slices')
    parser.add_argument('--cleanup', action='store_true', help='Remove the two staged source CSVs after successful verification')
    build(**vars(parser.parse_args()))
