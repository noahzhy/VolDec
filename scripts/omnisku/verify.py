"""Independent shard validation and export of training and evaluation manifests."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from catalog import DEFAULT, save
from pack import SPLITS
from plan import TESTS
from report import markdown

SCHEMA = pa.schema([(k, pa.string()) for k in (
    'sample_key','sku_id','cluster_id','cluster_type','subtype','domain','split','partition',
    'availability','shard','scene_id','one_shot_role','origin')] +
    [('offset',pa.int64()), ('size',pa.int32()), ('fg_ar',pa.float32()), ('delta_ar',pa.float32())])


def check(ok, message):
    if not ok:
        raise ValueError(message)


def inspect_image(jpeg, meta):
    image = Image.open(io.BytesIO(jpeg))
    check(image.format == 'JPEG' and image.size == (384,384) and image.mode == 'RGB', 'Bad JPEG')
    w, h, p = meta['orig_w'], meta['orig_h'], meta['prepad']
    check(math.isclose(meta['orig_ar'], w/h), 'Original aspect ratio')
    w, h = w+2*p, h+2*p
    scale = 384/max(w,h)
    nw, nh = max(1,round(w*scale)), max(1,round(h*scale))
    x, y = (384-nw)//2, (384-nh)//2
    check(meta['content_box'] == [v/384 for v in [x,y,x+nw,y+nh]], 'Incorrect content box')
    pixels = np.asarray(image).astype(np.int16)
    # JPEG DCT and subsampling can affect pixels near the pasted content.
    mask = np.ones((384,384), dtype=bool)
    mask[max(0,y-16):y+nh+16, max(0,x-16):x+nw+16] = False
    if mask.any():
        check(np.abs(pixels[mask]-128).max() <= 3, 'Gray padding corrupted')
        return True
    return False


def stage_lists(root, train, profiles, seed):
    twins, easy = [], []
    for sku in sorted(train):
        info = profiles[sku]
        if info['availability'] == 'has_both':
            (easy if info['subtype']=='easy' else twins).append(sku)
    rng = random.Random(seed)
    mixed = twins + rng.sample(easy, min(len(easy), round(len(twins)/3)))
    save(root/'sorted_train_skus.json', sorted(train))
    save(root/'stage2_twin_skus.json', {s:profiles[s] for s in sorted(mixed)})
    return dict(stage1_skus=len(train), stage2_twins=len(twins),
                stage2_easy=len(mixed)-len(twins), stage2_skus=len(mixed))


def export_failures(root, db):
    catalog = sqlite3.connect(root/'work/catalog.db')
    with (root/'failed_urls.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stage','source_url','reason'])
        writer.writerows(catalog.execute("SELECT 'pms',url,reason FROM failures"))
        writer.writerows(db.execute("SELECT 'real',url,reason FROM errors"))
    catalog.close()


def verify(root, seed=42, production=False):
    db = sqlite3.connect(root/'work/pack.db')
    state = json.loads(db.execute('SELECT state FROM progress').fetchone()[0])
    check(state.get('complete'), 'Packing incomplete')
    db.execute('CREATE INDEX IF NOT EXISTS sample_shard ON samples(shard,offset)')
    export_failures(root, db)
    rng = random.Random(seed)
    skus, clusters, counts = defaultdict(set), defaultdict(set), defaultdict(Counter)
    scenes, urls, images, profiles, shots = {}, set(), {}, {}, defaultdict(dict)
    stats = {split:Counter(images=0, bytes=0, shards=0, decoded=0, checked_gray=0) for split in SPLITS}
    tmp = root/'index.tmp'
    with pq.ParquetWriter(tmp, SCHEMA, compression='zstd') as writer:
        for shard, n in db.execute('SELECT shard,count(*) FROM samples GROUP BY shard ORDER BY shard'):
            split = Path(shard).parent.name
            st = stats[split]
            st['bytes'] += (root/shard).stat().st_size
            st['shards'] += 1
            st['min_per_shard'] = min(n, st.get('min_per_shard',n))
            st['max_per_shard'] = max(n, st.get('max_per_shard',n))
            check(0 < n <= 5000, 'Invalid shard count')
            if production:
                check(n >= 2000, 'Production shard smaller than 2,000')
            if n < 2000:
                st['small_tail'] += 1
                check(st['small_tail'] == 1, 'Multiple undersized shards')
            decoded = set(rng.sample(range(n), min(n, 24)))
            batch = []
            with (root/shard).open('rb') as f:
                cursor = db.execute('SELECT key,offset,size,json_size,metadata FROM samples WHERE shard=? ORDER BY offset', (shard,))
                for i,(key,offset,size,jlen,metadata) in enumerate(cursor):
                    def member(suffix, length):
                        h = tarfile.TarInfo.frombuf(f.read(512), 'utf-8', 'strict')
                        check(h.name == key+'.'+suffix and h.size == length, f'Invalid member {key}')
                        data = f.read(length)
                        check(len(data)==length, 'Truncated data')
                        f.seek(-length%512, 1)
                        return data
                    check(offset == f.tell()+512, 'Index offset mismatch')
                    jpeg = member('jpg', size)
                    m = json.loads(member('json', jlen))
                    check(m == json.loads(metadata) and m['sample_key']==key and m['split']==split, 'Metadata mismatch')
                    check(hashlib.sha256(jpeg).hexdigest()==m['image_hash'], 'JPEG hash mismatch')
                    if i in decoded:
                        st['checked_gray'] += inspect_image(jpeg, m)
                        st['decoded'] += 1
                    sku, cid, role = m['sku_id'], m['cluster_id'], m['partition']
                    is_white = split == 'catalog_white'
                    check(m['is_clean_bg'] == is_white and m['domain'] == ('catalog_white' if is_white else 'real_crop'), 'Domain')
                    check(m['source_url'] not in urls, 'Duplicate URL')
                    urls.add(m['source_url'])
                    check(images.setdefault(m['image_hash'],role) == role, 'Image leakage')
                    if not is_white:
                        check(split == role or (split=='val_seen' and role=='train_full'), 'Partition mismatch')
                        scene = m['scene_id']
                        check(scenes.setdefault(scene,split)==split, 'Scene leakage')
                        st['url_fallback' if scene.startswith('url:') else 'known_scene'] += 1
                    profiles[sku] = {k:m[k] for k in ('cluster_id','cluster_type','subtype','delta_ar','fg_ar','availability','partition')}
                    counts[split][sku] += 1
                    skus[split].add(sku)
                    clusters[split].add(cid)
                    st['images'] += 1
                    batch.append(dict(m, shard=shard, offset=offset, size=size))
                    if m['one_shot_role']:
                        check(split == 'test_coldstart', '1-shot outside coldstart')
                        shots[sku][m['one_shot_role']] = dict(sample_key=key, shard=shard, scene_id=m['scene_id'])
                check(f.read()==bytes(1024), 'Unexpected tar tail')
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    tmp.replace(root/'sku_to_shard_index.parquet')
    for sku, pair in shots.items():
        check(set(pair)=={'support','query'} and pair['support']['scene_id']!=pair['query']['scene_id'], '1-shot leakage')
    save(root/'test_1shot.json', shots)
    train = skus['train_full']
    check(skus['val_seen'] <= train, 'Unknown validation SKU')
    for i, split in enumerate(('train_full', *TESTS)):
        for other in ('train_full', *TESTS)[i+1:]:
            check(not skus[split] & skus[other], 'SKU leakage')
            check(not clusters[split] & clusters[other], 'Cluster leakage')
    for s, info in profiles.items():
        if info['availability'] == 'real_only':
            check(counts['train_full'][s] >= 2 and s not in skus['val_seen'] and s not in skus['catalog_white'], 'Invalid real-only')
        else:
            check(s in skus['catalog_white'] and s in skus[info['partition']], 'Missing anchor or real')
    for split in SPLITS:
        cap = {'train_full':8, 'catalog_white':1}.get(split, 2)
        check(max(counts[split].values(), default=0)<=cap, 'Sample cap')
        stats[split]['skus'] = len(skus[split])
        stats[split]['clusters'] = len(clusters[split])
        if production:
            check(skus[split], f'Empty production split {split}')
    if production:
        check(shots and {profiles[s]['cluster_type'] for s in skus['test_unseen_clusters']} ==
              {'Volume-Confused','Flavor-Confused'}, 'Missing test coverage')
    mix = stage_lists(root, train, profiles, seed)
    n = sum(st['images'] for st in stats.values())
    check(n == state['samples'] == pq.ParquetFile(root/'sku_to_shard_index.parquet').metadata.num_rows, 'Index length')
    size = sum(st['bytes'] for st in stats.values())
    extra = sum(p.stat().st_size for p in root.iterdir() if p.suffix in {'.parquet','.json','.csv'}
                and p.name not in {'crops.csv','sku_pms_export.csv'})
    check(size+extra < 49_999_000_000, '50 GB budget exceeded')
    report = dict(splits=stats, total_images=n, unique_skus=len(profiles), tar_bytes=size,
                  distribution=Counter(v['cluster_type'] for v in profiles.values()),
                  subtypes=Counter(v['subtype'] for v in profiles.values()),
                  availability=Counter(v['availability'] for v in profiles.values()), test_1shot_skus=len(shots),
                  duplicate_images=state['duplicate_images'], dropped_after_download=state['dropped_after_download'],
                  failed_real_urls=db.execute('SELECT COUNT(*) FROM errors').fetchone()[0],
                  catalog=json.loads((root/'work/catalog_complete.json').read_text()),
                  blacklist=json.loads((root/'blacklist_stats.json').read_text()),
                  sampling=json.loads((root/'sampling_stats.json').read_text()),
                  leak_checks='PASS: SKU, cluster, URL, known scene, 1-shot. Unknown scenes use URL identity only.',
                  **mix)
    save(root/'report.json', report)
    markdown(root, report)
    print(json.dumps(report, indent=2), flush=True)
    db.close()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--production', action='store_true')
    verify(**vars(parser.parse_args()))
