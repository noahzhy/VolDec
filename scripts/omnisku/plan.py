"""Read only the two master tables and allocate scenes before any real downloads."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import random
import re

from catalog import save
from cluster import holdout

COORD = r'_[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?'
SCENE = re.compile(r'(?:^|/)([a-f0-9]{32})(?:' + COORD + r'){4,5}\.[a-z]+$', re.I)
SCENE_FIELDS = ('SceneId', 'SceneID', 'BatchId', 'ImgUrl', 'ImageUrl', 'OriginalImageUrl')
ORDER_FIELDS = ('DeviceId', 'CaptureTime', 'Timestamp')
TESTS = ('test_unseen_clusters', 'test_coldstart')


def scene_id(url, explicit=''):
    if explicit:
        return 'source:' + explicit
    match = SCENE.search(url.split('?')[0])
    if match:
        return 'frame:' + match[1].lower()
    return 'url:' + hashlib.sha256(url.encode()).hexdigest()


def read_pools(path, ids, blocked, stats):
    pools = defaultdict(list)
    extra = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        u, s = header.index('CropUrl'), header.index('ProductIds')
        scene = [header.index(k) for k in SCENE_FIELDS if k in header]
        order = [header.index(k) for k in ORDER_FIELDS if k in header]
        for row in reader:
            stats['crop_rows'] += 1
            url, sku = row[u].strip(), row[s].strip()
            if sku not in ids:
                stats['unknown_or_excluded_sku' if sku.isdecimal() else 'ambiguous_or_invalid_id'] += 1
            elif not url.startswith(('https://', 'http://')) or url in blocked:
                stats['invalid_or_pms_url'] += 1
            else:
                pools[sku].append(url)
                if scene or order:
                    extra[url] = (next((row[i].strip() for i in scene if row[i].strip()), ''),
                                  tuple(row[i] for i in order))
    return pools, extra


def spread(urls, extra, rng, target):
    # Even coverage on the first pass. Later passes fill blocked slots.
    seq = sorted(set(urls), key=(lambda u: (extra.get(u, ('', ()))[1], u)) if extra else None)
    n = len(seq)
    k = min(target, n)
    buckets = []
    for i in range(k):
        section = seq[n*i//k:n*(i+1)//k]
        rng.shuffle(section)
        buckets.append(section)
    rng.shuffle(buckets)
    while buckets:
        for section in buckets:
            yield section.pop()
        buckets = [s for s in buckets if s]


def choose(urls, extra, role, allow_val, assigned, used, rng):
    test = role in TESTS
    nv = min(2, len(urls)-2) if allow_val and not test and len(urls) >= 3 else 0
    nt = min(2 if test else 8, len(urls)-nv)
    quota = {role: nt, 'val_seen': nv}
    selected, repeats, scenes = [], [], set()

    def accept(url, scene):
        if url in used:
            return False
        split = assigned.get(scene)
        if split is None:
            # Prefer training for rare classes, then reserve validation before filling training.
            split = role if not any(r['split'] == role for r in selected) or not quota['val_seen'] else 'val_seen'
        if not quota.get(split):
            return False
        assigned[scene] = split
        quota[split] -= 1
        used.add(url)
        scenes.add(scene)
        selected.append(dict(source_url=url, split=split, scene_id=scene))
        return True

    for url in spread(urls, extra, rng, nt+nv):
        scene = scene_id(url, extra.get(url, ('',))[0])
        if scene in scenes:
            repeats.append((url, scene))
        else:
            accept(url, scene)
        if not sum(quota.values()):
            break
    if not test:
        # In scarce scenes, keep the training examples even if validation is impossible.
        quota[role] = 8 - sum(r['split'] == role for r in selected)
        for url, scene in repeats:
            if not quota[role]:
                break
            if assigned[scene] == role:
                accept(url, scene)
    return selected


def make_plan(db, root, clusters, seed, expected):
    work = root/'work'
    path = work/'plan.jsonl'
    if path.exists():
        return path
    pms = {}
    blocked = set()
    for sku, url, reals in db.execute('SELECT sku,url,real_urls FROM anchors ORDER BY sku'):
        pms[sku] = json.loads(reals)
        if url:
            blocked.add(url)
    stats = Counter()
    pools, extra = read_pools(root/'crops.csv', pms, blocked, stats)
    if expected and stats['crop_rows'] != expected:
        raise ValueError(f"Expected {expected} rows, found {stats['crop_rows']}")
    counts = Counter({s:len(v) for s,v in pools.items()})
    roles = holdout(clusters, counts, seed)
    rng = random.Random(seed)
    order = sorted(pms)
    rng.shuffle(order)
    order.sort(key=lambda s: (roles.get(s) not in TESTS, counts[s]+len(pms[s]) > 2))
    assigned, used = {}, set()
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as out:
        for sku in order:
            white = sku in clusters
            role = roles.get(sku, 'train_full')
            urls = pools.pop(sku, [])
            if role not in TESTS:
                urls.extend(pms[sku])
            fallback = dict(cluster_id='r'+sku, cluster_type='Real-only', subtype='real_only',
                            delta_ar=None, fg_ar=None)
            if len(urls) < (1 if white else 2):
                stats['ineligible_before_sampling'] += 1
                continue
            selected = choose(urls, extra, role, white, assigned, used, rng)
            if sum(r['split'] == role for r in selected) < (1 if white else 2):
                stats['insufficient_after_scene_split'] += 1
                continue
            for sample in selected:
                stats['planned_'+sample['split']] += 1
                stats['scene_'+sample['scene_id'].split(':')[0]] += 1
                sample['origin'] = 'pms' if sample['source_url'] in pms[sku] else 'crops'
            stats['planned_catalog_white'] += int(white)
            stats['planned_skus'] += 1
            out.write(json.dumps(dict(sku_id=sku, role=role, has_white=white,
                                      samples=selected, **clusters.get(sku, fallback)))+'\n')
    save(root/'sampling_stats.json', stats)
    print(dict(stats), flush=True)
    tmp.replace(path)
    return path
