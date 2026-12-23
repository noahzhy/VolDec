"""Catalog-only SigLIP2 features and mutual-neighbor Louvain partition."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
import random
import re
import unicodedata

import cv2
import numpy as np

from catalog import save

SPEC = re.compile(r'(\d+(?:\.\d+)?)\s*(ml|kg|(?:fl\s*)?oz|cm|mm|pcs|ct|片|支|袋|装|号|l|g)(?![a-z])', re.I)


def parse(title):
    title = unicodedata.normalize('NFKC', title).lower()
    units = {'l': ('ml', 1000), 'kg': ('g', 1000), 'cm': ('mm', 10)}
    sizes = []
    for value, unit in SPEC.findall(title):
        if unit.endswith('oz'):
            unit = 'oz'
        unit, mult = units.get(unit, (unit, 1))
        sizes.append((unit, round(float(value) * mult, 5)))
    return re.sub(r'[\W_]+', '', SPEC.sub('', title)), tuple(sorted(sizes))


def foreground(jpeg, meta):
    a = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    x, y, r, b = (round(z * 384) for z in meta['content_box'])
    a = a[y:b, x:r]
    mask = (a.min(axis=2) < 231).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, -1] >= max(5, mask.size * .0008)
    keep[0] = False
    mask = keep[labels].astype(np.uint8)
    if not mask.any():
        mask[:] = 1
    x, y, w, h = cv2.boundingRect(mask)
    lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB)
    # Foreground normalized color histogram, square root for Bhattacharyya similarity.
    hist = cv2.calcHist([lab], [0, 1, 2], mask, [4, 8, 8], [0, 256]*3).ravel()
    hist = np.sqrt(hist / hist.sum())
    scale = 210 / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    img = np.full((224, 224, 3), 255, np.uint8)
    i, j = (224 - nh)//2, (224 - nw)//2
    img[i:i+nh, j:j+nw] = cv2.resize(a[y:y+h, x:x+w], (nw, nh))[:, :, ::-1]
    return img, hist, w / h


def extract(db, model_dir, device, batch_size=128):
    import torch
    from transformers import SiglipVisionModel
    cv2.setNumThreads(1)
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device.startswith('cuda') else torch.float32
    model = SiglipVisionModel.from_pretrained(str(model_dir), local_files_only=True)
    model = model.to(device=device, dtype=dtype).eval()
    ids, names, hist, aspect, hashes, vectors = [], [], [], [], [], []
    cursor = db.execute('SELECT sku,title,jpeg,metadata FROM anchors WHERE jpeg IS NOT NULL ORDER BY sku')
    with torch.inference_mode():
        while rows := cursor.fetchmany(batch_size):
            batch = []
            for sku, title, jpeg, metadata in rows:
                meta = json.loads(metadata)
                img, color, ar = foreground(jpeg, meta)
                ids.append(sku)
                names.append(parse(title))
                hist.append(color)
                aspect.append(ar)
                hashes.append(meta['image_hash'])
                batch.append(img)
            pixels = np.stack(batch)
            tensor = torch.frombuffer(pixels, dtype=torch.uint8).reshape(pixels.shape).permute(0, 3, 1, 2)
            tensor = tensor.to(device=device, dtype=dtype) / 127.5 - 1
            z = model(pixel_values=tensor).pooler_output.float()
            vectors.append(np.asarray(torch.nn.functional.normalize(z).tolist(), dtype=np.float32))
            if len(vectors) % 50 == 0:
                print('Catalog features', len(ids), flush=True)
    if not ids:
        raise RuntimeError('No usable white catalog images')
    features = np.concatenate(vectors)
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite catalog embeddings')
    return ids, names, np.stack(hist), aspect, hashes, features


def communities(features, colors, names, hashes, aspect, seed):
    import faiss
    import networkx as nx
    faiss.omp_set_num_threads(12)
    n, dim = features.shape
    index = faiss.IndexFlatIP(dim)
    index.add(features)
    scores, neighbors = index.search(features, min(n, 16))
    mutual = [set(row) for row in neighbors]
    graph = nx.Graph()
    # Collapse byte-identical catalog views before Louvain, including groups larger than k.
    first = {}
    rep = [first.setdefault(h, i) for i, h in enumerate(hashes)]
    def compatible(i, j, s):
        if s < .83 or max(aspect[i],aspect[j]) > 1.55*min(aspect[i],aspect[j]):
            return 0
        color = float(colors[i] @ colors[j])
        if color < .57:
            return 0
        a, sizes_a = names[i]
        b, sizes_b = names[j]
        text = SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0
        spec_match = bool({u for u, _ in sizes_a} & {u for u, _ in sizes_b})
        if s < .955 and text < (.62 if spec_match else .68):
            return 0
        return (float(s)-.75) * color * (.5 + text)

    for i, row in enumerate(neighbors):
        for s, j in zip(scores[i], row):
            j = int(j)
            if i >= j or i not in mutual[j] or rep[i] == rep[j] or s < .78:
                continue
            weight = compatible(i, j, s)
            if weight:
                graph.add_edge(rep[i], rep[j], weight=weight)
    blocks = {}
    if graph.number_of_edges():
        for block in nx.community.louvain_communities(graph, seed=seed, weight='weight'):
            blocks.update(dict.fromkeys(block, min(block)))
    groups = defaultdict(list)
    for i, root in enumerate(rep):
        groups[blocks.get(root, root)].append(i)
    # Eliminate long chains connected only by a brand or common packaging.
    # Every representative must be compatible with all existing group members.
    refined = []
    for group in groups.values():
        pieces = []
        identical = defaultdict(list)
        for i in group:
            identical[rep[i]].append(i)
        for i in sorted(identical):
            for piece in pieces:
                if all(compatible(i,j,features[i] @ features[j]) for j in piece):
                    piece.append(i)
                    break
            else:
                pieces.append([i])
        refined.extend([v for i in piece for v in identical[i]] for piece in pieces)
    return refined


def describe(group, names, aspect):
    delta = max(aspect[i] for i in group) / min(aspect[i] for i in group) - 1
    if len(group) == 1:
        return 'Easy', 'easy', delta
    specs = defaultdict(dict)
    for i in group:
        for unit, num in names[i][1]:
            if num > 0:
                specs[unit][i] = max(num, specs[unit].get(i, 0))
    ratio = max((max(v.values()) / min(v.values()) for v in specs.values()), default=1)
    if ratio > 1:
        sub = 'type_ar' if delta >= .10 else 'type_scale' if ratio >= 1.30 else 'type_microtext'
        return 'Volume-Confused', sub, delta
    return 'Flavor-Confused', 'flavor', delta


def cluster(db, work, model_dir, device, seed):
    path = work/'clusters.json'
    if path.exists():
        return json.loads(path.read_text())
    ids, names, hist, aspect, hashes, features = extract(db, model_dir, device)
    groups = communities(features, hist, names, hashes, aspect, seed)
    result = {}
    for group in groups:
        label, subtype, delta = describe(group, names, aspect)
        cid = 'c' + min(ids[i] for i in group)
        for i in group:
            result[ids[i]] = dict(cluster_id=cid, cluster_type=label, subtype=subtype,
                                  fg_ar=aspect[i], delta_ar=delta)
    save(path, result)
    print('White SKUs by class', Counter(r['cluster_type'] for r in result.values()), flush=True)
    return result


def holdout(clusters, counts, seed):
    groups = defaultdict(list)
    for sku, item in clusters.items():
        groups[item['cluster_id']].append(sku)
    strata = defaultdict(list)
    for cid, group in groups.items():
        if all(counts[s] >= 1 for s in group):
            strata[clusters[group[0]]['cluster_type']].append(cid)
    rng = random.Random(seed)
    split = {}
    for label in sorted(strata):
        ids = sorted(strata[label])
        rng.shuffle(ids)
        # Leave a training cluster in each stratum whenever possible.
        n = max(1, round(len(ids)*.10)) if label != 'Easy' and len(ids) >= 2 else 0
        split.update(dict.fromkeys(ids[:n], 'test_unseen_clusters'))
        cold = [c for c in ids[n:] if all(counts[s] >= 2 for s in groups[c])]
        k = min(len(cold), max(0, len(ids)-n-1), max(1, round(.05*len(ids))))
        split.update(dict.fromkeys(cold[:k], 'test_coldstart'))
    return {s: split.get(r['cluster_id'], 'train_full') for s, r in clusters.items()}
