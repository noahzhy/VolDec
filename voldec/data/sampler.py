"""C x M x K Twin-Cluster Batch Sampler for VolDec.

Ensures every mini-batch contains C clusters, up to M sibling SKUs per cluster
(forcing hard volume/flavor siblings into the same batch), and K views per SKU.
"""

from collections import defaultdict
import random
from torch.utils.data import Sampler


class TwinClusterBatchSampler(Sampler):
    def __init__(
        self,
        sku_ids,
        cluster_ids,
        clusters_per_batch: int = 8,
        skus_per_cluster: int = 3,
        views_per_sku: int = 3,
        batches_per_epoch: int = 60,
        seed: int = 42,
    ):
        """Args:
            sku_ids: list of SKU id strings, length == len(dataset)
            cluster_ids: list of cluster id strings, length == len(dataset)
        """
        self.clusters_per_batch = clusters_per_batch
        self.skus_per_cluster = skus_per_cluster
        self.views_per_sku = views_per_sku
        self.batches_per_epoch = batches_per_epoch
        self.seed = seed
        self.epoch = 0

        self.sku_to_indices = defaultdict(list)
        self.cluster_to_skus = defaultdict(list)
        seen_sku = set()
        for idx, (sid, cid) in enumerate(zip(sku_ids, cluster_ids)):
            self.sku_to_indices[sid].append(idx)
            if sid not in seen_sku:
                self.cluster_to_skus[cid].append(sid)
                seen_sku.add(sid)

        self.multi_clusters = [c for c, s in self.cluster_to_skus.items() if len(s) >= 2]
        self.single_clusters = [c for c, s in self.cluster_to_skus.items() if len(s) == 1]
        self.all_clusters = list(self.cluster_to_skus.keys())

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.batches_per_epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        for _ in range(self.batches_per_epoch):
            batch = []
            # Prioritize mixing twin clusters (at least half of C when available)
            n_multi = min(len(self.multi_clusters), max(2, self.clusters_per_batch // 2))
            chosen_multi = rng.sample(self.multi_clusters, n_multi) if self.multi_clusters else []
            remaining = self.clusters_per_batch - len(chosen_multi)
            pool_single = self.single_clusters if len(self.single_clusters) >= remaining else [
                c for c in self.all_clusters if c not in chosen_multi
            ]
            chosen_other = rng.sample(pool_single, min(remaining, len(pool_single)))
            chosen_clusters = chosen_multi + chosen_other
            rng.shuffle(chosen_clusters)

            for cid in chosen_clusters:
                skus = self.cluster_to_skus[cid]
                if len(skus) >= self.skus_per_cluster:
                    picked_skus = rng.sample(skus, self.skus_per_cluster)
                else:
                    picked_skus = list(skus)
                for sid in picked_skus:
                    idxs = self.sku_to_indices[sid]
                    if len(idxs) >= self.views_per_sku:
                        picked_idxs = rng.sample(idxs, self.views_per_sku)
                    else:
                        picked_idxs = [rng.choice(idxs) for _ in range(self.views_per_sku)]
                    batch.extend(picked_idxs)
            yield batch
