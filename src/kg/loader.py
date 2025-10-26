import json
import os
import random
from collections import defaultdict

from src.kg.utils import ngram_overlap
from src.utils.logger import logger


def load_doc2kg_from_folder(
    kg_dir,
    ents,
    attack_mode: str = "none",  # 'none', 'random', 'block_propagation'
    attack_ratio: float = 0.1,
    seed: int = None,
    log_path: str = None,  # ✅ 新增
):
    if seed is not None:
        random.seed(seed)

    logger.debug(f"Loading all triplets from {kg_dir}...")

    ents_set = set(ents)
    global_triplets = []

    for ent in ents:
        subkg_path = os.path.join(kg_dir, f"{ent.replace('/', '_')}.json")
        if not os.path.exists(subkg_path):
            continue
        try:
            with open(subkg_path, "r", encoding="utf-8") as fin:
                subkg = json.load(fin)
        except (json.JSONDecodeError, IOError):
            continue

        for seq, triplets in subkg.items():
            for triplet in triplets:
                if len(triplet) != 3:
                    continue
                h, r, t = triplet
                if ngram_overlap(h, ent) >= 0.90 or ngram_overlap(ent, h) >= 0.90:
                    h = ent
                if ngram_overlap(t, ent) >= 0.90 or ngram_overlap(ent, t) >= 0.90:
                    t = ent
                global_triplets.append((ent, seq, [h, r, t]))

    logger.debug(f"Total triplets loaded: {len(global_triplets)}")

    # 决定删除哪些
    num_to_delete = int(len(global_triplets) * attack_ratio)
    to_delete = set()
    print(f"deleting {num_to_delete} / {len(global_triplets)}")

    if attack_mode == "subset":
        num_to_keep = int(len(global_triplets) * attack_ratio)
        to_keep = set(random.sample(range(len(global_triplets)), num_to_keep))
        to_delete = set(range(len(global_triplets))) - to_keep
    elif attack_mode == "random":
        to_delete = set(random.sample(range(len(global_triplets)), num_to_delete))

    elif attack_mode == "block_propagation":
        bridge_indices = [
            i
            for i, (ent, _, [h, _, t]) in enumerate(global_triplets)
            if (h != ent and h in ents_set) or (t != ent and t in ents_set)
        ]
        non_bridge_indices = list(
            set(range(len(global_triplets))) - set(bridge_indices)
        )

        if len(bridge_indices) >= num_to_delete:
            to_delete = set(random.sample(bridge_indices, num_to_delete))
        else:
            to_delete = set(bridge_indices)
            remaining = num_to_delete - len(bridge_indices)
            if remaining > 0:
                to_delete.update(
                    random.sample(
                        non_bridge_indices, min(remaining, len(non_bridge_indices))
                    )
                )

    # 构建 doc2kg
    doc2kg = defaultdict(lambda: defaultdict(list))
    deleted_triplets = 0
    deleted_triplet_records = []

    for i, (ent, seq, triplet) in enumerate(global_triplets):
        if i in to_delete:
            deleted_triplets += 1
            if log_path is not None:
                deleted_triplet_records.append(
                    {"index": i, "ent": ent, "seq": seq, "triplet": triplet}
                )
            continue
        doc2kg[ent][seq].append(triplet)
        

    logger.debug(f"Deleted triplets: {deleted_triplets} | Mode: {attack_mode}")

    return dict(doc2kg)


def load_musique_subkg_from_data(
    original_doc2kg: dict,
    ents: set,
    attack_mode: str = "none",  # 'none', 'random', 'block_propagation'
    attack_ratio: float = 0.1,
    seed: int = None,
    log_path: str = None,
):
    if seed is not None:
        random.seed(seed)

    ents_set = set(ents)
    global_triplets = []

    for ent in ents:
        if ent not in original_doc2kg:
            continue
        for seq, triplets in original_doc2kg[ent].items():
            for triplet in triplets:
                if len(triplet) != 3:
                    continue
                global_triplets.append((ent, seq, triplet))

    num_to_delete = int(len(global_triplets) * attack_ratio)
    to_delete = set()

    if attack_mode == "subset":
        num_to_keep = int(len(global_triplets) * attack_ratio)
        to_keep = set(random.sample(range(len(global_triplets)), num_to_keep))
        to_delete = set(range(len(global_triplets))) - to_keep
    elif attack_mode == "random":
        if num_to_delete > 0:
            to_delete = set(random.sample(range(len(global_triplets)), num_to_delete))
    elif attack_mode == "block_propagation":
        bridge_indices = [
            i
            for i, (ent, _, [h, _, t]) in enumerate(global_triplets)
            if (h != ent and h in ents_set) or (t != ent and t in ents_set)
        ]
        non_bridge_indices = list(
            set(range(len(global_triplets))) - set(bridge_indices)
        )

        if len(bridge_indices) >= num_to_delete:
            if num_to_delete > 0:
                to_delete = set(random.sample(bridge_indices, num_to_delete))
        else:
            to_delete = set(bridge_indices)
            remaining = num_to_delete - len(bridge_indices)
            if remaining > 0:
                to_delete.update(
                    random.sample(
                        non_bridge_indices, min(remaining, len(non_bridge_indices))
                    )
                )

    doc2kg = defaultdict(lambda: defaultdict(list))
    for i, (ent, seq, triplet) in enumerate(global_triplets):
        if i in to_delete:
            continue
        doc2kg[ent][seq].append(triplet)

    return dict(doc2kg)
