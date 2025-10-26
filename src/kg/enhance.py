from typing import Any, Dict, List, Set

import networkx as nx

from src.kg.utils import Node, NodeWithScore, ngram_overlap


def kg_enhanced_retrieve(
    initial_nodes: List[NodeWithScore],
    all_valid_ents: Set[str],
    doc_to_kg_map: Dict[str, Dict[str, List[List[str]]]],
    chunks_index: Dict[str, Dict[str, str]],
    dataset_type: str = "hotpotqa",
    expansion_hops: int = 1,
) -> List[NodeWithScore]:
    """
    Enhances an initial list of retrieved nodes by expanding it with information
    from a Knowledge Graph (KG).
    """
    top_k = len(initial_nodes)
    retrieved_ids = set()
    retrieved_ents = set()
    highly_related_ents = set()
    textid2score = {}
    ent_count = {}
    ent_score = {}

    for i, node in enumerate(initial_nodes):
        node_id = node.node.id_
        retrieved_ids.add(node_id)
        textid2score[node_id] = node.score

        if dataset_type in ["hotpotqa", "trivia"]:
            entity, _ = node_id.split("##")
        elif dataset_type == "musique":
            _, entity, _ = node_id.split("##")
        else:
            raise ValueError(f"Unsupported dataset_type: {dataset_type}")

        if i < (top_k // 2) and entity in retrieved_ents:
            highly_related_ents.add(entity)
        retrieved_ents.add(entity)

        ent_count.setdefault(entity, 0)
        ent_score.setdefault(entity, 0.0)
        ent_count[entity] += 1
        ent_score[entity] += node.score

    sorted_ents = sorted(ent_count.keys(), key=lambda x: (ent_score.get(x, 0) / ent_count.get(x, 1)), reverse=True)
    for ent in sorted_ents[:min(2, len(sorted_ents))]:
        highly_related_ents.add(ent)

    additional_ents = set()
    for node in initial_nodes:
        node_id = node.node.id_
        if dataset_type in ["hotpotqa", "trivia"]:
            entity, seq_str = node_id.split("##")
            kg_key = seq_str
        elif dataset_type == "musique":
            _, entity, kg_key = node_id.split("##")
        else:
            raise ValueError(f"Unsupported dataset_type: {dataset_type}")

        if entity not in doc_to_kg_map or kg_key not in doc_to_kg_map[entity]:
            continue

        for h, _, t in doc_to_kg_map[entity][kg_key]:
            for ent in [h, t]:
                if ent in all_valid_ents and ent not in retrieved_ents:
                    additional_ents.add(ent)
                    ent_count.setdefault(ent, 0)
                    ent_score.setdefault(ent, 0.0)
                    ent_count[ent] += 1
                    ent_score[ent] += node.score

    related_ents = set()
    current_expansion_front = additional_ents.union(retrieved_ents)

    for _ in range(expansion_hops):
        related_ents.update(current_expansion_front)
        next_expansion_front = set()
        for ent in current_expansion_front:
            if ent not in doc_to_kg_map:
                continue

            for kg_key, triples in doc_to_kg_map[ent].items():
                if not triples:
                    continue

                if dataset_type in ["hotpotqa", "trivia"]:
                    ctx_id = f"{ent}##{kg_key}"
                elif dataset_type == "musique":
                    matched = [k for k in chunks_index.get(ent, {}) if k.endswith(f'##{kg_key}')]
                    if not matched:
                        continue
                    idx_str = matched[0].split('##')[0]
                    ctx_id = f'{idx_str}##{ent}##{kg_key}'
                else:
                    raise ValueError(f"Unsupported dataset_type: {dataset_type}")

                if ctx_id in retrieved_ids:
                    continue

                for h, _, t in triples:
                    for candidate in [h, t]:
                        if candidate in all_valid_ents and candidate not in related_ents:
                            next_expansion_front.add(candidate)
                            ent_count.setdefault(candidate, 0)
                            ent_score.setdefault(candidate, 0.0)
                            ent_count[candidate] += 1
                            ent_score[candidate] += ent_score.get(ent, 0.0) / (ent_count.get(ent, 1))
        current_expansion_front = next_expansion_front

    related_ents.update(current_expansion_front)
    additional_ids = set()
    avg_score = sum(n.score for n in initial_nodes) / len(initial_nodes) if initial_nodes else 0
    ents_to_add_chunks_from = related_ents - retrieved_ents

    for ent in ents_to_add_chunks_from:
        if ent not in chunks_index or not chunks_index[ent]:
            continue
        for chunk_key in chunks_index[ent]:
            if dataset_type in ["hotpotqa", "trivia"]:
                ctx_id = f"{ent}##{chunk_key}"
            elif dataset_type == "musique":
                idx_str, seq_str = chunk_key.split('##')
                ctx_id = f'{idx_str}##{ent}##{seq_str}'
            else:
                raise ValueError(f"Unsupported dataset_type: {dataset_type}")

            if ctx_id in retrieved_ids:
                continue

            additional_ids.add(ctx_id)
            textid2score[ctx_id] = (ent_score.get(ent, 0.0) + avg_score) / (ent_count.get(ent, 1) + 1)

    added_nodes = []
    for ctx_id in additional_ids:
        if dataset_type in ["hotpotqa", "trivia"]:
            ent, seq_str = ctx_id.split("##")
            chunk_key = seq_str
        elif dataset_type == "musique":
            idx_str, ent, seq_str = ctx_id.split("##")
            chunk_key = f"{idx_str}##{seq_str}"
        else:
            raise ValueError(f"Unsupported dataset_type: {dataset_type}")

        if ent in chunks_index and chunk_key in chunks_index[ent]:
            ctx_text = chunks_index[ent][chunk_key]
            node = Node(id_=ctx_id, text=ctx_text)
            added_nodes.append(NodeWithScore(node=node, score=textid2score.get(ctx_id, 0.0)))

    added_nodes.sort(key=lambda x: x.score, reverse=True)
    return initial_nodes + added_nodes


def graph_based_filter(
    initial_nodes: List[NodeWithScore],
    query: str,
    doc_to_kg_map: Dict[str, Dict[str, List[List[str]]]],
    chunks_index: Dict[str, Dict[str, str]],
    reranker: Any,
    top_k: int,
    dataset_type: str = "hotpotqa",
    device: str = "cuda:0",
) -> List[NodeWithScore]:
    """
    Filters and reranks a list of nodes using a dynamically constructed knowledge graph.
    """
    if not initial_nodes:
        return []

    g = nx.MultiGraph()
    all_ents_in_graph = set()
    all_rels_in_graph = set()

    for node_with_score in initial_nodes:
        node_id = node_with_score.node.id_
        if dataset_type == "hotpotqa" or dataset_type == "trivia":
            entity, seq_str = node_id.split("##")
            idx_seq_str = seq_str
        else:  # musique
            _, entity, seq_str = node_id.split("##")
            idx_seq_str = f"{_}##{seq_str}"

        all_ents_in_graph.add(entity)
        if (entity not in doc_to_kg_map) or (idx_seq_str not in doc_to_kg_map[entity]):
            continue

        for h, r, t in doc_to_kg_map[entity][idx_seq_str]:
            g.add_edge(
                h.strip(),
                t.strip(),
                rel=r.strip(),
                source=node_id,
                weight=node_with_score.score,
            )
            all_ents_in_graph.add(h.strip())
            all_ents_in_graph.add(t.strip())
            all_rels_in_graph.add(r.strip())

    mentioned_ents = {
        ent for ent in all_ents_in_graph if ngram_overlap(ent, query) >= 0.6
    }
    mentioned_rels = {
        rel for rel in all_rels_in_graph if ngram_overlap(rel, query) >= 0.6
    }

    for node in initial_nodes:
        node_id = node.node.id_
        if dataset_type == "hotpotqa" or dataset_type == "trivia":
            entity, seq_str = node_id.split("##")
            idx_seq_str = seq_str
        else:
            _, entity, seq_str = node_id.split("##")
            idx_seq_str = f"{_}##{seq_str}"

        if (entity not in doc_to_kg_map) or (idx_seq_str not in doc_to_kg_map[entity]):
            continue

        for h, r, t in doc_to_kg_map[entity][idx_seq_str]:
            if (
                (h in mentioned_ents)
                and (r in mentioned_rels)
                and (t not in mentioned_ents)
            ):
                mentioned_ents.add(t)
            if (
                (t in mentioned_ents)
                and (r in mentioned_rels)
                and (h not in mentioned_ents)
            ):
                mentioned_ents.add(h)

    connected_components = list(nx.connected_components(g))
    sorted_components = sorted(connected_components, key=len, reverse=True)

    candidate_node_id_groups = []
    for component in sorted_components:
        if not any(ent in mentioned_ents for ent in component):
            continue

        subgraph = g.subgraph(component)
        if len(subgraph.edges) > 0:
            mst = nx.maximum_spanning_tree(subgraph, weight="weight")
            path_nodes = [
                edge_data["source"]
                for _, _, edge_data in mst.edges(data=True)
                if edge_data.get("source") != "query"
            ]
            if path_nodes:
                candidate_node_id_groups.append(path_nodes)

    candidate_texts = []
    for id_group in candidate_node_id_groups:
        full_text = ""
        for node_id in sorted(list(set(id_group))):
            if dataset_type == "hotpotqa" or dataset_type == "trivia":
                ent, seq_str = node_id.split("##")
                idx_seq_str = seq_str
            else:
                _, ent, seq_str = node_id.split("##")
                idx_seq_str = f"{_}##{seq_str}"

            if ent in chunks_index and idx_seq_str in chunks_index[ent]:
                full_text += chunks_index[ent][idx_seq_str] + " "
        candidate_texts.append(full_text.strip())

    if not candidate_texts:
        scores = reranker.compute_score_single_gpu(
            [(query, n.node.text) for n in initial_nodes], device=device
        )
        sorted_indices = sorted(
            range(len(scores)), key=lambda k: scores[k], reverse=True
        )
        return [initial_nodes[i] for i in sorted_indices[:top_k]]

    scores = reranker.compute_score_single_gpu([(query, text) for text in candidate_texts], device=device)
    sorted_indices = sorted(range(len(scores)), key=lambda k: scores[k], reverse=True)

    final_node_ids = set()
    for i in sorted_indices:
        path_ids = set(candidate_node_id_groups[i])
        if len(final_node_ids.union(path_ids)) > top_k:
            continue
        final_node_ids.update(path_ids)

    if len(final_node_ids) < top_k // 2:
        remaining = [
            (query, n.node.text)
            for n in initial_nodes
            if n.node.id_ not in final_node_ids
        ]
        if len(remaining) > 0:
            scores = reranker.compute_score_single_gpu(remaining, device=device)
            sorted_remaining = sorted(
                range(len(scores)), key=lambda i: scores[i], reverse=True
            )
            for i in sorted_remaining:
                if initial_nodes[i].node.id_ not in final_node_ids:
                    final_node_ids.add(initial_nodes[i].node.id_)
                if len(final_node_ids) >= top_k:
                    break

    node_map = {n.node.id_: n for n in initial_nodes}
    final_nodes = [node_map[nid] for nid in final_node_ids if nid in node_map]
    return final_nodes


def naive_postprocessor(
    nodes: List[NodeWithScore], dataset: str = "hotpotqa"
) -> List[NodeWithScore]:
    """Sort and clean up node text presentation for naive formatting."""
    entity_order = {}
    sorted_nodes = []

    for i, node in enumerate(nodes):
        node_id = node.node.id_
        if dataset in ["hotpotqa", "trivia"]:
            ent, seq_str = node_id.split("##")
            ctx_seq = int(seq_str)
        elif dataset == "musique":
            idx_str, ent, seq_str = node_id.split("##")
            ctx_seq = i  # use input order as fallback for musique
        else:
            raise ValueError(f"Unsupported dataset type: {dataset}")

        if ent not in entity_order:
            entity_order[ent] = len(entity_order)

        sorted_nodes.append((ent, ctx_seq, node))

    sorted_nodes.sort(key=lambda x: (entity_order[x[0]], x[1]))
    sorted_nodes = [node for _, _, node in sorted_nodes]

    prev_ent = ""
    for i in range(len(sorted_nodes)):
        node_with_score = sorted_nodes[i]
        node = node_with_score.node
        new_text = node.text

        if dataset in ["hotpotqa", "trivia"]:
            temp_ent = node.id_.split("##")[0]
        elif dataset == "musique":
            temp_ent = node.id_.split("##")[1]
        else:
            raise ValueError(f"Unsupported dataset type: {dataset}")

        if prev_ent == temp_ent:
            prefix = f"{temp_ent}: "
            if new_text.startswith(prefix):
                new_text = new_text[len(prefix) :]

        if i < len(sorted_nodes) - 1:
            if dataset in ["hotpotqa", "trivia"]:
                next_ent = sorted_nodes[i + 1].node.id_.split("##")[0]
            elif dataset == "musique":
                next_ent = sorted_nodes[i + 1].node.id_.split("##")[1]
            else:
                raise ValueError(f"Unsupported dataset type: {dataset}")

            if next_ent != temp_ent:
                new_text += "\n"

        if new_text != node.text:
            new_node = Node(id_=node.id_, text=new_text)
            sorted_nodes[i] = NodeWithScore(node=new_node, score=node_with_score.score)

        prev_ent = temp_ent

    return sorted_nodes
