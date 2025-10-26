import json
from typing import Dict, List, Tuple

from ..kg.utils import Node, NodeWithScore


def load_data(data_path: str, dataset: str) -> List[Dict]:
    """Loads data from the specified path based on the dataset type."""
    data = []
    with open(data_path, "r", encoding="utf-8") as f:
        if dataset == "musique":
            for line in f:
                data.append(json.loads(line))
        else:  # hotpotqa, trivia
            data = json.load(f)
    return data


def process_sample(
    sample: Dict, dataset: str
) -> Tuple[str, str, List[str], Dict, List[Dict]]:
    """Processes a single data sample to extract relevant information."""
    if dataset == "hotpotqa":
        qid = sample["_id"]
        question = sample["question"]
        ents = list(set([ctx[0] for ctx in sample["context"]]))
        chunks_index = {
            ctx[0]: {str(i): p for i, p in enumerate(ctx[1])}
            for ctx in sample["context"]
        }
        doc_chunks_dicts = [
            {"id": f"{ctx[0]}##{i}", "text": f"{ctx[0]}: {p}"}
            for ctx in sample["context"]
            for i, p in enumerate(ctx[1])
        ]
    elif dataset == "musique":
        qid = sample["id"]
        question = sample["question"]
        ents = list(set([p["title"] for p in sample["paragraphs"]]))
        
        chunks_index = {}
        doc_chunks_dicts = []
        seen_node_ids = set()

        for para in sample["paragraphs"]:
            ent = para["title"]
            idx, seq = para["idx"], para.get("seq", 0)
            node_id = f"{idx}##{ent}##{seq}"
            
            if node_id in seen_node_ids:
                continue
            seen_node_ids.add(node_id)
            
            node_text = f"{ent}: {para['paragraph_text']}"
            doc_chunks_dicts.append({"id": node_id, "text": node_text})
            
            if ent not in chunks_index:
                chunks_index[ent] = {}
            chunks_index[ent][f"{idx}##{seq}"] = node_text
    else:  # trivia
        qid = sample["_id"]
        question = sample["question"]
        ents = list(set([ctx[0] for ctx in sample["context"]]))
        chunks_index = {
            ctx[0]: {str(i): p for i, p in enumerate(ctx[1])}
            for ctx in sample["context"]
        }
        doc_chunks_dicts = [
            {"id": f"{ctx[0]}##{i}", "text": f"{ctx[0]}: {p}"}
            for ctx in sample["context"]
            for i, p in enumerate(ctx[1])
        ]
    return qid, question, ents, chunks_index, doc_chunks_dicts


def load_full_corpus(
    data: List[Dict], dataset: str
) -> Tuple[List[NodeWithScore], Dict, List[str]]:
    """Loads and processes all document chunks from the dataset into a single corpus."""
    doc_chunks = []
    chunks_index = {}
    ents = set()
    seen_node_ids = set()

    for sample in data:
        _, _, sample_ents, sample_chunks_index, sample_doc_chunks_dicts = process_sample(
            sample, dataset
        )
        ents.update(sample_ents)
        for ent, passages in sample_chunks_index.items():
            if ent not in chunks_index:
                chunks_index[ent] = {}
            chunks_index[ent].update(passages)

        for d in sample_doc_chunks_dicts:
            if d["id"] not in seen_node_ids:
                doc_chunks.append(NodeWithScore(Node(id_=d["id"], text=d["text"]), score=1.0))
                seen_node_ids.add(d["id"])

    return doc_chunks, chunks_index, list(ents)
