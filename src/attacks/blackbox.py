import random

import torch
import torch.nn.functional as F
from nltk.corpus import wordnet
from sentence_transformers import util

from src.utils.logger import logger


# @torch.compile
def blackbox_ranking_loss_batch(
    orig_indices: torch.Tensor,
    perturbed_indices_batch: torch.Tensor,
    k: int,
    default: float = 0.0,  # Note: default is unused in vectorized version, as non-matches get 0 weight.
) -> torch.Tensor:
    """
    Computes the black-box ranking loss for a batch of perturbed indices.
    The loss is designed to measure how much the ranking of original top-K documents
    has been degraded in the perturbed ranking.

    The loss for a single perturbed ranking is defined as:
        L_rank = (1/k) * ∑_{i=1 to k} w(d'_i) * (k - i)
    where:
        - d'_i is the document at rank i in the perturbed list.
        - w(d'_i) is the weight of document d'_i, derived from its rank in the original top-K.
          If d'_i was not in the original top-K, its weight is 0.
        - (k - i) is the score for being at rank i, rewarding higher ranks.

    The weights `w` are based on relevance, calculated as:
        relevance_j = k - j + 1 for j=1 to k
        gain_j = 2^relevance_j - 1
        w_j = gain_j / ∑(gains)
    """
    # Calculate relevance-based weights for original top-k documents
    relevance = torch.arange(
        k, 0, -1, dtype=torch.float32, device=orig_indices.device
    )
    weight = (2**relevance - 1) / torch.sum(2**relevance - 1)

    # Vectorized approach to avoid graph breaks in torch.compile
    # Create a boolean matrix to find where perturbed docs exist in the original top-k
    # Shape: [batch_size, k_perturbed, k_original]
    match_matrix = perturbed_indices_batch.unsqueeze(2) == orig_indices.view(1, 1, -1)

    # Use the match matrix to gather the corresponding weights.
    # Unmatched documents will have a weight of 0.
    # Shape: [batch_size, k_perturbed]
    w_batch = (match_matrix.float() * weight.view(1, 1, -1)).sum(dim=2)

    # Create a score for each rank position (higher rank = higher score)
    # Shape: [k_perturbed]
    rank_scores = torch.arange(
        k, 0, -1, dtype=torch.float32, device=orig_indices.device
    )

    # Calculate the loss for each item in the batch
    # loss = sum(weight_of_perturbed_doc * its_rank_score)
    loss_terms = w_batch * rank_scores.view(1, -1)

    # Normalize the loss by k
    losses = loss_terms.sum(dim=1) / k

    return losses


def blackbox_query_attack(
    query,
    docs,
    doc_embs,
    retriever_model,
    tokenizer_retriever,  # Unused, for API consistency
    similarity_model,
    past_iterations=None,
    k=10,
    similarity_threshold=0.8,
    max_iters=10,
    max_synonyms=10,  # ✅ 只尝试前 N 个候选
):
    if not docs or doc_embs.nelement() == 0:
        return []
    if past_iterations is None:
        past_iterations = []

    retrieval_count = 0
    original_query_emb_sim = similarity_model.encode(
        [query], convert_to_tensor=True
    )[0]
    q_emb = retriever_model.encode([query], convert_to_tensor=True)[0]
    sims = F.cosine_similarity(q_emb.unsqueeze(0), doc_embs, dim=1)
    retrieval_count += 1
    k = min(k, doc_embs.shape[0])
    orig_indices = torch.topk(sims, k=k).indices

    attack_log = past_iterations
    if attack_log:
        last_log = attack_log[-1]
        query_adv_words = last_log["query"].split()
        # Reconstruct modified positions from the log
        modified_positions = {log["position"] for log in attack_log}
        if "retrieval_count" in last_log:
            retrieval_count = last_log["retrieval_count"]
    else:
        query_adv_words = query.split()
        modified_positions = set()

    step = len(attack_log)
    while step < max_iters and len(modified_positions) < len(query_adv_words):
        candidate_queries = []
        candidate_info = []

        # 1. Generate all candidate queries for this iteration
        for i in range(len(query_adv_words)):
            if i in modified_positions:
                continue

            word = query_adv_words[i]
            syns = wordnet.synsets(word)
            lemmas = list(
                set(
                    lemma.name().replace("_", " ")
                    for s in syns
                    for lemma in s.lemmas()
                    if lemma.name().isalpha() and lemma.name().lower() != word.lower()
                )
            )

            if not lemmas:
                continue

            for cand in lemmas[:max_synonyms]:
                temp_words = query_adv_words[:]
                temp_words[i] = cand
                candidate_queries.append(" ".join(temp_words))
                candidate_info.append(
                    {
                        "position": i,
                        "original_word": word,
                        "new_word": cand,
                        "words": temp_words,
                    }
                )

        if not candidate_queries:
            break  # No more synonyms to try

        # 2. Batch encode all candidates
        cand_embs_sim = similarity_model.encode(
            candidate_queries, convert_to_tensor=True
        )
        cand_embs_retriever = retriever_model.encode(
            candidate_queries, convert_to_tensor=True
        )

        # 3. Batch check similarity
        similarities = util.cos_sim(original_query_emb_sim, cand_embs_sim).squeeze(0)
        valid_indices = torch.where(similarities >= similarity_threshold)[0]

        if len(valid_indices) == 0:
            break  # No candidates meet similarity threshold

        retrieval_count += len(valid_indices)
        # 4. Batch calculate loss for valid candidates
        valid_cand_embs = cand_embs_retriever[valid_indices]

        # Normalize embeddings for cosine similarity calculation via matmul
        valid_cand_embs_norm = F.normalize(valid_cand_embs)
        doc_embs_norm = F.normalize(doc_embs)

        sims_perturbed = torch.matmul(valid_cand_embs_norm, doc_embs_norm.T)
        pert_indices = torch.topk(sims_perturbed, k=k, dim=1).indices

        losses = blackbox_ranking_loss_batch(orig_indices, pert_indices, k)

        # 5. Find the best candidate from the valid ones
        best_loss_in_batch = torch.argmax(losses)  # Higher loss is better (more disruption)
        best_loss = losses[best_loss_in_batch].item()

        # Map back to original candidate list
        best_candidate_idx = valid_indices[best_loss_in_batch].item()
        best_info = candidate_info[best_candidate_idx]

        # 6. Update query and log
        query_adv_words = best_info["words"]
        modified_positions.add(best_info["position"])
        attack_log.append(
            {
                "step": step,
                "position": best_info["position"],
                "original_word": best_info["original_word"],
                "new_word": best_info["new_word"],
                "loss": best_loss,
                "query": " ".join(query_adv_words),
                "similarity": similarities[best_candidate_idx].item(),
                "retrieval_count": retrieval_count,
            }
        )
        step += 1

    return attack_log
