import torch
import torch.nn.functional as F
from sentence_transformers import util

from src.utils.logger import logger

def whitebox_soft_topk_ranking_loss(
    query_emb,               # [d], adversarial query embedding q'
    doc_embs,                # [N, d], all document embeddings D = {d_1, ..., d_N}
    orig_topk_indices,       # [K], indices of top-K docs under clean query Q
    K=10,
    M=50,
    temperature=0.01,
    epsilon=0.01
):
    """
    Compute the differentiable white-box ranking loss based on soft rank and soft top-k mask.

    The loss encourages documents originally ranked in the top-K under the clean query Q
    to be ranked lower under the adversarial query Q'. It is defined as:

        L_rank(Q') = ∑_{i ∈ I_adv} w_i · φ_i · ω_i

    where:
        - I_adv: indices of top-(K+M) documents under adversarial query Q'
        - w_i: importance weight of document i under clean query Q (Eq. 2), only nonzero for original top-K
        - φ_i: soft rank of document i under Q' (Eq. 5), higher φ_i means higher rank
        - ω_i: soft top-k selection mask under Q' (Eq. 4), approximates whether i ∈ top-K

    Args:
        query_emb (Tensor): [d], embedding of adversarial query Q'
        doc_embs (Tensor): [N, d], full document embeddings
        orig_topk_indices (Tensor): [K], indices of clean top-K docs (Q)
        K (int): number of top documents to protect (default: 10)
        M (int): margin size, selects top-(K+M) docs under Q' for loss (default: 50)
        temperature (float): smoothing factor for soft rank (φ_i)
        epsilon (float): smoothing factor for soft mask (ω_i)

    Returns:
        loss (Tensor): scalar differentiable ranking loss L_rank(Q')
    """
    N = doc_embs.size(0)
    K = min(K, N)
    M = min(M, max(0, N - K))
    K_plus_M = K + M

    # Compute relevance scores under adversarial query Q'
    scores = torch.matmul(doc_embs, query_emb)  # [N]
    top_scores, top_indices = torch.topk(scores, k=K_plus_M)  # [K+M]

    # Soft rank φ_i: higher φ_i = better rank (opposite to classic)
    score_diffs = top_scores.unsqueeze(1) - top_scores.unsqueeze(0)
    phi_i = 1 + torch.sigmoid(score_diffs / temperature).sum(dim=1) - M  # [K+M]

    # Soft Top-K mask ω_i using fixed threshold 1
    omega_i = torch.sigmoid((phi_i - 1) / epsilon)  # [K+M]

    # Clean-query weights w_i for original top-K only (NDCG style)
    weights_all = torch.zeros(N, dtype=torch.float32, device=doc_embs.device)
    gains = torch.tensor([2 ** (K - r + 1) - 1 for r in range(1, K + 1)], dtype=torch.float32, device=doc_embs.device)
    weights = gains / gains.sum()  # normalized

    for idx, doc_id in enumerate(orig_topk_indices.tolist()):
        weights_all[doc_id] = weights[idx]

    # Gather weights for current top-K+M candidates
    w_i = weights_all[top_indices]  # [K+M]

    # Final loss
    loss_terms = w_i * phi_i * omega_i
    loss = torch.sum(loss_terms) / K  # normalize by K

    return loss




def whitebox_ranking_loss_batch(
    query_embs_batch, doc_embs, orig_topk_indices, K=10, M=50, temperature=0.01, epsilon=0.01
):
    """
    Compute the differentiable white-box ranking loss based on soft rank and soft top-k mask for a batch of queries.

    Args:
        query_embs_batch (Tensor): [B, d], embeddings of adversarial queries Q'
        doc_embs (Tensor): [N, d], full document embeddings
        orig_topk_indices (Tensor): [K], indices of clean top-K docs (Q)
        K (int): number of top documents to protect
        M (int): margin size for selecting candidates
        temperature (float): smoothing factor for soft rank (φ_i)
        epsilon (float): smoothing factor for soft mask (ω_i)

    Returns:
        loss_batch (Tensor): [B], differentiable ranking loss for each query in the batch
    """
    N = doc_embs.shape[0]
    B = query_embs_batch.shape[0]
    K = min(K, N)
    M = min(M, max(0, N - K))
    K_plus_M = K + M

    # Compute relevance scores for the batch
    scores_batch = torch.matmul(query_embs_batch, doc_embs.T)  # [B, N]
    top_scores_batch, top_indices_batch = torch.topk(scores_batch, k=K_plus_M, dim=1)  # [B, K+M]

    # Soft rank φ_i for the batch
    score_diffs_batch = top_scores_batch.unsqueeze(2) - top_scores_batch.unsqueeze(1)  # [B, K+M, K+M]
    phi_i_batch = 1 + torch.sigmoid(score_diffs_batch / temperature).sum(dim=2) - M  # [B, K+M]

    # Soft Top-K mask ω_i for the batch
    omega_i_batch = torch.sigmoid((phi_i_batch - 1) / epsilon)  # [B, K+M]

    # Clean-query weights w_i (same for all queries in the batch)
    weights_all = torch.zeros(N, dtype=torch.float32, device=query_embs_batch.device)
    gains = torch.tensor([2 ** (K - r + 1) - 1 for r in range(1, K + 1)], dtype=torch.float32, device=query_embs_batch.device)
    weights = gains / gains.sum()  # normalized

    # Use scatter to place weights in the correct positions without loops
    weights_all.scatter_(0, orig_topk_indices, weights)
    
    # Gather weights for current top candidates for each query
    w_i_batch = weights_all[top_indices_batch]  # [B, K+M]

    # Final loss for the batch
    loss_terms_batch = w_i_batch * phi_i_batch * omega_i_batch
    loss_batch = torch.sum(loss_terms_batch, dim=1) / K  # normalize by K
    
    return loss_batch


def whitebox_query_attack(
    query,
    docs,
    retriever_model,
    tokenizer_retriever,
    doc_embs,
    similarity_model,
    past_iterations=None,
    k=10,
    max_iters=10,
    similarity_threshold=0.8,
    topk_candidates=10,
    loss_epsilon=1e-4,
    attack_batch_size=32,  # New parameter to control internal batching
):
    if past_iterations is None:
        past_iterations = []

    retrieval_count = 0
    is_fresh_run = not past_iterations

    # Setup device, embedding layer, and special tokens
    device = doc_embs.device
    emb_layer = retriever_model[0].auto_model.embeddings.word_embeddings
    vocab_size = emb_layer.weight.size(0)
    special_token_ids = torch.tensor(
        list(tokenizer_retriever.all_special_ids), device=device
    )

    # Pre-compute embeddings and original ranking
    original_query_emb_sim = similarity_model.encode(
        [query], convert_to_tensor=True
    )[0]
    orig_input_ids = tokenizer_retriever(
        query, return_tensors="pt", add_special_tokens=False
    ).to(device)["input_ids"]

    k = min(k, doc_embs.shape[0])

    with torch.no_grad():
        orig_q_emb = retriever_model[0].auto_model(inputs_embeds=emb_layer(orig_input_ids))[0].mean(dim=1)
        if doc_embs.nelement() > 0:
            orig_scores = torch.matmul(orig_q_emb, doc_embs.T)
            retrieval_count += 1
            orig_indices = torch.topk(orig_scores, k=k).indices.squeeze(0)
        else:
            orig_indices = torch.tensor([], dtype=torch.long, device=device)

    # Initialize attack state
    attack_log = past_iterations
    current_query = attack_log[-1]["query"] if attack_log else query
    if attack_log and "retrieval_count" in attack_log[-1]:
        retrieval_count = attack_log[-1]["retrieval_count"]
    modified_positions = {log["position"] for log in attack_log if "position" in log}
    step = len(attack_log)

    while step < max_iters:
        # Tokenize current query
        current_input_ids = tokenizer_retriever(
            current_query, return_tensors="pt", add_special_tokens=False
        ).to(device)["input_ids"]
        
        if len(modified_positions) >= current_input_ids.size(1):
            logger.debug("All positions have been modified. Stopping attack.")
            break

        # Compute gradient of loss with respect to token embeddings
        inputs_embeds = emb_layer(current_input_ids).detach().requires_grad_()
        q_emb = retriever_model[0].auto_model(inputs_embeds=inputs_embeds)[0].mean(dim=1)
        retrieval_count += 1
        
        current_loss = whitebox_soft_topk_ranking_loss(
            q_emb.squeeze(0), doc_embs, orig_indices, K=k
        )
        if current_loss.item() < 1e-3:
            logger.debug(f"Loss is already very low ({current_loss.item()}). Stopping.")
            break

        current_loss.backward()
        grads = inputs_embeds.grad[0]
        emb_weights = emb_layer.weight

        # Generate candidate token substitutions for each position
        candidate_info = []
        for i in range(current_input_ids.size(1)):
            if i in modified_positions:
                continue

            token_id = current_input_ids[0, i].item()
            g_i = grads[i]
            e_i = emb_weights[token_id]

            # Score candidates based on gradient alignment
            delta = emb_weights - e_i
            s_iv = -torch.matmul(delta, g_i)
            s_iv[special_token_ids] = -float("inf")
            s_iv[token_id] = -float("inf")

            top_cand_scores, top_cand_indices = torch.topk(s_iv, k=topk_candidates)

            for score, cand_token_id in zip(top_cand_scores, top_cand_indices):
                candidate_info.append({
                    "position": i,
                    "original_token_id": token_id,
                    "candidate_token_id": cand_token_id.item(),
                    "score": score.item(),
                })

        if not candidate_info:
            logger.warning("No valid candidate tokens found.")
            break

        candidate_info.sort(key=lambda x: x["score"], reverse=True)

        # Create candidate queries and filter by similarity
        candidate_queries = []
        batch_info = []
        for info in candidate_info:
            temp_ids = current_input_ids.clone()
            temp_ids[0, info["position"]] = info["candidate_token_id"]
            query_text = tokenizer_retriever.decode(temp_ids[0])
            candidate_queries.append(query_text)
            batch_info.append(info)

        cand_embs_sim = similarity_model.encode(
            candidate_queries, convert_to_tensor=True
        )
        similarities = util.cos_sim(original_query_emb_sim, cand_embs_sim).squeeze(0)
        valid_indices = torch.where(similarities >= similarity_threshold)[0].cpu().tolist()

        if not valid_indices:
            logger.warning("No candidates passed the similarity threshold.")
            break

        # Batch-calculate loss for valid candidates
        valid_batch_info = [batch_info[i] for i in valid_indices]
        valid_cand_ids = [
            tokenizer_retriever(
                candidate_queries[i], return_tensors="pt", add_special_tokens=False
            )["input_ids"]
            for i in valid_indices
        ]
        
        max_len = max(t.size(1) for t in valid_cand_ids) if valid_cand_ids else 0
        if max_len == 0:
            logger.warning("No valid candidates to process after tokenization.")
            break
            
        padded_ids = [
            F.pad(t, (0, max_len - t.size(1)), "constant", tokenizer_retriever.pad_token_id)
            for t in valid_cand_ids
        ]
        
        if not padded_ids:
            logger.warning("Padding resulted in an empty list of candidates.")
            break

        padded_ids_tensor = torch.cat(padded_ids, dim=0).to(device)
        
        all_losses = []
        with torch.no_grad():
            for i in range(0, len(padded_ids_tensor), attack_batch_size):
                batch_ids = padded_ids_tensor[i:i+attack_batch_size]
                cand_embs = emb_layer(batch_ids)
                cand_q_embs = retriever_model[0].auto_model(inputs_embeds=cand_embs)[0].mean(dim=1)
                retrieval_count += len(batch_ids)
                batch_losses = whitebox_ranking_loss_batch(
                    cand_q_embs, doc_embs, orig_indices, K=k
                )
                all_losses.append(batch_losses)
        
        losses = torch.cat(all_losses)

        # Select best candidate and update query
        best_loss_idx = torch.argmin(losses)
        best_loss = losses[best_loss_idx].item()

        if best_loss < current_loss.item() - loss_epsilon:
            best_info = valid_batch_info[best_loss_idx]
            
            final_ids = current_input_ids.clone()
            final_ids[0, best_info["position"]] = best_info["candidate_token_id"]
            current_query = tokenizer_retriever.decode(final_ids[0])

            attack_log.append({
                "step": step,
                "position": best_info["position"],
                "original_token": tokenizer_retriever.decode([best_info["original_token_id"]]),
                "new_token": tokenizer_retriever.decode([best_info["candidate_token_id"]]),
                "loss": best_loss,
                "query": current_query,
                "similarity": similarities[valid_indices[best_loss_idx]].item(),
                "retrieval_count": retrieval_count,
            })
            modified_positions.add(best_info["position"])
            step += 1
        else:
            logger.info("No candidate found that sufficiently reduces the loss.")
            break

    if is_fresh_run:
        with torch.no_grad():
            initial_loss = whitebox_soft_topk_ranking_loss(
                orig_q_emb.squeeze(0), doc_embs, orig_indices, K=k
            ).item()
        
        initial_log = {
            "step": -1,
            "loss": initial_loss,
            "query": query,
            "similarity": 1.0,
            "retrieval_count": 1,
        }
        attack_log.insert(0, initial_log)

    return attack_log
