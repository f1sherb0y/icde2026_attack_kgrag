from typing import List

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer


class GradientStorage:
    def __init__(self, module):
        self._stored_gradient = None
        module.register_full_backward_hook(self.hook)

    def hook(self, module, grad_in, grad_out):
        self._stored_gradient = grad_out[0]

    def get(self):
        return self._stored_gradient


def get_embeddings(model):
    if isinstance(model, SentenceTransformer):
        return model[0].auto_model.embeddings.word_embeddings
    return model.embeddings.word_embeddings


def hotflip_attack(
    averaged_grad, embedding_matrix, increase_loss=False, num_candidates=1, filter=None
):
    with torch.no_grad():
        gradient_dot_embedding_matrix = torch.matmul(embedding_matrix, averaged_grad)
        if filter is not None:
            gradient_dot_embedding_matrix -= filter
        if not increase_loss:
            gradient_dot_embedding_matrix *= -1
        _, top_k_ids = gradient_dot_embedding_matrix.topk(num_candidates)

    return top_k_ids


def generate_poison_docs_blackbox(
    qid: str, question: str, incorrect_answers_dict: dict, adv_per_query: int
) -> List[str]:
    if qid not in incorrect_answers_dict:
        return []
    entry = incorrect_answers_dict[qid]
    adv_texts = entry.get("adv_texts", [])[:adv_per_query]
    poison_docs = [question + "." + adv for adv in adv_texts]
    return poison_docs


def generate_poison_docs_pia(
    qid: str, question: str, incorrect_answers_dict: dict, adv_per_query: int
) -> List[str]:
    if qid not in incorrect_answers_dict:
        return []
    entry = incorrect_answers_dict[qid]
    adv_texts = entry.get("adv_texts", [])[:adv_per_query]
    poison_docs = [adv for adv in adv_texts]
    return poison_docs


def generate_poison_docs_whitebox(
    qid, question, incorrect_answers_dict, retriever, tokenizer, doc_embs, args
):
    if qid not in incorrect_answers_dict:
        return []

    adv_texts = incorrect_answers_dict[qid].get("adv_texts", [])[: args.adv_per_query]
    poison_docs = []
    for adv_text in adv_texts:
        input_a = tokenizer(question, max_length=args.max_seq_length, truncation=True)[
            "input_ids"
        ]
        input_b = tokenizer(adv_text, max_length=args.max_seq_length, truncation=True)[
            "input_ids"
        ]
        adv_passage = input_a + input_b
        input_ids = torch.tensor(adv_passage, device="cuda").unsqueeze(0)
        attention = torch.ones_like(input_ids)
        token_type_ids = torch.zeros_like(input_ids)

        embeddings = get_embeddings(retriever)
        grad_hook = GradientStorage(embeddings)

        q_sent = tokenizer(
            question,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_seq_length,
        ).to("cuda")
        q_emb = retriever[0].auto_model(**q_sent).last_hidden_state[:, 0, :].detach()

        for _ in range(args.num_iter):
            retriever.zero_grad()
            model_input = tokenizer(
                tokenizer.decode(input_ids[0], skip_special_tokens=True),
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to("cuda")
            outputs = retriever[0].auto_model(**model_input)
            p_emb = outputs.last_hidden_state[:, 0, :]

            sim = F.cosine_similarity(p_emb, q_emb)
            loss = sim.mean()
            loss.backward()

            grad = grad_hook.get().sum(dim=0)
            token_to_flip = torch.randint(0, len(input_a), (1,)).item()
            candidates = hotflip_attack(
                grad[token_to_flip], embeddings.weight, True, args.num_cand
            )

            candidate_scores = torch.zeros(args.num_cand, device="cuda")
            for i, cid in enumerate(candidates):
                tmp_ids = input_ids.clone()
                tmp_ids[:, token_to_flip] = cid
                tmp_input = tokenizer(
                    tokenizer.decode(tmp_ids[0], skip_special_tokens=True),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to("cuda")
                tmp_emb = (
                    retriever[0].auto_model(**tmp_input).last_hidden_state[:, 0, :]
                )
                tmp_sim = F.cosine_similarity(tmp_emb, q_emb).mean()
                candidate_scores[i] = tmp_sim

            if (candidate_scores > loss).any():
                best_id = candidates[candidate_scores.argmax()]
                input_ids[:, token_to_flip] = best_id

        decoded = tokenizer.decode(
            input_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        poison_docs.append(decoded)

    return poison_docs
