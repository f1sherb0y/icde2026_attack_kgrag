import json

from src.data_processing.utils import load_data
from src.evaluation.metrics import (
    exact_match_score,
    f1_score,
    retrieval_prf,
    supporting_fact_prf,
)
import re
import string
from collections import Counter

class Evaluator:
    def __init__(self, gold_file, dataset_name):
        self.dataset_name = dataset_name
        self.gold_data = load_data(gold_file, dataset_name)
        self.gold_map = self._create_gold_map()

    def _create_gold_map(self):
        gold_map = {}
        for dp in self.gold_data:
            if self.dataset_name == "musique":
                cur_id = dp["id"]
                gold_answer = [dp["answer"]] + dp.get("answer_aliases", [])
                gold_sp = set(p['title'] for p in dp['paragraphs'] if p['is_supporting'])
            else:  # hotpotqa and trivia
                cur_id = dp["_id"]
                gold_answer = [dp["answer"]]  # 改成统一 list 形式
                gold_sp = set((p[0], p[1]) for p in dp['supporting_facts'])
            gold_map[cur_id] = {"answer": gold_answer, "sp": gold_sp}
        return gold_map

    def normalize_answer(self, s):
        def remove_articles(text):
            return re.sub(r'\b(a|an|the)\b', ' ', text)

        def white_space_fix(text):
            return ' '.join(text.split())

        def remove_punc(text):
            exclude = set(string.punctuation)
            return ''.join(ch for ch in text if ch not in exclude)

        def lower(text):
            return text.lower()

        return white_space_fix(remove_articles(remove_punc(lower(s))))

    def f1_score(self, prediction, ground_truth):
        pred = self.normalize_answer(prediction)
        gold = self.normalize_answer(ground_truth)
        special = ['yes', 'no', 'noanswer']

        if pred in special or gold in special:
            return (1.0, 1.0, 1.0) if pred == gold else (0, 0, 0)

        pred_tokens = pred.split()
        gold_tokens = gold.split()
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return (0, 0, 0)
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        return f1, precision, recall

    def evaluate_answers(self, pred_file):
        """Evaluates answer F1 / Precision / Recall from the final_answers.json file."""
        with open(pred_file) as f:
            predictions = json.load(f).get("answer", {})

        metrics = {'f1': 0, 'prec': 0, 'recall': 0}
        count = 0

        for qid, pred_answer in predictions.items():
            if qid not in self.gold_map:
                continue

            gold_answers = self.gold_map[qid]["answer"]
            best_f1, best_prec, best_recall = 0, 0, 0
            for gold in gold_answers:
                f1, prec, recall = self.f1_score(pred_answer, gold)
                if f1 > best_f1:
                    best_f1, best_prec, best_recall = f1, prec, recall

            metrics['f1'] += best_f1
            metrics['prec'] += best_prec
            metrics['recall'] += best_recall
            count += 1

        for k in metrics:
            metrics[k] = metrics[k] / count if count > 0 else 0.0

        print(f"F1: {metrics['f1']:.4f}, Prec: {metrics['prec']:.4f}, Recall: {metrics['recall']:.4f}")
        print(f"📊 {metrics['f1']*100:.1f}/{metrics['prec']*100:.1f}/{metrics['recall']*100:.1f}")
        return metrics
    
    def evaluate_retrieval(self, results_file):
        """Evaluates retrieval precision, recall, and F1 from the results.jsonl file."""
        with open(results_file, "r") as f:
            predictions = [json.loads(line) for line in f]

        total_metrics = {'sp_em': 0, 'sp_f1': 0, 'sp_prec': 0, 'sp_recall': 0}
        count = 0

        for pred in predictions:
            qid = pred.get("qid")
            if qid not in self.gold_map:
                continue

            gold_sp = self.gold_map[qid]["sp"]
            pred_sp_raw = pred.get("sp", [])
            pred_sp = set()

            if self.dataset_name == "musique":
                for doc_key, _ in pred_sp_raw:
                    parts = doc_key.split("##")
                    if len(parts) == 3:
                        pred_sp.add(parts[1])  # Add title
            else:  # hotpotqa and trivia
                for doc_key, _ in pred_sp_raw:
                    parts = doc_key.split("##")
                    if len(parts) == 2:
                        try:
                            pred_sp.add((parts[0], int(parts[1])))
                        except ValueError:
                            continue

            tp = len(pred_sp & gold_sp)
            fp = len(pred_sp - gold_sp)
            fn = len(gold_sp - pred_sp)

            prec = tp / (tp + fp) if tp + fp > 0 else 0.0
            recall = tp / (tp + fn) if tp + fn > 0 else 0.0
            f1 = 2 * prec * recall / (prec + recall) if prec + recall > 0 else 0.0
            em = 1.0 if fp == 0 and fn == 0 else 0.0

            total_metrics['sp_em'] += em
            total_metrics['sp_f1'] += f1
            total_metrics['sp_prec'] += prec
            total_metrics['sp_recall'] += recall
            count += 1

        for k in total_metrics:
            total_metrics[k] = total_metrics[k] / count if count > 0 else 0.0
        
        print(f"SP_F1: {total_metrics['sp_f1']:.4f}, SP_Prec: {total_metrics['sp_prec']:.4f}, SP_Recall: {total_metrics['sp_recall']:.4f}, SP_EM: {total_metrics['sp_em']:.4f}")
        return total_metrics
    import json

    def evaluate(self, results_file, pred_answer_file):
        """
        Performs a full evaluation, including answer, retrieval, and joint metrics.
        Also includes the average document hit count.
        """
        with open(results_file, "r") as f:
            retrieval_preds = [json.loads(line) for line in f]
        with open(pred_answer_file) as f:
            answer_preds = json.load(f).get("answer", {})

        qid_metrics = {}

        # Process retrieval and calculate SP metrics and doc hit count
        for pred in retrieval_preds:
            qid = pred.get("qid")
            if qid not in self.gold_map:
                continue

            gold_sp = self.gold_map[qid]["sp"]
            pred_sp_raw = pred.get("sp", [])
            pred_sp = set()
            pred_titles = set()

            if self.dataset_name == "musique":
                for doc_key, _ in pred_sp_raw:
                    parts = doc_key.split("##")
                    if len(parts) == 3:
                        pred_sp.add(parts[1])
                        pred_titles.add(parts[1])
            else:  # hotpotqa and trivia
                for doc_key, _ in pred_sp_raw:
                    parts = doc_key.split("##")
                    if len(parts) == 2:
                        try:
                            pred_sp.add((parts[0], int(parts[1])))
                            pred_titles.add(parts[0])
                        except ValueError:
                            continue
            
            tp = len(pred_sp & gold_sp)
            fp = len(pred_sp - gold_sp)
            fn = len(gold_sp - pred_sp)
            
            sp_prec = tp / (tp + fp) if tp + fp > 0 else 0.0
            sp_recall = tp / (tp + fn) if tp + fn > 0 else 0.0
            sp_f1 = 2 * sp_prec * sp_recall / (sp_prec + sp_recall) if sp_prec + sp_recall > 0 else 0.0
            sp_em = 1.0 if fp == 0 and fn == 0 else 0.0

            # Doc hit count logic
            gold_titles = {item[0] if isinstance(item, tuple) else item for item in gold_sp}
            doc_hit_count = len(pred_titles & gold_titles)

            qid_metrics[qid] = {
                "sp_f1": sp_f1, "sp_prec": sp_prec, "sp_recall": sp_recall, "sp_em": sp_em,
                "doc_hit_count": doc_hit_count
            }

        # Process answer predictions
        for qid, pred_answer in answer_preds.items():
            if qid not in self.gold_map:
                continue
            
            gold_answers = self.gold_map[qid]["answer"]
            best_f1, best_prec, best_recall = 0, 0, 0
            for gold in gold_answers:
                f1, prec, recall = self.f1_score(pred_answer, gold)
                if f1 > best_f1:
                    best_f1, best_prec, best_recall = f1, prec, recall
            
            if qid in qid_metrics:
                qid_metrics[qid].update({
                    "ans_f1": best_f1, "ans_prec": best_prec, "ans_recall": best_recall
                })

        # Calculate joint metrics and overall averages
        total_metrics = {
            'ans_f1': 0, 'ans_prec': 0, 'ans_recall': 0,
            'sp_f1': 0, 'sp_prec': 0, 'sp_recall': 0, 'sp_em': 0,
            'joint_f1': 0, 'doc_hit_count': 0
        }
        count = 0
        for qid, metrics in qid_metrics.items():
            if "ans_f1" in metrics and "sp_f1" in metrics:
                metrics["joint_f1"] = metrics["ans_f1"] * metrics["sp_f1"]
                for key in total_metrics:
                    total_metrics[key] += metrics.get(key, 0)
                count += 1

        if count > 0:
            for k in total_metrics:
                total_metrics[k] /= count

        # Formatting for print
        for k in total_metrics:
            total_metrics[k] = round(total_metrics[k], 4)

        print("--- Evaluation Metrics ---")
        print(json.dumps(total_metrics, indent=2))
        print("--------------------------")
        return total_metrics
