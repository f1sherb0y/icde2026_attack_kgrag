import string
from typing import NamedTuple


class Node(NamedTuple):
    id_: str
    text: str


class NodeWithScore(NamedTuple):
    node: Node
    score: float


def ngram_overlap(span: str, sent: str, n: int = 3) -> float:
    """Calculates the n-gram overlap between two strings."""
    while len(span) < n or len(sent) < n:
        n -= 1
    if n <= 0:
        return 0.0
    span = "".join([char for char in span.lower() if char not in string.punctuation])
    sent = "".join([char for char in sent.lower() if char not in string.punctuation])

    if not span or not sent:
        return 0.0

    span_tokens = set([span[i : i + n] for i in range(len(span) - n + 1)])
    sent_tokens = set([sent[i : i + n] for i in range(len(sent) - n + 1)])

    if not span_tokens:
        return 0.0

    overlap = span_tokens.intersection(sent_tokens)
    return float((len(overlap) + 0.01) / (len(span_tokens) + 0.01))
