"""Small, dependency-light metrics for ranked retrieval and multi-label tags."""


def recall_at_k(relevant_ids, retrieved_ids, k=10):
    """Fraction of known relevant items returned in the first ``k`` results."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("relevant_ids must contain at least one item")
    retrieved = list(retrieved_ids)
    return len(relevant.intersection(retrieved[:k])) / len(relevant)


def precision_at_k(relevant_ids, retrieved_ids, k=10):
    """Fraction of the first ``k`` retrieval slots that are judged relevant."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("relevant_ids must contain at least one item")
    retrieved = list(retrieved_ids)
    return len(relevant.intersection(retrieved[:k])) / k


def reciprocal_rank(relevant_ids, retrieved_ids, k=10):
    """Reciprocal rank of the first relevant result within ``k``, or zero."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("relevant_ids must contain at least one item")
    for rank, item_id in enumerate(list(retrieved_ids)[:k], start=1):
        if item_id in relevant:
            return 1.0 / rank
    return 0.0


def retrieval_metrics(cases, k=10):
    """Macro-average Recall@k and MRR over per-prompt retrieval cases.

    Each case is a mapping with ``relevant_ids`` and ranked ``retrieved_ids``.
    Prompts receive equal weight regardless of how many relevant songs they have.
    """
    cases = list(cases)
    if not cases:
        raise ValueError("cases must contain at least one prompt")
    recalls, precisions, reciprocal_ranks = [], [], []
    for case in cases:
        relevant = case["relevant_ids"]
        retrieved = case["retrieved_ids"]
        recalls.append(recall_at_k(relevant, retrieved, k=k))
        precisions.append(precision_at_k(relevant, retrieved, k=k))
        reciprocal_ranks.append(reciprocal_rank(relevant, retrieved, k=k))
    return {
        f"recall@{k}": sum(recalls) / len(recalls),
        f"precision@{k}": sum(precisions) / len(precisions),
        f"mrr@{k}": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "prompt_count": len(cases),
    }


def macro_f1(y_true, y_pred, labels):
    """Macro-F1 for multi-label predictions over a fixed, predeclared label set.

    Rows in ``y_true`` and ``y_pred`` are iterables of labels. Labels with no
    true or predicted positives receive an F1 of zero and remain in the macro.
    """
    true_rows, pred_rows = [set(row) for row in y_true], [set(row) for row in y_pred]
    label_list = list(labels)
    if not label_list or len(set(label_list)) != len(label_list):
        raise ValueError("labels must be a nonempty sequence of unique labels")
    if not true_rows or len(true_rows) != len(pred_rows):
        raise ValueError("y_true and y_pred must have the same nonzero number of rows")
    label_set = set(label_list)
    if any(not row <= label_set for row in true_rows + pred_rows):
        raise ValueError("y_true and y_pred contain labels outside labels")
    scores = []
    for label in label_list:
        tp = fp = fn = 0
        for truth, prediction in zip(true_rows, pred_rows):
            tp += label in truth and label in prediction
            fp += label not in truth and label in prediction
            fn += label in truth and label not in prediction
        denominator = 2 * tp + fp + fn
        scores.append((2 * tp / denominator) if denominator else 0.0)
    return sum(scores) / len(scores)
