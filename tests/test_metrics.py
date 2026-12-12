
import pytest
import math

from src.evaluation.metrics import (
    evaluate_query,
    aggregate_results,
    validate_ground_truth,
)


def test_hit_at_k_and_recall():
    r = evaluate_query(["x", "a", "b", "c", "d"], ["a", "b", "z"])
    assert r["hit@1"] == 0
    assert r["hit@3"] == 1
    assert r["hit@5"] == 1
    assert r["recall@5"] == pytest.approx(2 / 3)


def test_top10_metrics():
    retrieved = ["x1", "x2", "x3", "x4", "x5",
                 "x6", "x7", "a", "b", "c"]

    r = evaluate_query(retrieved, ["a", "b", "z"])

    assert r["hit@5"] == 0
    assert r["hit@10"] == 1
    assert r["recall@5"] == 0
    assert r["recall@10"] == pytest.approx(2 / 3)


def test_top5_metrics_are_preserved_with_top10_results():
    retrieved = ["a", "x1", "x2", "x3", "x4",
                 "b", "x6", "x7", "x8", "x9"]

    r = evaluate_query(retrieved, ["a", "b"])

    assert r["hit@5"] == 1
    assert r["recall@5"] == pytest.approx(0.5)
    assert r["hit@10"] == 1
    assert r["recall@10"] == 1.0


def test_ndcg_at_5():
    r = evaluate_query(["x", "a", "b"], ["a", "b"])
    expected = (
        1 / math.log2(3) + 1 / math.log2(4)
    ) / (
        1 + 1 / math.log2(3)
    )
    assert r["ndcg@5"] == pytest.approx(expected)


def test_ndcg_at_10():
    r = evaluate_query(
        ["x1", "x2", "x3", "x4", "x5",
         "x6", "x7", "a", "b"],
        ["a", "b"],
    )
    expected = (
        1 / math.log2(9) + 1 / math.log2(10)
    ) / (
        1 + 1 / math.log2(3)
    )
    assert r["ndcg@10"] == pytest.approx(expected)


def test_mrr():
    assert evaluate_query(["x", "a"], ["a"])["mrr"] == pytest.approx(0.5)
    assert evaluate_query(["x", "y"], ["a"])["mrr"] == 0.0


def test_unanswerable_is_excluded_from_ranking_metrics():
    r = evaluate_query(["x", "y"], [], answerable=False)
    assert r["evaluated"] is False
    assert r["hit@5"] is None
    assert r["hit@10"] is None
    assert r["recall@10"] is None

    s = aggregate_results([r])
    assert s["unanswerable_queries"] == 1
    assert s["mrr"] is None
    assert s["ndcg@10"] is None


@pytest.mark.parametrize("ids,answerable", [
    (["x", "x"], True),
    ([], True),
    (["x"], False),
    ([""], True),
])
def test_invalid_ground_truth(ids, answerable):
    with pytest.raises(ValueError):
        validate_ground_truth(ids, answerable)


def test_retrieved_duplicate_rejected():
    with pytest.raises(ValueError):
        evaluate_query(["x", "x"], ["x"])
