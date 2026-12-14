import pytest

from pdfi.evaluation.metrics import check_thresholds
from pdfi.qa import is_followup, retrieval_context


@pytest.mark.parametrize("q", ["What about the penalty?", "When does it start?", "and the deadline?",
                               "Who signed that?"])
def test_followups_detected(q):
    assert is_followup(q)


@pytest.mark.parametrize("q", ["What is the refund window for delivered goods?", "", "Who is the CEO?",
                               "What does the contract say about the termination notice period and fees "
                               "when it is ended early by either party?"])
def test_standalone_questions_not_followups(q):
    assert not is_followup(q)


def test_context_only_for_followups():
    assert retrieval_context("When does it start?", "What is the lease?") == "What is the lease?"
    assert retrieval_context("Who is the CEO?", "What is the lease?") == ""
    assert retrieval_context("When does it start?", None) == ""


def test_check_thresholds():
    s = {"hit_rate": 0.9, "mrr": 0.5, "answer_accuracy": None}
    assert check_thresholds(s, {"hit_rate": 0.8}) == []
    assert check_thresholds(s, {"mrr": 0.6, "missing": 0.1, "answer_accuracy": 0.5}) == [
        "mrr: 0.500 < 0.600", "missing: not measured", "answer_accuracy: not measured"]
