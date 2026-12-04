"""analyze_rag_statistics 테스트: 보조 정규화 규칙과 환자 단위 paired bootstrap."""

import pytest

from src.evaluation.analyze_rag_statistics import (
    NOT_SIGNIFICANT,
    SIGNIFICANT_HIGHER,
    SIGNIFICANT_LOWER,
    auxiliary_match,
    build_analysis_rows,
    daily_frequency_gold,
    paired_bootstrap,
    run_comparisons,
    summarize_conditions,
    validate_analysis_rows,
)
from src.evaluation.evaluate_answers import match_answer


DAILY_Q = {
    "qid": "P001-Q1", "patient_id": "P001", "question_type": "frequency",
    "question": "암로디핀 지금 하루 몇 번 먹는 거예요?", "answer": "1회/일",
}
NO_DAILY_WORD_Q = {
    "qid": "P001-Q2", "patient_id": "P001", "question_type": "frequency",
    "question": "암로디핀 복용 횟수가 어떻게 돼요?", "answer": "1회/일",
}
DOSE_Q = {
    "qid": "P001-Q3", "patient_id": "P001", "question_type": "dose",
    "question": "암로디핀 하루 용량이 얼마예요?", "answer": "5mg",
}


def aux(answer, question=DAILY_Q):
    official = match_answer(answer, question["answer"], None, question["question"])
    return auxiliary_match(answer, question, official)


# ---------------------------------------------------------------------------
# 보조 정규화 규칙
# ---------------------------------------------------------------------------

def test_daily_frequency_gold():
    assert daily_frequency_gold(DAILY_Q) == "1회/일"
    assert daily_frequency_gold(NO_DAILY_WORD_Q) is None  # 질문에 "하루"가 없음
    assert daily_frequency_gold(DOSE_Q) is None
    assert daily_frequency_gold({**DAILY_Q, "answer": "필요시"}) is None


@pytest.mark.parametrize("answer", ["1회", "1번", "한 번", "1회 복용하세요.", "1번 드시면 됩니다"])
def test_period_omitted_answer_is_rescued(answer):
    assert aux(answer) == (True, True)


def test_official_exact_stays_correct_without_rescue():
    assert aux("하루 1회") == (True, False)
    assert aux("1회/일") == (True, False)


@pytest.mark.parametrize("answer", [
    "2회",               # 숫자가 다름
    "1번 또는 2번",       # 값이 섞임
    "주 1회",             # 다른 기간
    "일주일에 1번",
    "12시간마다 1회",
    "1회인지 확인할 수 없습니다",  # 모름
    "하루 2번",           # 공식 채점이 찾은 횟수가 있음 -> 공식 판정 유지
    "1회 용량은 5mg입니다",  # 횟수가 아닌 표현
    "한 번에 한 알",
    "모르겠습니다",
])
def test_not_rescued(answer):
    assert aux(answer) == (False, False)


def test_only_daily_questions_are_rescued():
    assert aux("1회", NO_DAILY_WORD_Q) == (False, False)
    assert aux("1회", DOSE_Q) == (False, False)


def test_contains_is_not_changed():
    assert auxiliary_match("1회", DAILY_Q, "contains") == (False, False)


# ---------------------------------------------------------------------------
# 분석 행 구성·검증
# ---------------------------------------------------------------------------

def _combined(qid, pid, cond, fmt, answer, match, rel=1.0):
    return {
        "qid": qid, "patient_id": pid, "condition_id": cond, "doc_format": fmt,
        "generated_answer": answer, "answer_match": match,
        "answer_correct": int(match == "exact"), "relation_complete": rel,
    }


def test_build_rows_marks_rescued():
    rows = build_analysis_rows(
        [_combined("P001-Q1", "P001", "c", "narrative", "1번", "wrong")],
        {"P001-Q1": DAILY_Q},
    )
    assert rows[0]["strict_accuracy"] == 0
    assert rows[0]["auxiliary_accuracy"] == 1
    assert rows[0]["rescued"] == 1


def test_build_rows_rejects_inconsistent_official_result():
    bad = _combined("P001-Q1", "P001", "c", "narrative", "1번", "wrong")
    bad["answer_correct"] = 1
    with pytest.raises(ValueError):
        build_analysis_rows([bad], {"P001-Q1": DAILY_Q})


def test_validate_rejects_missing_question():
    rows = [
        {"condition_id": "a", "doc_format": "narrative", "qid": "Q1"},
        {"condition_id": "a", "doc_format": "narrative", "qid": "Q2"},
        {"condition_id": "b", "doc_format": "narrative", "qid": "Q1"},
    ]
    with pytest.raises(ValueError):
        validate_analysis_rows(rows)


def test_validate_rejects_duplicate():
    row = {"condition_id": "a", "doc_format": "narrative", "qid": "Q1"}
    with pytest.raises(ValueError):
        validate_analysis_rows([row, dict(row)])


# ---------------------------------------------------------------------------
# paired bootstrap
# ---------------------------------------------------------------------------

def _totals(values):
    return {f"P{i:03d}": (v, 3) for i, v in enumerate(values)}


def test_bootstrap_is_reproducible():
    a = _totals([3, 2, 3, 1, 3, 2, 3, 3])
    b = _totals([2, 2, 1, 1, 3, 1, 2, 2])
    r1 = paired_bootstrap(a, b, 2000, 0.95, 42)
    r2 = paired_bootstrap(a, b, 2000, 0.95, 42)
    assert r1 == r2
    assert r1["difference"] == pytest.approx((20 - 14) / 24)
    assert r1["ci_lower"] <= r1["difference"] <= r1["ci_upper"]


def test_bootstrap_identical_conditions_not_significant():
    a = _totals([3, 2, 1, 3, 0])
    r = paired_bootstrap(a, dict(a), 1000, 0.95, 42)
    assert r["difference"] == 0
    assert (r["ci_lower"], r["ci_upper"]) == (0, 0)
    assert r["interpretation"] == NOT_SIGNIFICANT


def test_bootstrap_clear_difference_is_significant():
    a = _totals([3] * 30)
    b = _totals([1] * 30)
    assert paired_bootstrap(a, b, 1000, 0.95, 42)["interpretation"] == SIGNIFICANT_HIGHER
    assert paired_bootstrap(b, a, 1000, 0.95, 42)["interpretation"] == SIGNIFICANT_LOWER


def test_bootstrap_rejects_unpaired_patients():
    with pytest.raises(ValueError):
        paired_bootstrap(_totals([1, 2]), _totals([1, 2, 3]), 100, 0.95, 42)
    with pytest.raises(ValueError):
        paired_bootstrap({"P1": (1, 3)}, {"P1": (1, 2)}, 100, 0.95, 42)


def test_run_comparisons_scopes_and_skips_missing():
    rows = []
    for pid in ("P001", "P002", "P003"):
        for fmt in ("narrative", "table"):
            for cond, correct in (("base", 0), ("new", 1)):
                rows.append({
                    "qid": f"{pid}-Q1", "patient_id": pid, "condition_id": cond,
                    "doc_format": fmt, "strict_accuracy": correct,
                    "auxiliary_accuracy": correct, "rescued": 0,
                    "relation_complete": 1.0,
                })
    results, skipped = run_comparisons(
        rows,
        [{"condition": "new", "reference": "base"},
         {"condition": "missing", "reference": "base"}],
        500, 0.95, 42,
    )
    assert skipped == [{"condition": "missing", "reference": "base"}]
    assert {(r["scope"], r["metric"]) for r in results} == {
        (s, m) for s in ("narrative", "table", "combined")
        for m in ("strict_accuracy", "auxiliary_accuracy", "relation_complete")
    }
    combined = [r for r in results if r["scope"] == "combined" and r["metric"] == "strict_accuracy"][0]
    assert combined["n_questions"] == 6
    assert combined["difference"] == 1.0

    summary = summarize_conditions(rows)
    assert summary["combined"]["new"]["n"] == 6
    assert summary["narrative"]["base"]["strict_accuracy"] == 0.0
