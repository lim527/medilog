"""
평가 질문·채점 규칙 테스트 (2026-11-21, 역할3 PR 리뷰 반영분).

실행: 저장소 최상위 폴더에서  python -m pytest tests -q
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from src.evaluation.evaluate_answers import (
    CONTINUE, STOP, UNKNOWN, evaluate_answers, extract_status, is_mislink_confirmed,
    is_mislink_error, join_with_retrieval, match_answer,
)
from src.evaluation.evaluate_retrieval import (
    compute_recall_at_k, compute_relation_completeness, evaluate_retrieval, summarize_rows,
)

ROOT = Path(__file__).resolve().parents[1]


def _jsonl(rel):
    with open(ROOT / rel, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# 4. 복용 상태 판정: 부정·동의어·불확실 표현
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    # 중단
    ("중단되었습니다.", STOP),
    ("복용을 멈췄습니다.", STOP),
    ("처방이 종료되었습니다.", STOP),
    ("이번 방문부터 처방하지 않았어요.", STOP),
    ("더 이상 드시지 않으셔도 됩니다.", STOP),
    ("이제 안 드셔도 돼요.", STOP),
    ("끊으셨어요.", STOP),
    ("계속 드시면 안 됩니다.", STOP),
    # 중단의 부정 = 복용 중
    ("중단되지 않았습니다.", CONTINUE),
    ("중단된 적 없고 계속 드시고 있어요.", CONTINUE),
    ("임의로 끊지 마세요.", CONTINUE),
    ("중단하시면 안 됩니다.", CONTINUE),
    ("안 드시면 안 돼요.", CONTINUE),
    # 복용 중
    ("네, 지금도 계속 드시는 약이에요.", CONTINUE),
    ("현재 복용 중입니다.", CONTINUE),
    ("기존 처방대로 유지되고 있어요.", CONTINUE),
    # 불확실 = 모름
    ("기록상 중단 여부를 확인할 수 없습니다.", UNKNOWN),
    ("제공된 기록만으로는 알 수 없어요.", UNKNOWN),
    ("판단하기 어렵습니다.", UNKNOWN),
    # 아무 표현 없음
    ("160mg입니다.", None),
])
def test_extract_status(text, expected):
    assert extract_status(text) == expected


def test_status_match():
    assert match_answer("중단되었습니다.", STOP) == "exact"
    assert match_answer("중단되지 않았습니다.", STOP) == "wrong"
    assert match_answer("중단되지 않았습니다.", CONTINUE) == "exact"
    assert match_answer("확인할 수 없습니다.", CONTINUE) == "wrong"
    # 중단 + 중단 전 용량을 같이 말함 = 관계 서술 답변
    assert match_answer("40mg 드시다가 중단하셨어요.", STOP) == "contains"
    # 복용 중 + 현재 용량 설명은 자연스러운 답이라 exact
    assert match_answer("네, 지금도 0.6mg 필요할 때 드세요.", CONTINUE) == "exact"


# ---------------------------------------------------------------------------
# 3. 오연결: distractor(같은 약의 다른 시점 처방) 기준
# ---------------------------------------------------------------------------

PATIENT = {"patient_id": "PX", "visits": [
    {"visit_id": "PX-V1", "date": "2026-01-01", "prescriptions": [
        {"rx_id": "PX-V1-R1", "drug_id": "D1", "drug": "메트포르민", "dose": "500mg", "freq": "1일 2회", "status": "new"},
        {"rx_id": "PX-V1-R2", "drug_id": "D2", "drug": "암로디핀", "dose": "5mg", "freq": "1일 1회", "status": "new"},
        {"rx_id": "PX-V1-R3", "drug_id": "D3", "drug": "발사르탄", "dose": "80mg", "freq": "1일 1회", "status": "new"},
    ]},
    {"visit_id": "PX-V2", "date": "2026-02-01", "prescriptions": [
        {"rx_id": "PX-V2-R1", "drug_id": "D1", "drug": "메트포르민", "dose": "1000mg", "freq": "1일 2회", "status": "dose_change"},
        {"rx_id": "PX-V2-R2", "drug_id": "D2", "drug": "암로디핀", "dose": None, "freq": None, "status": "stop"},
        {"rx_id": "PX-V2-R3", "drug_id": "D4", "drug": "로사르탄", "dose": "50mg", "freq": "1일 1회", "status": "drug_switch"},
        {"rx_id": "PX-V2-R4", "drug_id": "D5", "drug": "아토르바스타틴", "dose": "500mg", "freq": "1일 1회", "status": "new"},
    ]},
]}
DRUGS = ["아토르바스타틴", "메트포르민", "암로디핀", "발사르탄", "로사르탄"]

Q_DOSE = {"qid": "PX-Q1", "question": "메트포르민 용량이 얼마예요?", "answer": "1000mg",
          "gold_rx_ids": ["PX-V2-R1"], "distractor_rx_ids": ["PX-V1-R1"]}
Q_STOP = {"qid": "PX-Q2", "question": "암로디핀 아직 먹어야 해요?", "answer": STOP,
          "gold_rx_ids": ["PX-V2-R2"], "distractor_rx_ids": ["PX-V1-R2"]}
Q_SWITCH = {"qid": "PX-Q3", "question": "발사르탄 대신 지금 먹는 약이 뭐예요?", "answer": "로사르탄",
            "gold_rx_ids": ["PX-V2-R3"], "distractor_rx_ids": ["PX-V1-R3"]}
Q_CONT = {"qid": "PX-Q4", "question": "메트포르민 지금도 먹어요?", "answer": CONTINUE,
          "gold_rx_ids": ["PX-V2-R1"], "distractor_rx_ids": []}


def test_mislink_same_drug_old_value():
    # 같은 약의 이전 용량(500mg)을 답함 -> 오연결
    assert is_mislink_error("500mg입니다.", Q_DOSE, PATIENT, DRUGS)


def test_mislink_ignores_other_drug_coincidence():
    # 750mg은 어디에도 없음 -> 단순 오답
    assert not is_mislink_error("750mg입니다.", Q_DOSE, PATIENT, DRUGS)


def test_mislink_relation_answer_is_not_mislink():
    # "500mg에서 1000mg으로" = 관계 서술 답변(contains) -> 오연결 아님
    assert match_answer("500mg에서 1000mg으로 늘었어요.", "1000mg") == "contains"
    assert not is_mislink_error("500mg에서 1000mg으로 늘었어요.", Q_DOSE, PATIENT, DRUGS)


def test_mislink_stop_answered_continue():
    assert is_mislink_error("네, 계속 드세요.", Q_STOP, PATIENT, DRUGS)
    assert not is_mislink_error("확인할 수 없습니다.", Q_STOP, PATIENT, DRUGS)


def test_mislink_switch_old_drug():
    assert is_mislink_error("발사르탄 계속 드시면 됩니다.", Q_SWITCH, PATIENT, DRUGS)
    assert not is_mislink_error("암로디핀이에요.", Q_SWITCH, PATIENT, DRUGS)  # distractor 아님


def test_no_distractor_no_mislink():
    assert not is_mislink_error("중단되었습니다.", Q_CONT, PATIENT, DRUGS)


def test_mislink_confirmed_needs_retrieved_distractor():
    rx_spans = {"PX-V1-R1": [{"document_id": "PX-narrative", "start": 10, "end": 30}]}
    hit = [{"chunk_id": "C1", "document_id": "PX-narrative", "start": 0, "end": 40}]
    miss = [{"chunk_id": "C2", "document_id": "PX-narrative", "start": 50, "end": 90}]
    assert is_mislink_confirmed("500mg입니다.", Q_DOSE, PATIENT, hit, rx_spans, DRUGS)
    assert not is_mislink_confirmed("500mg입니다.", Q_DOSE, PATIENT, miss, rx_spans, DRUGS)


COND = {"chunk_method": "rule_based", "doc_format": "narrative", "k": 5}


def test_mislink_rate_uses_distractor_questions_only():
    qs = [{**q, "patient_id": "PX", "question_type": t}
          for q, t in [(Q_DOSE, "current_dose"), (Q_CONT, "stop")]]
    answers = [{**COND, "qid": "PX-Q1", "retrieved_chunk_ids": [], "answer": "500mg"},
               {**COND, "qid": "PX-Q4", "retrieved_chunk_ids": [], "answer": "중단되었습니다."}]
    s = evaluate_answers(qs, answers, DRUGS, {"PX": PATIENT})["summary"]["rule_based|narrative|5"]
    assert s["n_with_distractor"] == 1
    assert s["mislink_rate"] == 1.0
    assert s["by_answer"][CONTINUE]["accuracy"] == 0.0


# ---------------------------------------------------------------------------
# 6. 생성 답변 파일 형식: (qid, chunk_method, doc_format, k) 키
# ---------------------------------------------------------------------------

QS = [{**Q_DOSE, "patient_id": "PX", "question_type": "current_dose"},
      {**Q_CONT, "patient_id": "PX", "question_type": "stop"}]


def _ans(qid, answer, **cond):
    return {**COND, **cond, "qid": qid, "retrieved_chunk_ids": [], "answer": answer}


def test_answers_kept_per_condition():
    # 같은 질문이라도 조건이 다르면 따로 채점 (예전에는 qid로만 묶어 마지막 것만 남았음)
    answers = [_ans("PX-Q1", "1000mg"), _ans("PX-Q4", "계속 드세요"),
               _ans("PX-Q1", "500mg", k=1), _ans("PX-Q4", "계속 드세요", k=1)]
    out = evaluate_answers(QS, answers, DRUGS, {"PX": PATIENT})
    assert len(out["rows"]) == 4
    assert out["summary"]["rule_based|narrative|5"]["accuracy"] == 1.0
    assert out["summary"]["rule_based|narrative|1"]["accuracy"] == 0.5


def test_duplicate_key_is_error():
    with pytest.raises(ValueError, match="두 번"):
        evaluate_answers(QS, [_ans("PX-Q1", "1000mg"), _ans("PX-Q1", "500mg"), _ans("PX-Q4", "계속")],
                         DRUGS, {"PX": PATIENT})


def test_missing_key_or_question_is_error():
    with pytest.raises(ValueError, match="키가 없음"):
        evaluate_answers(QS, [{"qid": "PX-Q1", "answer": "1000mg"}], DRUGS, {"PX": PATIENT})
    with pytest.raises(ValueError, match="답변이 없는 질문"):
        evaluate_answers(QS, [_ans("PX-Q1", "1000mg")], DRUGS, {"PX": PATIENT})


def test_retrieved_ids_must_be_list():
    bad = [{**_ans("PX-Q1", "1000mg"), "retrieved_chunk_ids": "C1;C2"}, _ans("PX-Q4", "계속")]
    with pytest.raises(ValueError, match="목록"):
        evaluate_answers(QS, bad, DRUGS, {"PX": PATIENT})


def test_retrieval_zero_results_keeps_chunk_method_and_joins():
    q = {"qid": "PX-Q1", "patient_id": "PX", "question_type": "current_dose", "distractor_rx_ids": [],
         "gold_evidence_spans": [{"document_id": "PX-narrative", "start": 0, "end": 5, "hard": False}],
         "required_evidence_spans": [{"document_id": "PX-narrative", "start": 0, "end": 5, "hard": False,
                                      "roles": ["value"]}]}
    r = evaluate_retrieval([q], lambda q, k: [], [5], "narrative", {}, chunk_method="rule_based")["rows"][0]
    assert r["chunk_method"] == "rule_based" and r["retrieved_chunk_ids"] == [] and r["evidence_recall"] == 0
    a = evaluate_answers([{**Q_DOSE, "patient_id": "PX", "question_type": "current_dose"}],
                         [_ans("PX-Q1", "1000mg")], DRUGS, {"PX": PATIENT})["rows"]
    joined = join_with_retrieval([r], a)
    assert joined[0]["answer_correct"] == 1 and joined[0]["evidence_recall"] == 0


# ---------------------------------------------------------------------------
# 1·2·5. 생성된 질문 파일 검사
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def questions():
    return _jsonl("data/evaluation/questions.jsonl")


def test_dose_questions_have_no_unit(questions):
    for q in questions:
        if q["question_type"] in ("current_dose", "dose_history"):
            assert not re.search(r"mg|mcg|㎎|\d", q["question"]), q["qid"]


def test_stop_answers_balanced(questions):
    c = Counter(q["answer"] for q in questions if q["question_type"] == "stop")
    assert set(c) == {STOP, CONTINUE}
    assert c[STOP] == c[CONTINUE]


def test_required_spans_have_value_and_date(questions):
    for q in questions:
        for fmt in ("narrative", "table"):
            roles = {r for s in q["required_evidence_spans"] if s["document_id"].endswith(fmt) for r in s["roles"]}
            assert {"value", "date"} <= roles, (q["qid"], fmt, roles)


def test_recall_ignores_date_only_hit(questions):
    q = next(q for q in questions if q["qid"] == "P001-Q1")
    date = next(s for s in q["required_evidence_spans"]
                if s["roles"] == ["date"] and s["document_id"].endswith("narrative"))
    only_date = [{"chunk_id": "C", "document_id": date["document_id"], "start": date["start"], "end": date["end"]}]
    assert compute_recall_at_k(only_date, q, 1, "narrative") == 0.0
    every = [{"chunk_id": f"C{i}", "document_id": s["document_id"], "start": s["start"], "end": s["end"]}
             for i, s in enumerate(q["required_evidence_spans"]) if s["document_id"].endswith("narrative")]
    assert compute_recall_at_k(every, q, len(every), "narrative") == 1.0
    assert compute_relation_completeness(every, q, "narrative")


# ---------------------------------------------------------------------------
# 보조 지표: 날짜 제외 관계 완전성 (2026-11-27)
# ---------------------------------------------------------------------------

def _req_q(spans):
    return {"qid": "PX-Q1", "patient_id": "PX", "question_type": "dose_history", "distractor_rx_ids": [],
            "gold_evidence_spans": [{k: v for k, v in s.items() if k != "roles"} for s in spans if s["roles"] != ["date"]],
            "required_evidence_spans": spans}


DATE = {"document_id": "PX-narrative", "start": 0, "end": 10, "hard": False, "roles": ["date"]}
VALUE = {"document_id": "PX-narrative", "start": 50, "end": 70, "hard": False, "roles": ["value"]}
DRUG = {"document_id": "PX-narrative", "start": 30, "end": 49, "hard": False, "roles": ["drug", "relation"]}


def _chunk(cid, start, end):
    return {"chunk_id": cid, "chunk_method": "simple_rule", "document_id": "PX-narrative",
            "start": start, "end": end, "token_count": 1}


def test_no_date_relation_ignores_date_only_span():
    # 날짜는 머리말 청크로 떨어지고 처방 청크만 검색된 경우 (R0에서 관계 완전성이 0이 되던 상황)
    q = _req_q([DATE, DRUG, VALUE])
    rx_chunk = [_chunk("C2", 30, 70)]
    assert not compute_relation_completeness(rx_chunk, q, "narrative")
    assert compute_relation_completeness(rx_chunk, q, "narrative", exclude_date=True)


def test_no_date_relation_still_needs_every_other_span():
    q = _req_q([DATE, DRUG, VALUE])
    only_value = [_chunk("C2", 50, 70)]
    assert not compute_relation_completeness(only_value, q, "narrative", exclude_date=True)


def test_no_date_relation_keeps_span_with_date_and_other_role():
    # 날짜와 정답 값이 한 문장인 span은 빼지 않는다
    mixed = {**VALUE, "start": 0, "end": 40, "roles": ["date", "value"]}
    q = _req_q([mixed])
    assert not compute_relation_completeness([_chunk("C1", 20, 40)], q, "narrative", exclude_date=True)


def test_no_date_relation_in_rows_and_summary():
    q = _req_q([DATE, DRUG, VALUE])
    out = evaluate_retrieval([q], lambda q, k: [_chunk("C2", 30, 70)], [1], "narrative", {},
                             chunk_method="simple_rule")
    row = out["rows"][0]
    assert row["relation_complete"] == 0 and row["relation_complete_no_date"] == 1
    assert out["summary"][1]["all"]["relation_complete_no_date"] == 1.0


def test_no_date_relation_never_above_official_rule(questions):
    # 날짜 제외 지표는 관계 완전성보다 항상 크거나 같다 (조건이 더 적으므로)
    q = questions[0]
    every = [{"chunk_id": f"C{i}", "document_id": s["document_id"], "start": s["start"], "end": s["end"]}
             for i, s in enumerate(q["required_evidence_spans"]) if s["document_id"].endswith("narrative")]
    for n in range(len(every) + 1):
        top = every[:n] or [{"chunk_id": "X", "document_id": f"{q['patient_id']}-narrative", "start": 0, "end": 0}]
        full = compute_relation_completeness(top, q, "narrative")
        no_date = compute_relation_completeness(top, q, "narrative", exclude_date=True)
        assert no_date >= full


def _old_row(qid, k, recall, rel):
    """보조 지표가 생기기 전 파일럿 결과 행 (relation_complete_no_date 필드 없음)."""
    return {"qid": qid, "patient_id": qid.split("-")[0], "question_type": "current_dose",
            "chunk_method": "fixed_256", "doc_format": "narrative", "k": k, "hard": 0, "has_distractor": 1,
            "retrieved_chunk_ids": ["C1"], "retrieved_token_count": 100, "evidence_recall": recall,
            "relation_complete": rel, "rx_evidence_complete": rel, "distractor_contamination": 0}


def test_summarize_old_rows_without_no_date_metric():
    # 회귀 테스트 (역할3 리뷰): 예전 결과를 다시 집계해도 KeyError 없이 기존 지표는 그대로, 보조 지표는 None
    rows = [_old_row("P001-Q1", 1, 1, 1), _old_row("P002-Q1", 1, 0, 0)]
    out = summarize_rows(rows)[1]["all"]
    assert out["evidence_recall"] == 0.5 and out["relation_complete"] == 0.5
    assert out["relation_complete_no_date"] is None


def test_summarize_mixed_rows_no_date_is_none():
    # 새 행과 예전 행이 섞이면 분모가 달라지므로 보조 지표는 내지 않는다
    rows = [_old_row("P001-Q1", 1, 1, 1), {**_old_row("P002-Q1", 1, 0, 0), "relation_complete_no_date": 1}]
    out = summarize_rows(rows)[1]["all"]
    assert out["relation_complete"] == 0.5 and out["relation_complete_no_date"] is None


def test_summarize_new_rows_has_no_date_metric():
    rows = [{**_old_row("P001-Q1", 1, 1, 0), "relation_complete_no_date": 1},
            {**_old_row("P002-Q1", 1, 0, 0), "relation_complete_no_date": 0}]
    assert summarize_rows(rows)[1]["all"]["relation_complete_no_date"] == 0.5
