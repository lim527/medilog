"""
날짜 포함 규칙 청킹 테스트 (src/chunking/date_rule_chunker.py).

- 처방 청크마다 현재 방문의 날짜 문장이 붙는지 (첫 처방만이 아니라 모든 처방)
- 처방 묶기·start/end가 R0와 같은지 (경계 평가 결과가 R0와 같아야 함)
- source_spans가 원문 구간이고 text가 그 구간들을 이어 붙인 것인지
- 검색 평가(관계 완전성)에서 날짜 근거가 처방 청크 하나로 잡히는지

실행: 저장소 최상위 폴더에서  python -m pytest tests/test_date_rule_chunker.py -q
(KURE-v1 토크나이저를 쓰므로 처음 한 번은 Hugging Face에서 내려받는다)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.chunking import date_rule_chunker as drc
from src.chunking import simple_rule_chunker as r0
from src.chunking.registry import get_chunker
from src.evaluation.evaluate_retrieval import compute_relation_completeness

ROOT = Path(__file__).resolve().parents[1]

NARRATIVE = (
    "2026년 5월 15일 내과 진료. 진단은 고혈압이다. "
    "암로디핀 5mg을 1일 1회 복용한다. 30일분을 처방하였다. "
    "로사르탄 50mg을 1일 1회 복용한다.\n"
    "2026년 8월 8일 내과 진료. 진단은 고혈압이다. "
    "암로디핀 10mg으로 증량하였다."
)
TABLE = (
    "진료일: 2026-05-15 (내과)\n진단: 고혈압\n처방:\n"
    "- 암로디핀 5mg, 1일 1회 [신규]\n- 로사르탄 50mg, 1일 1회 [신규]\n"
    "진료일: 2026-08-08 (내과)\n진단: 고혈압\n처방:\n"
    "- 암로디핀 10mg, 1일 1회 [용량 변경]"
)


def chunks_of(text, doc_id="P001-narrative"):
    return drc.chunk_document(text, doc_id, "P001")


@pytest.mark.parametrize("text", [NARRATIVE, TABLE])
def test_every_prescription_chunk_gets_its_visit_date(text):
    chunks = chunks_of(text)
    rx = [c for c in chunks if c["metadata"]["chunk_kind"] == "prescription"]
    assert len(rx) == 3
    # 첫 방문 처방 2개 모두 5월 날짜, 두 번째 방문 처방은 8월 날짜 (첫 처방에만 붙는 것이 아님)
    assert [c["metadata"]["dates"] for c in rx] == [["2026-05-15"], ["2026-05-15"], ["2026-08-08"]]
    for c in rx:
        date_s, date_e = c["metadata"]["date_span"]
        assert c["source_spans"][0] == {"start": date_s, "end": date_e}
        assert r0.is_date_sentence(text[date_s:date_e])


@pytest.mark.parametrize("text", [NARRATIVE, TABLE])
def test_same_grouping_and_offsets_as_r0(text):
    """처방 묶기·start/end가 R0와 같다 → 경계 F1·처방 보존율도 R0와 같다."""
    mine, base = chunks_of(text), r0.chunk_document(text, "P001-narrative", "P001")
    assert [(c["start"], c["end"], c["metadata"]["chunk_kind"]) for c in mine] == \
        [(c["start"], c["end"], c["metadata"]["chunk_kind"]) for c in base]


@pytest.mark.parametrize("text", [NARRATIVE, TABLE])
def test_text_is_joined_raw_source_spans(text):
    for c in chunks_of(text):
        pieces = [text[s["start"]:s["end"]] for s in c["source_spans"]]
        assert c["text"] == drc.JOINER.join(pieces)
        # 마지막 source_span이 청크 자신의 구간 (start/end)
        assert c["source_spans"][-1] == {"start": c["start"], "end": c["end"]}
        for s in c["source_spans"]:
            assert 0 <= s["start"] < s["end"] <= len(text)


def test_header_chunks_are_unchanged_from_r0():
    mine = [c for c in chunks_of(NARRATIVE) if c["metadata"]["chunk_kind"] == "header"]
    base = [c for c in r0.chunk_document(NARRATIVE, "P001-narrative", "P001")
            if c["metadata"]["chunk_kind"] == "header"]
    assert [c["text"] for c in mine] == [c["text"] for c in base]
    assert all(c["metadata"]["date_span"] is None and len(c["source_spans"]) == 1 for c in mine)


def test_prescription_before_any_date_has_no_date_attached():
    text = "암로디핀 5mg을 1일 1회 복용한다. 2026년 5월 15일 내과 진료. 로사르탄 50mg을 1일 1회 복용한다."
    chunks = chunks_of(text)
    assert chunks[0]["metadata"]["chunk_kind"] == "prescription"
    assert chunks[0]["metadata"]["date_span"] is None
    assert chunks[0]["text"] == text[chunks[0]["start"]:chunks[0]["end"]]
    assert chunks[-1]["metadata"]["dates"] == ["2026-05-15"]


def test_chunk_schema_and_token_count():
    tok = r0.load_tokenizer()
    chunks = chunks_of(NARRATIVE)
    assert [c["chunk_id"] for c in chunks] == [f"P001-narrative-simple_rule_date-{i:04d}" for i in range(1, 6)]
    for c in chunks:
        assert c["chunk_method"] == "simple_rule_date"
        assert c["token_count"] == len(tok(c["text"], add_special_tokens=False)["input_ids"])
    assert drc.chunk_document("", "D", "P") == []


def test_relation_completeness_counts_date_in_prescription_chunk():
    """R0에서는 처방 청크 하나로 날짜 근거를 못 잡지만, 날짜 포함 청크는 하나로 잡는다."""
    text = NARRATIVE
    date_s = text.index("2026년 8월 8일")
    rx_s = text.index("암로디핀 10mg")
    question = {
        "qid": "P001-Q1",
        "required_evidence_spans": [
            {"document_id": "P001-narrative", "start": date_s, "end": date_s + len("2026년 8월 8일"), "roles": ["date"]},
            {"document_id": "P001-narrative", "start": rx_s, "end": len(text), "roles": ["value"]},
        ],
    }
    last_rx_date = chunks_of(text)[-1]
    last_rx_r0 = r0.chunk_document(text, "P001-narrative", "P001")[-1]
    assert compute_relation_completeness([last_rx_date], question, "narrative") == 1
    assert compute_relation_completeness([last_rx_r0], question, "narrative") == 0


def test_registry_builds_date_rule_chunks():
    records = [{"document_id": "P001-narrative", "patient_id": "P001", "text": NARRATIVE},
               {"document_id": "P001-table", "patient_id": "P001", "text": TABLE}]
    config = {"chunking": {"chunk_size_candidates": [], "sentence_splitter": "rule"}}
    chunks = get_chunker("simple_rule_date", config)(records)
    assert chunks == drc.chunk_all_documents(records)
    assert {c["document_id"] for c in chunks} == {"P001-narrative", "P001-table"}


def test_real_records_all_prescription_chunks_have_dates():
    """실제 문서(records.jsonl 앞 40개): R0와 처방 묶기가 같고, 모든 처방 청크에 날짜가 붙는다 (원문만 사용)."""
    path = ROOT / "data" / "synthetic" / "records.jsonl"
    if not path.exists():
        pytest.skip("records.jsonl 없음")
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()][:40]
    mine = drc.chunk_all_documents(records)
    base = r0.chunk_all_documents(records)
    assert [(c["document_id"], c["start"], c["end"]) for c in mine] == \
        [(c["document_id"], c["start"], c["end"]) for c in base]
    rx = [c for c in mine if c["metadata"]["chunk_kind"] == "prescription"]
    assert rx and all(c["metadata"]["date_span"] is not None for c in rx)


# ---------------------------------------------------------------------------
# 문장 중간의 날짜: 이전 방문 날짜를 잘못 붙이지 않는다 (#20 리뷰)
# ---------------------------------------------------------------------------

def test_mid_sentence_date_stops_attaching_previous_visit_date():
    # 리뷰 재현 입력: "재진은 2026-02-01."은 날짜 문장이 아니라서 R0가 새 방문으로 못 알아본다
    text = "2026-01-01.\n로사르탄 50mg.\n재진은 2026-02-01.\n암로디핀 5mg."
    chunks = chunks_of(text)
    amlodipine = next(c for c in chunks if "암로디핀" in c["text"])
    # 예전 출력 "2026-01-01.\n암로디핀 5mg." → 이전 방문 날짜를 붙이지 않는다
    assert amlodipine["text"] == "암로디핀 5mg."
    assert amlodipine["metadata"]["date_span"] is None
    assert "2026-01-01" not in amlodipine["metadata"]["dates"]
    # 처방 묶기·start/end는 R0와 같다
    assert [(c["start"], c["end"]) for c in chunks] == \
        [(c["start"], c["end"]) for c in r0.chunk_document(text, "P001-narrative", "P001")]


def test_mid_sentence_date_inside_prescription_sentence():
    text = "2026년 1월 1일 내과 진료. 로사르탄 50mg을 복용한다. 2026년 2월 1일 재진에서 암로디핀 5mg을 추가하였다."
    # 세 번째 문장은 날짜로 시작하므로 R0가 새 방문으로 알아본다 → 그 방문의 날짜가 붙는다 (기존 동작)
    assert chunks_of(text)[-1]["metadata"]["dates"] == ["2026-02-01"]

    text = "2026년 1월 1일 내과 진료. 로사르탄 50mg을 복용한다. 재진(2026년 2월 1일)에서 암로디핀 5mg을 추가하였다."
    last = chunks_of(text)[-1]
    # 날짜가 문장 중간 → 새 방문일 수 있으므로 1월 날짜를 붙이지 않는다
    assert last["metadata"]["date_span"] is None
    assert last["text"] == text[last["start"]:last["end"]]


def test_date_attaching_resumes_at_next_date_sentence():
    text = ("2026-01-01.\n로사르탄 50mg.\n재진은 2026-02-01.\n암로디핀 5mg.\n"
            "2026-03-01.\n아토르바스타틴 10mg.")
    last = chunks_of(text)[-1]
    assert last["metadata"]["dates"] == ["2026-03-01"]
    assert last["metadata"]["date_span"] is not None


def test_past_reference_date_sentence_is_not_attached():
    # #20 2차 리뷰 재현 입력: 날짜로 시작하지만 과거 진료를 가리키는 문장
    text = "2026-02-01.\n2026-01-01에 이전 진료를 받았다.\n암로디핀 5mg."
    chunks = chunks_of(text)
    amlodipine = next(c for c in chunks if "암로디핀" in c["text"])
    # 예전 출력 "2026-01-01에 이전 진료를 받았다.\n암로디핀 5mg." → 과거 날짜를 방문 날짜로 쓰지 않는다
    assert amlodipine["text"] == "암로디핀 5mg."
    assert amlodipine["metadata"]["date_span"] is None
    # R0 묶음·경계는 그대로
    assert [(c["start"], c["end"]) for c in chunks] == \
        [(c["start"], c["end"]) for c in r0.chunk_document(text, "P001-narrative", "P001")]


def test_earlier_date_sentence_without_past_words_is_not_attached():
    # 과거 표현이 없어도 직전 방문보다 늦지 않은 날짜는 새 방문이 아니다 (기록은 날짜 순서)
    text = "2026-02-01.\n2026-01-15에 혈압이 높았다.\n암로디핀 5mg."
    amlodipine = next(c for c in chunks_of(text) if "암로디핀" in c["text"])
    assert amlodipine["metadata"]["date_span"] is None


def test_past_reference_as_first_date_sentence_is_not_attached():
    # 비교할 방문 날짜가 없는 문서 첫 날짜도 과거 표현이 있으면 방문 날짜로 쓰지 않는다
    text = "2026-01-01에 이전 진료를 받았다.\n암로디핀 5mg."
    amlodipine = next(c for c in chunks_of(text) if "암로디핀" in c["text"])
    assert amlodipine["metadata"]["date_span"] is None


def test_date_attaching_resumes_after_past_reference():
    text = "2026-02-01.\n2026-01-01에 이전 진료를 받았다.\n암로디핀 5mg.\n2026-03-01.\n로사르탄 50mg."
    last = chunks_of(text)[-1]
    assert last["text"] == "2026-03-01.\n로사르탄 50mg."
