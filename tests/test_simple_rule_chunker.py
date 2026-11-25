"""
R0 Simple Rule 청킹 테스트 (src/chunking/simple_rule_chunker.py).

실행: 저장소 최상위 폴더에서  python -m pytest tests/test_simple_rule_chunker.py -q
(KURE-v1 토크나이저를 쓰므로 처음 한 번은 Hugging Face에서 내려받는다)
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from src.chunking import simple_rule_chunker
from src.chunking.simple_rule_chunker import (
    chunk_all_documents, chunk_document, find_drugs, group_sentences, is_date_sentence,
)

ROOT = Path(__file__).resolve().parents[1]

NARRATIVE = (
    "2026년 5월 15일 내과 진료. 진단은 협심증, 이상지질혈증이다. "
    "니트로글리세린 설하정 0.6mg을 필요할 때 가슴 통증 시 복용하도록 처방하였다. "
    "프라바스타틴을 새로 추가하였다. 용량은 40mg이며 하루 1번 저녁 복용한다.\n"
    "2026년 8월 8일 내과 진료. 진단은 협심증이다. "
    "비소프롤롤 대신 같은 계열인 메토프롤롤로 변경하였다. 메토프롤롤은 50mg을 1일 2회 복용한다. "
    "이소소르비드 일질산염 20mg, 실로스타졸 100mg을 함께 유지하였다. 두 약은 모두 1일 2회 복용하도록 하였다."
)

TABLE = (
    "진료일: 2026-05-15 (내과)\n진단: 협심증\n처방:\n"
    "- 니트로글리세린 설하정 0.6mg, 필요시, 가슴 통증 시 [신규]\n"
    "- 이소소르비드 일질산염 20mg, 1일 2회 [신규]\n\n"
    "진료일: 2026-08-08 (내과)\n진단: 협심증\n처방:\n"
    "- 이소소르비드 일질산염 20mg, 1일 2회 [유지]"
)


# ---------------------------------------------------------------------------
# 1. 문장 판단 도구
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sentence, expected", [
    ("2026년 5월 15일 내과 진료.", True),
    ("진료일: 2026-05-15 (내과)", True),
    ("2026.05.15 외래 방문.", True),
    ("진단은 고혈압이다.", False),
    ("이전에는 20mg 복용하였다.", False),
])
def test_is_date_sentence(sentence, expected):
    assert is_date_sentence(sentence) is expected


def test_find_drugs_order_and_multi():
    assert find_drugs("이소소르비드 일질산염 20mg, 실로스타졸 100mg을 함께 유지하였다.") == ["이소소르비드 일질산염", "실로스타졸"]
    assert find_drugs("용량은 40mg이며 하루 1번 복용한다.") == []


# ---------------------------------------------------------------------------
# 2. R0 묶음 규칙
# ---------------------------------------------------------------------------

def _texts(text):
    return [c["text"] for c in chunk_document(text, "P999-x", "P999")]


def test_narrative_grouping():
    assert _texts(NARRATIVE) == [
        "2026년 5월 15일 내과 진료. 진단은 협심증, 이상지질혈증이다.",
        "니트로글리세린 설하정 0.6mg을 필요할 때 가슴 통증 시 복용하도록 처방하였다.",
        # 약물명 없는 연속 설명은 앞 처방에 붙는다
        "프라바스타틴을 새로 추가하였다. 용량은 40mg이며 하루 1번 저녁 복용한다.",
        "2026년 8월 8일 내과 진료. 진단은 협심증이다.",
        # 약 교체: 뒤 문장의 약이 앞 문장 약의 부분집합 → 같은 처방
        "비소프롤롤 대신 같은 계열인 메토프롤롤로 변경하였다. 메토프롤롤은 50mg을 1일 2회 복용한다.",
        # 다중 처방 문장 + 공통 속성 문장은 한 청크
        "이소소르비드 일질산염 20mg, 실로스타졸 100mg을 함께 유지하였다. 두 약은 모두 1일 2회 복용하도록 하였다.",
    ]


def test_table_one_line_per_prescription():
    assert _texts(TABLE) == [
        "진료일: 2026-05-15 (내과)\n진단: 협심증\n처방:",
        "- 니트로글리세린 설하정 0.6mg, 필요시, 가슴 통증 시 [신규]",
        "- 이소소르비드 일질산염 20mg, 1일 2회 [신규]",
        "진료일: 2026-08-08 (내과)\n진단: 협심증\n처방:",
        # 같은 약이어도 방문(날짜)이 바뀌면 새 청크
        "- 이소소르비드 일질산염 20mg, 1일 2회 [유지]",
    ]


def test_same_drug_in_new_visit_is_new_chunk():
    kinds = [g["kind"] for g in group_sentences(TABLE)]
    assert kinds == ["header", "prescription", "prescription", "header", "prescription"]


def test_chunk_schema_and_offsets():
    chunks = chunk_document(NARRATIVE, "P999-narrative", "P999")
    for i, c in enumerate(chunks, start=1):
        assert c["chunk_id"] == f"P999-narrative-simple_rule-{i:04d}"
        assert c["chunk_method"] == "simple_rule"
        assert c["patient_id"] == "P999" and c["document_id"] == "P999-narrative"
        assert NARRATIVE[c["start"]:c["end"]] == c["text"]
        assert c["source_spans"] == [{"start": c["start"], "end": c["end"]}]
        assert c["token_count"] > 0
        assert set(c["metadata"]) >= {"dates", "drugs", "chunk_kind"}
    assert chunks[0]["metadata"]["dates"] == ["2026-05-15"]
    assert chunks[4]["metadata"]["drugs"] == ["메토프롤롤", "비소프롤롤"] or \
        set(chunks[4]["metadata"]["drugs"]) == {"메토프롤롤", "비소프롤롤"}
    # 청크끼리 겹치지 않고 순서대로
    assert all(a["end"] <= b["start"] for a, b in zip(chunks, chunks[1:]))


def test_empty_document():
    assert chunk_document("", "P999-x", "P999") == []


def test_no_offsets_argument_and_no_gold_access():
    # R0는 원문만 입력으로 받는다 (정답 위치 offsets 인자 없음, gold 폴더 미참조)
    import ast

    assert "offsets" not in inspect.signature(chunk_document).parameters
    tree = ast.parse(inspect.getsource(simple_rule_chunker))
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef)) and ast.get_docstring(n) is not None}
    code_strings = [n.value for n in ast.walk(tree)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings]
    assert not any("gold" in s or "record_spans" in s for s in code_strings)
    assert "record_spans" not in {getattr(n, "attr", None) for n in ast.walk(tree)}


# ---------------------------------------------------------------------------
# 3. 실제 데이터: gold 처방이 깨지지 않는지
# ---------------------------------------------------------------------------

def test_real_data_keeps_every_prescription_intact():
    from src.evaluation.evaluate_chunk_boundaries import evaluate_chunks

    records_path = ROOT / "data" / "synthetic" / "records.jsonl"
    with open(records_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    result = evaluate_chunks(chunk_all_documents(records), records_path, ROOT / "data" / "gold" / "record_spans.jsonl")
    for fmt in ("narrative", "table"):
        assert result["rx"][fmt]["rx_intact_ratio"] == 1.0
        assert result["boundary"][fmt]["rx_only"]["f1"] == 1.0
        assert result["boundary"][fmt]["all"]["recall"] == 1.0
