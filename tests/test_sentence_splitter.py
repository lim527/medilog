"""
공통 문장 분리(src/chunking/sentence_splitter.py)와 gold 일치율 측정 테스트.

실행: 저장소 최상위 폴더에서  python -m pytest tests/test_sentence_splitter.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.chunking.sentence_splitter import split_sentence_spans, split_sentences
from src.evaluation.evaluate_sentence_split import compare_document, evaluate

ROOT = Path(__file__).resolve().parents[1]


def _texts(text, backend="rule"):
    return [s for s, _, _ in split_sentences(text, backend=backend)]


# ---------------------------------------------------------------------------
# 1. 규칙 기반 분리: 소수점·날짜·줄바꿈
# ---------------------------------------------------------------------------

def test_narrative_sentences():
    text = "2026년 5월 15일 내과 진료. 진단은 고혈압이다. 암로디핀 5mg을 1일 1회 복용한다."
    assert _texts(text) == ["2026년 5월 15일 내과 진료.", "진단은 고혈압이다.", "암로디핀 5mg을 1일 1회 복용한다."]


@pytest.mark.parametrize("sentence", [
    "니트로글리세린 설하정 0.6mg을 필요할 때 복용한다.",
    "카르베딜롤 6.25mg을 1일 2회 복용한다.",
    "비소프롤롤 12.5mg으로 증량하였다.",
    "2026.09.03에 다시 내원하였다.",
    "2026. 9. 3. 내과 진료.",
])
def test_decimal_and_date_dots_do_not_split(sentence):
    assert _texts(sentence) == [sentence]


def test_table_lines_are_sentences_and_blank_lines_skipped():
    text = "진료일: 2026-05-15 (내과)\n진단: 협심증\n처방:\n- 니트로글리세린 설하정 0.6mg, 필요시 [신규]\n\n진료일: 2026-08-08 (내과)"
    assert _texts(text) == ["진료일: 2026-05-15 (내과)", "진단: 협심증", "처방:",
                            "- 니트로글리세린 설하정 0.6mg, 필요시 [신규]", "진료일: 2026-08-08 (내과)"]


def test_offsets_point_into_original_text_without_whitespace():
    text = "  첫 문장이다.   둘째 문장이다.  \n\n셋째 줄 "
    for sent, s, e in split_sentences(text):
        assert text[s:e] == sent
        assert sent == sent.strip()
    assert _texts(text) == ["첫 문장이다.", "둘째 문장이다.", "셋째 줄"]


def test_empty_text():
    assert split_sentence_spans("") == []
    assert split_sentence_spans(" \n \n") == []


def test_unknown_backend_raises():
    with pytest.raises(ValueError):
        split_sentence_spans("문장이다.", backend="nope")


# ---------------------------------------------------------------------------
# 2. 일치율 계산
# ---------------------------------------------------------------------------

def test_compare_document_counts():
    gold = [(0, 5), (6, 10), (11, 20)]
    pred = [(0, 5), (6, 20)]  # 뒤 두 문장을 합쳐 버림
    c = compare_document(pred, gold)
    assert (c["span_tp"], c["span_pred"], c["span_gold"]) == (1, 2, 3)
    assert (c["boundary_tp"], c["boundary_pred"], c["boundary_gold"]) == (1, 1, 2)
    assert not c["exact"]


# ---------------------------------------------------------------------------
# 3. 실제 데이터: 서술형·표형 모두 gold와 100% 일치
# ---------------------------------------------------------------------------

def _jsonl(rel):
    with open(ROOT / rel, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_rule_splitter_matches_gold_on_real_data():
    result = evaluate(_jsonl("data/synthetic/records.jsonl"), _jsonl("data/gold/record_spans.jsonl"), "rule")
    assert result["errors"] == []
    for fmt in ("narrative", "table"):
        assert result["by_format"][fmt]["span"]["f1"] == 1.0
        assert result["by_format"][fmt]["boundary"]["f1"] == 1.0


def test_kiwi_splitter_matches_gold_on_real_data():
    pytest.importorskip("kiwipiepy")
    result = evaluate(_jsonl("data/synthetic/records.jsonl"), _jsonl("data/gold/record_spans.jsonl"), "kiwi")
    assert result["errors"] == []
