"""
A안 경계 라벨 생성 테스트 (src/preprocess/make_boundary_labels.py).

실행: 저장소 최상위 폴더에서  python -m pytest tests/test_make_boundary_labels.py -q
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.preprocess.make_boundary_labels import (
    RULE_NON_RX, build_all_samples, build_sentence_pairs, compute_ambiguous_ratio,
    label_sentence_pair, save_boundary_samples, summarize,
)

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "data" / "synthetic" / "records.jsonl"
RECORD_SPANS = ROOT / "data" / "gold" / "record_spans.jsonl"


def _sent(visit, rx_ids=(), kind="prescription", flags=(), start=0, end=1):
    return {"visit_id": visit, "rx_ids": list(rx_ids), "kind": kind, "flags": list(flags),
            "start": start, "end": end}


# ---------------------------------------------------------------------------
# 1. 라벨 규칙 1~4번 (판단 순서 포함)
# ---------------------------------------------------------------------------

def test_rule1_visit_change_is_boundary():
    a = _sent("P001-V1", ["P001-V1-R5"])
    b = _sent("P001-V2", kind="date")
    assert label_sentence_pair(a, b) == "1"


def test_rule1_wins_over_same_rx_set():
    # 방문이 바뀌면 처방 목록 비교보다 먼저 1로 끝난다
    a = _sent("P001-V1", [])
    b = _sent("P001-V2", [], kind="date")
    assert label_sentence_pair(a, b) == "1"


@pytest.mark.parametrize("kind_a, rx_a, kind_b, rx_b", [
    ("date", [], "diagnosis", []),                     # 날짜 → 진단
    ("diagnosis", [], "header", []),                   # 진단 → 표형 "처방:" 줄
    ("header", [], "prescription", ["P001-V1-R1"]),    # 머리말 → 처방
    ("diagnosis", [], "prescription", ["P001-V1-R1"]),  # 진단 → 처방 (서술형)
])
def test_rule2_empty_rx_sentence_is_not_boundary(kind_a, rx_a, kind_b, rx_b):
    a = _sent("P001-V1", rx_a, kind=kind_a)
    b = _sent("P001-V1", rx_b, kind=kind_b)
    assert label_sentence_pair(a, b) == "0"


def test_rule3_prior_reference_after_other_rx_is_ambiguous():
    # 집합 비교만 하면 "안 겹침 → 1"이 되지만, 규칙 3이 먼저 적용되어야 한다
    a = _sent("P001-V2", ["P001-V2-R1"])
    b = _sent("P001-V2", ["P001-V2-R3"], flags=["prior_reference"])
    assert label_sentence_pair(a, b) == "ambiguous"


def test_prior_reference_after_same_rx_is_zero():
    a = _sent("P001-V2", ["P001-V2-R3"])
    b = _sent("P001-V2", ["P001-V2-R3"], flags=["prior_reference"])
    assert label_sentence_pair(a, b) == "0"


@pytest.mark.parametrize("rx_a, rx_b, expected", [
    (["R1"], ["R1"], "0"),                 # 같음
    (["R1"], ["R2"], "1"),                 # 안 겹침
    (["R1", "R2"], ["R2", "R1"], "0"),     # 순서만 다름 → 같은 집합
    (["R1", "R2"], ["R2", "R3"], "ambiguous"),  # 일부만 겹침
    (["R1", "R2"], ["R2"], "ambiguous"),   # 부분집합도 일부 겹침
])
def test_rule4_set_comparison(rx_a, rx_b, expected):
    a = _sent("P001-V1", rx_a, flags=["multi_rx_sentence"] if len(rx_a) > 1 else [])
    b = _sent("P001-V1", rx_b)
    assert label_sentence_pair(a, b) == expected


# ---------------------------------------------------------------------------
# 2. 샘플 생성·저장·비율
# ---------------------------------------------------------------------------

def test_build_sentence_pairs_uses_original_text_slices():
    text = "2026년 5월 15일 내과 진료. 암로디핀 5mg을 1일 1회 복용한다. 30일분을 처방하였다."
    s1 = (0, text.index("암로디핀") - 1)
    s2 = (text.index("암로디핀"), text.index("30일분") - 1)
    s3 = (text.index("30일분"), len(text))
    sentences = [
        _sent("P001-V1", [], kind="date", start=s1[0], end=s1[1]),
        _sent("P001-V1", ["P001-V1-R1"], start=s2[0], end=s2[1]),
        _sent("P001-V1", ["P001-V1-R1"], start=s3[0], end=s3[1]),
    ]
    samples = build_sentence_pairs(text, "P001-narrative", "P001", sentences)
    assert [s["sample_id"] for s in samples] == ["P001-narrative-S01-S02", "P001-narrative-S02-S03"]
    assert samples[1]["sentence_1"] == "암로디핀 5mg을 1일 1회 복용한다."
    assert samples[1]["sentence_2"] == "30일분을 처방하였다."
    assert [s["label"] for s in samples] == ["0", "0"]
    assert samples[0]["format"] == "narrative"


def test_save_splits_binary_and_ambiguous(tmp_path):
    samples = [{"sample_id": "a", "label": "0"}, {"sample_id": "b", "label": "1"},
               {"sample_id": "c", "label": "ambiguous"}]
    save_boundary_samples(samples, str(tmp_path))
    binary = [json.loads(l) for l in open(tmp_path / "boundary_labels.jsonl", encoding="utf-8")]
    amb = [json.loads(l) for l in open(tmp_path / "boundary_labels_ambiguous.jsonl", encoding="utf-8")]
    assert [s["sample_id"] for s in binary] == ["a", "b"]
    assert [s["sample_id"] for s in amb] == ["c"]


def test_save_creates_empty_ambiguous_file(tmp_path):
    save_boundary_samples([{"sample_id": "a", "label": "0"}], str(tmp_path))
    assert (tmp_path / "boundary_labels_ambiguous.jsonl").read_text(encoding="utf-8") == ""


def test_compute_ambiguous_ratio():
    assert compute_ambiguous_ratio([]) == 0.0
    samples = [{"label": "0"}, {"label": "1"}, {"label": "ambiguous"}, {"label": "0"}]
    assert compute_ambiguous_ratio(samples) == 0.25


# ---------------------------------------------------------------------------
# 3. 실제 데이터: 노션 [11/18~11/19] 변경사항 7번 개수와 대조
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_samples():
    return build_all_samples(RECORDS, RECORD_SPANS)


def test_real_label_counts_match_reference(real_samples):
    summary = summarize(real_samples)
    assert summary["by_format"]["narrative"]["labels"] == {"0": 299, "1": 289, "ambiguous": 0}
    assert summary["by_format"]["table"]["labels"] == {"0": 294, "1": 306, "ambiguous": 0}
    assert summary["ambiguous_ratio"] == 0.0


def test_real_header_and_prior_reference_counts(real_samples):
    narrative = [s for s in real_samples if s["format"] == "narrative"]
    table = [s for s in real_samples if s["format"] == "table"]
    # 서술형 0 중 196개는 머리말(날짜·진단) 경계, 표형 0은 전부 머리말 경계
    assert sum(s["rule"] == RULE_NON_RX for s in narrative) == 196
    assert all(s["rule"] == RULE_NON_RX for s in table if s["label"] == "0")
    # 이전 처방 참조 문장 경계 20개는 모두 0
    prior = [s for s in real_samples if "prior_reference" in s["flags_2"]]
    assert len(prior) == 20 and all(s["label"] == "0" for s in prior)


def test_real_sentences_are_raw_text_without_gold_ids(real_samples):
    records = {json.loads(l)["document_id"]: json.loads(l)["text"]
               for l in open(RECORDS, encoding="utf-8")}
    rx_id_pattern = re.compile(r"P\d{3}-V\d+(-R\d+)?")
    for s in real_samples:
        text = records[s["document_id"]]
        assert s["sentence_1"] == text[s["span_1"][0]:s["span_1"][1]]
        assert s["sentence_2"] == text[s["span_2"][0]:s["span_2"][1]]
        assert not rx_id_pattern.search(s["sentence_1"] + s["sentence_2"])


def test_real_sample_ids_unique(real_samples):
    ids = [s["sample_id"] for s in real_samples]
    assert len(ids) == len(set(ids))
