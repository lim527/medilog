"""
일반화 평가 입력 검증 테스트 (src/evaluation/evaluate_generalization.py).

실제 test 환자 2명의 기존·일반화 문서를 임시 폴더에 복사한 모의 데이터로 main()을 돌린다.
청커는 모델 없이 문서 전체를 청크 하나로 돌려주는 가짜로 바꾼다.
입력이 틀리면 ValueError가 나고 metrics.json이 생기지 않아야 하며, 정상 입력은 통과해야 한다.

실행: 저장소 최상위 폴더에서  python -m pytest tests/test_evaluate_generalization.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.chunking import learned_chunker
from src.evaluation import evaluate_generalization as eg
from src.preprocess.split_dataset import load_splits

ROOT = Path(__file__).resolve().parents[1]
CONFIG = learned_chunker.load_config()
FILES = ("patients", "records", "record_spans", "generalization_records", "generalization_record_spans")


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _whole_doc_chunks(method, records, config):
    return [{"document_id": r["document_id"], "start": 0, "end": len(r["text"]), "token_count": 1} for r in records]


@pytest.fixture
def mock(tmp_path, monkeypatch):
    """임시 폴더에 test 환자 2명 분량의 입력을 만들고, 파일 내용을 고칠 수 있는 dict를 돌려준다."""
    ids = load_splits(str(ROOT / CONFIG["paths"]["splits_dir"]))["test"][:2]
    paths = {k: f"in/{k}.jsonl" for k in FILES} | {"splits_dir": "in/splits", "generalization_results_dir": "out"}
    data = {k: [r for r in _read(ROOT / CONFIG["paths"][k]) if r["patient_id"] in ids] for k in FILES}
    (tmp_path / "in/splits").mkdir(parents=True)
    (tmp_path / "in/splits/patient_split.json").write_text(
        json.dumps({"train": [], "val": [], "test": ids}), encoding="utf-8")
    monkeypatch.setattr(eg, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(learned_chunker, "load_config", lambda: {**CONFIG, "paths": paths})
    monkeypatch.setattr(eg, "_chunk", _whole_doc_chunks)

    def run():
        for k in FILES:
            _write(tmp_path / paths[k], data[k])
        eg.main()

    return {"ids": ids, "data": data, "run": run, "metrics": tmp_path / "out/metrics.json"}


def test_valid_input_passes(mock):
    mock["run"]()
    assert mock["metrics"].exists()


def _drop_patient(m):
    m["data"]["generalization_records"] = [r for r in m["data"]["generalization_records"]
                                           if r["patient_id"] != m["ids"][1]]


def _drop_document(m):
    m["data"]["records"] = [r for r in m["data"]["records"]
                            if (r["patient_id"], r["format"]) != (m["ids"][0], "table")]


def _shift_gold_offset(m):
    span = m["data"]["generalization_record_spans"][0]["spans"][0]
    span["start"] += 2
    span["end"] += 2


def _drop_rx_spans(m):
    # 처방 하나의 span을 모두 뺀 gold (보존율 분모가 줄어드는 경우)
    doc = m["data"]["generalization_record_spans"][0]
    rid = doc["spans"][0]["rx_id"]
    doc["spans"] = [s for s in doc["spans"] if s["rx_id"] != rid]


def _empty_chunks(m, monkeypatch):
    monkeypatch.setattr(eg, "_chunk", lambda method, records, config: [])


def _skip_sentences(m, monkeypatch):
    # 문서 앞 절반만 덮는 청커: 뒤쪽 문장 시작점이 어떤 청크에도 없다
    monkeypatch.setattr(eg, "_chunk", lambda method, records, config: [
        {**c, "end": c["end"] // 2} for c in _whole_doc_chunks(method, records, config)])


@pytest.mark.parametrize("breaker, message", [
    (_drop_patient, "환자 문서 없음"),
    (_drop_document, "문서 구성"),
    (_shift_gold_offset, "원문과 안 맞음|약 이름"),
    (_drop_rx_spans, "span이 없거나"),
    (_empty_chunks, "청커 출력이 비어 있음"),
    (_skip_sentences, "어떤 청크에도 없음"),
])
def test_invalid_input_raises_and_saves_nothing(mock, monkeypatch, breaker, message):
    if breaker in (_empty_chunks, _skip_sentences):
        breaker(mock, monkeypatch)
    else:
        breaker(mock)
    with pytest.raises(ValueError, match=message):
        mock["run"]()
    assert not mock["metrics"].exists()


# ---------------------------------------------------------------------------
# 평가 방법 목록과 R1 날짜 연결 정확도 (2026-12-05)
# ---------------------------------------------------------------------------

def test_evaluation_methods_follow_final_conditions():
    # 최종 Test 비교 조건의 청킹 방법 (Full-document 제외, 중복 제거, 설정 순서)
    assert eg.evaluation_methods(CONFIG) == ["fixed_256", "simple_rule", "learned_a0", "simple_rule_date"]


def test_valid_input_saves_date_link_only_for_date_rule(mock):
    mock["run"]()
    metrics = json.loads(mock["metrics"].read_text(encoding="utf-8"))
    for set_name in ("original", "generalization"):
        assert "date_link" in metrics[f"{set_name}/simple_rule_date"]
        assert "date_link" not in metrics[f"{set_name}/simple_rule"]


def _doc():
    # 방문 2개: V1 날짜 [0,10), 처방 R1 [12,20) / V2 날짜 [30,40), 처방 R1 [42,50)
    return {"document_id": "D", "format": "narrative",
            "date_spans": [{"visit_id": "V1", "start": 0, "end": 10}, {"visit_id": "V2", "start": 30, "end": 40}],
            "spans": [{"rx_id": "V1-R1", "visit_id": "V1", "start": 12, "end": 20},
                      {"rx_id": "V2-R1", "visit_id": "V2", "start": 42, "end": 50}]}


def _rx_chunk(start, end, date_span):
    return {"start": start, "end": end, "metadata": {"date_span": date_span}}


def test_date_link_correct_wrong_missing():
    # V1 처방에는 V1 날짜 문장(포함 구간) → 맞음 / V2 처방에 V1 날짜 → 틀림
    chunks = [_rx_chunk(12, 20, [0, 11]), _rx_chunk(42, 50, [0, 11])]
    d = eg.date_link_scores([_doc()], {"D": chunks})["narrative"]
    assert (d["correct"], d["wrong"], d["missing"]) == (1, 1, 0)
    assert d["wrong_rx_ids"] == ["V2-R1"]

    # 날짜를 붙이지 않은 청크 → 없음 (청크에 metadata가 없어도 없음)
    chunks = [_rx_chunk(12, 20, None), {"start": 42, "end": 50}]
    d = eg.date_link_scores([_doc()], {"D": chunks})["narrative"]
    assert (d["correct"], d["wrong"], d["missing"]) == (0, 0, 2)
    assert d["missing_ratio"] == 1.0


def test_date_link_uses_chunk_of_first_span():
    # 처방 span이 둘이면 앞 span이 든 청크로 판단한다
    doc = _doc()
    doc["spans"].append({"rx_id": "V1-R1", "visit_id": "V1", "start": 22, "end": 25})
    chunks = [_rx_chunk(12, 21, [0, 10]), _rx_chunk(21, 26, None), _rx_chunk(42, 50, [30, 40])]
    d = eg.date_link_scores([doc], {"D": chunks})["narrative"]
    assert (d["correct"], d["wrong"], d["missing"]) == (2, 0, 0)


def test_real_date_rule_chunks_on_original_test_documents():
    # 기존 test 문서는 날짜가 문장 맨 앞이라 R1이 모든 처방에 맞는 날짜를 붙인다
    ids = set(load_splits(str(ROOT / CONFIG["paths"]["splits_dir"]))["test"][:3])
    records = [r for r in _read(ROOT / CONFIG["paths"]["records"]) if r["patient_id"] in ids]
    spans = [d for d in _read(ROOT / CONFIG["paths"]["record_spans"]) if d["patient_id"] in ids]
    by_doc: dict = {}
    for c in eg._chunk("simple_rule_date", records, CONFIG):
        by_doc.setdefault(c["document_id"], []).append(c)
    for d in eg.date_link_scores(spans, by_doc).values():
        assert d["correct_ratio"] == 1.0 and d["wrong"] == 0
