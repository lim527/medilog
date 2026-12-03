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
