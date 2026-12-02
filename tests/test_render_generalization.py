"""
일반화 문서 생성 테스트 (src/preprocess/render_generalization.py).

저장된 일반화 원문·gold가 다음을 지키는지 검사한다.
- 복용 시점 누락 0건: 복용 시점이 있는 처방(중단 제외)은 그 처방의 span 원문에 복용 시점이 들어 있다.
  정답 JSON 기준이라 "원본 문서에는 있었는데 일반화 문서에서 빠진 경우"도 함께 잡는다.
- freq_expr 불일치 0건: span의 freq_expr = 그 span 원문에 실제로 들어간 횟수 표현.
- 저장된 파일이 지금 코드로 다시 만든 결과와 같다 (오래된 파일을 검사하지 않게).

실행: 저장소 최상위 폴더에서  python -m pytest tests/test_render_generalization.py -q
"""

from __future__ import annotations

import json

import pytest
import yaml

from src.preprocess.generate_patients import ROOT, load_drugs
from src.preprocess.render_generalization import FREQ_EXPRS, SPAN_KEYS, render_all
from src.preprocess.split_dataset import load_splits

ALL_EXPRS = {e for es in FREQ_EXPRS.values() for e in es}


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture(scope="module")
def data():
    cfg = yaml.safe_load(open(ROOT / "configs/default.yaml", encoding="utf-8"))
    paths = cfg["paths"]
    test_ids = set(load_splits(str(ROOT / paths["splits_dir"]))["test"])
    patients = [p for p in _read(ROOT / paths["patients"]) if p["patient_id"] in test_ids]
    texts = {r["document_id"]: r["text"] for r in _read(ROOT / paths["generalization_records"])}
    spans = _read(ROOT / paths["generalization_record_spans"])
    return cfg, paths, patients, texts, spans


def test_timing_not_dropped(data):
    _, _, patients, texts, spans = data
    rx_by_pid = {p["patient_id"]: [rx for v in p["visits"] for rx in v["prescriptions"]] for p in patients}
    missing = []
    for d in spans:
        text = texts[d["document_id"]]
        for rx in rx_by_pid[d["patient_id"]]:
            if rx["status"] == "stop" or not rx["timing"]:
                continue
            body = " ".join(text[s["start"]:s["end"]] for s in d["spans"] if s["rx_id"] == rx["rx_id"])
            if rx["timing"] not in body:
                missing.append((d["document_id"], rx["rx_id"], rx["timing"], body))
    assert not missing, f"복용 시점 누락 {len(missing)}건: {missing[:3]}"


def test_freq_expr_matches_span_text(data):
    _, _, _, texts, spans = data
    bad = []
    for d in spans:
        text = texts[d["document_id"]]
        for s in d["spans"]:
            body = text[s["start"]:s["end"]]
            if set(s["freq_expr"]) != {e for e in ALL_EXPRS if e in body}:
                bad.append((d["document_id"], s["rx_id"], s["freq_expr"], body))
    assert not bad, f"freq_expr 불일치 {len(bad)}건: {bad[:3]}"


def test_saved_files_match_render(data):
    cfg, paths, patients, texts, spans = data
    records = render_all(patients, load_drugs(ROOT / paths["drug_list"]), cfg["seed"])
    assert {r["document_id"]: r["text"] for r in records} == texts
    assert [{k: r[k] for k in SPAN_KEYS} for r in records] == spans
