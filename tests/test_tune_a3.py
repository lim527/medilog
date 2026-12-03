"""
A3 튜닝 테스트 (src/evaluation/tune_a3.py).

실제 체크포인트 없이 정해 둔 경계 확률로 지표 계산·조합 선택·캐시 재사용을 확인한다.

실행: 저장소 최상위 폴더에서  python -m pytest tests/test_tune_a3.py -q
"""

from __future__ import annotations

import json

import pytest

from src.chunking import learned_chunker as lc
from src.chunking.sentence_splitter import split_sentence_spans
from src.evaluation import tune_a3

TEXT = ("2026년 5월 15일 내과 진료. 암로디핀 5mg을 1일 1회 복용한다. "
        "로사르탄 50mg을 1일 1회 복용한다. 로사르탄은 아침에 복용한다.")
# 문장: 0 날짜 / 1 암로디핀 / 2 로사르탄 / 3 로사르탄 연속 → 정답 경계: 0|1 유지(머리말), 1|2 경계, 2|3 유지
DOC = "P001-narrative"
SPANS = split_sentence_spans(TEXT)
GOLD = ["0", "1", "0"]
RULES = ["non_rx_sentence", "disjoint_rx", "same_rx"]


def char_count(text):
    return len(text)


def fixture_data(probs, fmt="narrative", doc=DOC, text=TEXT):
    records = [{"document_id": doc, "patient_id": "P001", "format": fmt, "text": text}]
    samples = [{"document_id": doc, "format": fmt, "label": GOLD[i], "rule": RULES[i],
                "span_1": list(SPANS[i]), "span_2": list(SPANS[i + 1])} for i in range(3)]
    record_spans = [{"document_id": doc, "format": fmt, "spans": [
        {"rx_id": "P001-V1-R1", "start": SPANS[1][0], "end": SPANS[1][1]},
        {"rx_id": "P001-V1-R2", "start": SPANS[2][0], "end": SPANS[3][1]},
    ]}]
    probs_by_doc = {doc: {"spans": [list(s) for s in SPANS], "probs": probs}}
    return records, samples, record_spans, probs_by_doc


def both_formats(probs):
    """서술형·표형 문서 한 개씩 (선택 키가 두 형식 지표를 모두 쓰므로)."""
    a = fixture_data(probs, "narrative", "P001-narrative")
    b = fixture_data(probs, "table", "P001-table")
    return ([*a[0], *b[0]], [*a[1], *b[1]], [*a[2], *b[2]], {**a[3], **b[3]})


def test_evaluate_setting_perfect_split():
    records, samples, spans, probs = both_formats([0.05, 0.95, 0.1])
    m = tune_a3.evaluate_setting(records, probs, samples, spans, 0.5, None, char_count)
    assert m["boundary"]["narrative"]["all"]["f1"] == 1.0
    assert m["rx"]["narrative"]["rx_intact_ratio"] == 1.0
    assert m["size"]["narrative"]["n_chunks"] == 2


def test_max_tokens_cap_breaks_prescription():
    records, samples, spans, probs = both_formats([0.05, 0.95, 0.1])
    # 로사르탄 처방(문장 2·3)보다 작은 한도 → 처방이 쪼개져 보존율·F1이 떨어진다
    cap = len(TEXT[SPANS[2][0]:SPANS[3][1]]) - 1
    m = tune_a3.evaluate_setting(records, probs, samples, spans, 0.5, cap, char_count)
    assert m["rx"]["narrative"]["rx_intact_ratio"] == 0.5
    assert m["boundary"]["narrative"]["all"]["f1"] < 1.0


def test_run_grid_selects_best_then_simplest():
    records, samples, spans, probs = both_formats([0.05, 0.95, 0.1])
    small = len(TEXT[SPANS[2][0]:SPANS[3][1]]) - 1
    result = tune_a3.run_grid(records, probs, samples, spans,
                              thresholds=[0.3, 0.5, 0.97], max_tokens_list=[None, small, 500],
                              default_threshold=0.5, count_tokens=char_count)
    assert len(result["rows"]) == 9
    # 0.97은 경계를 놓쳐 F1이 낮다. 0.3·0.5는 동점 → 기본값 0.5. 한도 500과 제한 없음은 동점 → 제한 없음
    assert result["selected"] == {"threshold": 0.5, "max_chunk_tokens": None}


def test_selection_key_order():
    def row(f1n, rxn, f1t, rxt, cap, th):
        return {"threshold": th, "max_chunk_tokens": cap, "metrics": {
            "boundary": {"narrative": {"all": {"f1": f1n}}, "table": {"all": {"f1": f1t}}},
            "rx": {"narrative": {"rx_intact_ratio": rxn}, "table": {"rx_intact_ratio": rxt}}}}

    key = lambda r: tune_a3.selection_key(r, 0.5)  # noqa: E731
    # 서술형 F1이 가장 먼저
    assert key(row(0.9, 0.1, 0.1, 0.1, 32, 0.9)) > key(row(0.8, 1.0, 1.0, 1.0, None, 0.5))
    # 서술형 F1이 같으면 서술형 처방 보존율
    assert key(row(0.9, 0.9, 0.1, 0.1, 32, 0.9)) > key(row(0.9, 0.8, 1.0, 1.0, None, 0.5))
    # 지표가 모두 같으면 제한 없음 > 큰 한도 > 작은 한도
    assert key(row(1, 1, 1, 1, None, 0.5)) > key(row(1, 1, 1, 1, 256, 0.5)) > key(row(1, 1, 1, 1, 64, 0.5))
    # 그다음 기본 임계값에 가까운 쪽
    assert key(row(1, 1, 1, 1, None, 0.4)) > key(row(1, 1, 1, 1, None, 0.2))


def test_probability_summary():
    s = tune_a3.probability_summary({"D": {"spans": [], "probs": [0.0, 0.005, 0.5, 0.999, 1.0]}})
    assert s["n_gaps"] == 5
    assert sum(s["histogram"].values()) == 5
    assert s["histogram"]["[0.99, 1.0)"] == 2


def test_probs_cache_reused_and_invalidated(tmp_path, monkeypatch):
    config = lc.load_config()
    config = {**config, "paths": {**config["paths"], "boundary_models_dir": str(tmp_path / "models")}}
    ckpt = lc.checkpoint_dir("learned_a3", config)
    ckpt.mkdir(parents=True)
    (ckpt / "model.safetensors").write_bytes(b"v1")
    records = [{"document_id": DOC, "patient_id": "P001", "format": "narrative", "text": TEXT}]

    calls = []

    class Fake:
        def predict_proba(self, pairs):
            calls.append(len(pairs))
            return [0.5] * len(pairs)

    monkeypatch.setattr(lc, "load_boundary_model", lambda method, cfg: Fake())
    cache = tmp_path / "val_probs.json"
    first = tune_a3.load_or_compute_probs(records, config, cache)
    assert first[DOC]["probs"] == [0.5, 0.5, 0.5] and calls == [3]

    tune_a3.load_or_compute_probs(records, config, cache)   # 같은 조건 → 재사용
    assert calls == [3]

    (ckpt / "model.safetensors").write_bytes(b"v2")          # 체크포인트가 바뀜 → 다시 계산
    tune_a3.load_or_compute_probs(records, config, cache)
    assert calls == [3, 3]
    assert json.loads(cache.read_text(encoding="utf-8"))["checkpoint"] == str(ckpt)


def test_missing_checkpoint(tmp_path):
    config = lc.load_config()
    config = {**config, "paths": {**config["paths"], "boundary_models_dir": str(tmp_path)}}
    with pytest.raises(FileNotFoundError, match="A3"):
        tune_a3.load_or_compute_probs([], config, tmp_path / "c.json")


def test_inference_settings_allow_no_cap():
    config = lc.load_config()
    bm = {**config["boundary_model"], "threshold": 0.3, "max_chunk_tokens": None}
    assert lc.get_inference_settings("learned_a3", {**config, "boundary_model": bm}) == (0.3, None)
