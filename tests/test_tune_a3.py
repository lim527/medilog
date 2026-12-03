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


# ---------------------------------------------------------------------------
# val 문서 완전성 검증 (#19 리뷰)
# ---------------------------------------------------------------------------

def _docs(pids=("P001", "P002")):
    records = [{"document_id": f"{p}-{f}", "patient_id": p, "format": f, "text": TEXT}
               for p in pids for f in ("narrative", "table")]
    record_spans = [{"document_id": r["document_id"], "patient_id": r["patient_id"], "format": r["format"], "spans": []}
                    for r in records]
    return records, record_spans


def test_val_documents_ok():
    records, spans = _docs()
    assert tune_a3.validate_val_documents(records, spans, {"P001", "P002"}) == []


def test_val_documents_missing_table_document():
    # 리뷰 재현: P002-table을 본문과 gold에서 모두 빼도 예전에는 F1 1.0이 나왔다
    records, spans = _docs()
    records = [r for r in records if r["document_id"] != "P002-table"]
    spans = [d for d in spans if d["document_id"] != "P002-table"]
    errors = tune_a3.validate_val_documents(records, spans, {"P001", "P002"})
    assert any("P002" in e and "문서 구성" in e for e in errors)
    with pytest.raises(ValueError, match="val 문서"):
        tune_a3._raise_if(errors, "val 문서")


def test_val_documents_missing_patient():
    records, spans = _docs(("P001",))
    errors = tune_a3.validate_val_documents(records, spans, {"P001", "P002"})
    assert any(e.startswith("P002") for e in errors)


def test_val_documents_duplicate_ids():
    records, spans = _docs()
    errors = tune_a3.validate_val_documents(records + [records[0]], spans, {"P001", "P002"})
    assert any("본문 문서 ID 중복" in e for e in errors)
    errors = tune_a3.validate_val_documents(records, spans + [spans[0]], {"P001", "P002"})
    assert any("gold 문서 ID 중복" in e for e in errors)


def test_val_documents_text_and_gold_mismatch():
    records, spans = _docs()
    errors = tune_a3.validate_val_documents(records, spans[:-1], {"P001", "P002"})
    assert any("본문과 gold 문서 집합이 다름" in e for e in errors)


@pytest.mark.parametrize("field, value", [("format", "narrative"), ("patient_id", "P001")])
def test_val_documents_metadata_mismatch(field, value):
    # #19 2차 리뷰 재현: gold의 P002-table format만 narrative로 바꿔도 예전에는 통과했다
    records, spans = _docs()
    gold = next(d for d in spans if d["document_id"] == "P002-table")
    gold[field] = value
    errors = tune_a3.validate_val_documents(records, spans, {"P001", "P002"})
    assert any(e.startswith("P002-table") and "(patient_id, format)" in e for e in errors)


# ---------------------------------------------------------------------------
# 경계 확률 캐시 검증 (#19 리뷰)
# ---------------------------------------------------------------------------

def _cache_setup(tmp_path, monkeypatch, fake_probs=None):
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
            return list(fake_probs) if fake_probs is not None else [0.5] * len(pairs)

    monkeypatch.setattr(lc, "load_boundary_model", lambda method, cfg: Fake())
    return config, records, calls, tmp_path / "val_probs.json"


@pytest.mark.parametrize("corrupt", [
    lambda d: d["probs"].__setitem__(0, float("nan")),     # NaN
    lambda d: d["probs"].__setitem__(1, 1.5),              # 0~1 범위 밖
    lambda d: d.update(spans=[], probs=[]),                # 비어 있지 않은 문서에 빈 spans·probs
    lambda d: d["probs"].pop(),                            # 확률 개수 부족
    lambda d: d["spans"].__setitem__(0, [-1, 5]),          # 원문 범위 밖 문장 위치
    lambda d: d.update(spans=[[float(a), float(b)] for a, b in d["spans"]]),  # 실수 좌표 (#19 2차 리뷰)
])
def test_corrupted_cache_is_recomputed(tmp_path, monkeypatch, corrupt):
    config, records, calls, cache = _cache_setup(tmp_path, monkeypatch)
    tune_a3.load_or_compute_probs(records, config, cache)
    assert calls == [3]

    data = json.loads(cache.read_text(encoding="utf-8"))
    corrupt(data["docs"][DOC])
    cache.write_text(json.dumps(data), encoding="utf-8")   # json은 NaN을 그대로 쓰고 읽는다

    fixed = tune_a3.load_or_compute_probs(records, config, cache)
    assert calls == [3, 3]                                  # 재사용하지 않고 다시 계산
    assert fixed[DOC]["probs"] == [0.5, 0.5, 0.5]
    assert tune_a3.validate_probs(records, fixed, config) == []


@pytest.mark.parametrize("make_bad", [
    lambda data: json.dumps(data)[:-20],                       # 잘린 JSON
    lambda data: json.dumps([data]),                           # 최상위가 리스트
    lambda data: json.dumps({**data, "docs": None}),           # docs: null
    lambda data: json.dumps({**data, "docs": {DOC: None}}),    # 문서 항목이 null
])
def test_unreadable_cache_file_is_recomputed(tmp_path, monkeypatch, make_bad):
    # #19 2차 리뷰: 파싱·구조 오류도 멈추지 않고 유효하지 않은 캐시로 보고 다시 계산한다
    config, records, calls, cache = _cache_setup(tmp_path, monkeypatch)
    tune_a3.load_or_compute_probs(records, config, cache)
    cache.write_text(make_bad(json.loads(cache.read_text(encoding="utf-8"))), encoding="utf-8")

    fixed = tune_a3.load_or_compute_probs(records, config, cache)
    assert calls == [3, 3]
    assert tune_a3.validate_probs(records, fixed, config) == []
    assert json.loads(cache.read_text(encoding="utf-8"))["docs"] == fixed   # 올바른 캐시로 다시 저장


def test_invalid_model_output_raises(tmp_path, monkeypatch):
    config, records, _, cache = _cache_setup(tmp_path, monkeypatch, fake_probs=[0.5, float("nan"), 0.5])
    with pytest.raises(ValueError, match="경계 확률"):
        tune_a3.load_or_compute_probs(records, config, cache)
    assert not cache.exists()                               # 잘못된 확률은 저장하지 않는다


def test_cache_key_includes_input_features_and_code():
    config = lc.load_config()
    records = [{"document_id": DOC, "patient_id": "P001", "format": "narrative", "text": TEXT}]
    key = tune_a3._cache_key(records, config, "ckpt")
    other = {**config, "chunking": {**config["chunking"], "sentence_splitter": "kiwi"}}
    assert tune_a3._cache_key(records, other, "ckpt") != key
    assert all((tune_a3.PROJECT_ROOT / f).is_file() for f in tune_a3.INPUT_CODE_FILES)
