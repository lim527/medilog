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
from src.chunking.registry import get_chunker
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


def test_date_link_all_spans_checks_every_chunk():
    # 처방 V1-R1이 두 청크로 나뉨: 첫 청크에는 맞는 날짜, 뒤 청크에는 날짜 없음 / 다른 방문 날짜
    doc = _doc()
    doc["spans"].append({"rx_id": "V1-R1", "visit_id": "V1", "start": 22, "end": 25})
    base = [_rx_chunk(12, 21, [0, 10]), None, _rx_chunk(42, 50, [30, 40])]

    base[1] = _rx_chunk(21, 26, None)
    first = eg.date_link_scores([doc], {"D": base})["narrative"]
    whole = eg.date_link_scores([doc], {"D": base}, all_spans=True)["narrative"]
    assert (first["correct"], first["missing"]) == (2, 0)          # 첫 span 기준은 뒤 청크를 보지 않는다
    assert (whole["correct"], whole["wrong"], whole["missing"]) == (1, 0, 1)
    assert whole["missing_rx_ids"] == ["V1-R1"]

    base[1] = _rx_chunk(21, 26, [30, 40])                          # 뒤 청크에 V2 날짜 → 틀림이 없음보다 우선
    whole = eg.date_link_scores([doc], {"D": base}, all_spans=True)["narrative"]
    assert (whole["correct"], whole["wrong"], whole["missing"]) == (1, 1, 0)

    # span을 덮는 청크가 하나도 없으면 없음
    whole = eg.date_link_scores([doc], {"D": [_rx_chunk(42, 50, [30, 40])]}, all_spans=True)["narrative"]
    assert (whole["correct"], whole["missing"]) == (1, 1)


def test_date_link_all_spans_requires_span_coverage():
    # V1-R1 span [12,20)과 [22,25). 청크는 맞는 날짜를 붙였지만 span 일부가 어떤 청크에도 덮이지 않음 → 없음
    doc = _doc()
    doc["spans"].append({"rx_id": "V1-R1", "visit_id": "V1", "start": 22, "end": 25})
    v2 = _rx_chunk(42, 50, [30, 40])

    def score(chunks):
        d = eg.date_link_scores([doc], {"D": chunks}, all_spans=True)["narrative"]
        return d["correct"], d["wrong"], d["missing"]

    assert score([_rx_chunk(12, 26, [0, 10]), v2]) == (2, 0, 0)                          # 다 덮임 → 맞음
    assert score([_rx_chunk(12, 18, [0, 10]), _rx_chunk(22, 26, [0, 10]), v2]) == (1, 0, 1)  # [18,20) 빠짐
    assert score([_rx_chunk(12, 24, [0, 10]), v2]) == (1, 0, 1)                          # 뒤 span 끝 [24,25) 빠짐
    assert score([_rx_chunk(12, 21, [0, 10]), v2]) == (1, 0, 1)                          # 뒤 span 전체 빠짐
    # 맞닿은 두 청크로 빈틈없이 덮이면 맞음
    assert score([_rx_chunk(12, 16, [0, 10]), _rx_chunk(16, 26, [0, 10]), v2]) == (2, 0, 0)


@pytest.mark.parametrize("statuses, expected", [
    # 처방 V1-R1을 덮는 두 청크의 날짜 상태 → 처방 판정 (우선순위: 틀림 > 없음 > 맞음)
    (("correct", "correct"), "correct"),
    (("correct", "missing"), "missing"),
    (("missing", "correct"), "missing"),
    (("correct", "wrong"), "wrong"),
    (("wrong", "missing"), "wrong"),
    (("missing", "wrong"), "wrong"),
    (("missing", "missing"), "missing"),
])
def test_date_link_all_spans_priority(statuses, expected):
    date_of = {"correct": [0, 10], "wrong": [30, 40], "missing": None}
    doc = _doc()
    doc["spans"].append({"rx_id": "V1-R1", "visit_id": "V1", "start": 22, "end": 25})
    chunks = [_rx_chunk(12, 21, date_of[statuses[0]]), _rx_chunk(21, 26, date_of[statuses[1]]),
              _rx_chunk(42, 50, [30, 40])]
    d = eg.date_link_scores([doc], {"D": chunks}, all_spans=True)["narrative"]
    assert d[expected] == 1 + (expected == "correct")    # V2-R1은 항상 맞음
    assert d["correct"] + d["wrong"] + d["missing"] == d["rx_total"] == 2
    if expected != "correct":
        assert d[f"{expected}_rx_ids"] == ["V1-R1"]


# ---------------------------------------------------------------------------
# Gold ID 검증 (PR 리뷰, 2026-12-06)
# ---------------------------------------------------------------------------

def _duplicate_record(m):
    m["data"]["records"].append(dict(m["data"]["records"][0]))


def _duplicate_gold(m):
    m["data"]["record_spans"].append(dict(m["data"]["record_spans"][0]))


def _orphan_gold(m):
    m["data"]["generalization_record_spans"].append(
        {**m["data"]["generalization_record_spans"][0], "document_id": "P999-narrative-gen"})


def _wrong_visit_id(m):
    # 처방 ID는 그대로 두고 방문 ID만 다른 방문으로 바꾼다
    doc = m["data"]["record_spans"][0]
    other = next(d["visit_id"] for d in doc["date_spans"] if d["visit_id"] != doc["spans"][0]["visit_id"])
    doc["spans"][0]["visit_id"] = other


def _unknown_date_visit(m):
    m["data"]["generalization_record_spans"][0]["date_spans"][0]["visit_id"] = "P999-V1"


@pytest.mark.parametrize("breaker, message", [
    (_duplicate_record, "원문 문서 ID 중복"),
    (_duplicate_gold, "gold 문서 ID 중복"),
    (_orphan_gold, "원문 없는 gold 문서"),
    (_wrong_visit_id, "방문 ID .* 처방 이력"),
    (_unknown_date_visit, "date_spans 방문 ID"),
])
def test_invalid_gold_ids_raise_and_save_nothing(mock, breaker, message):
    breaker(mock)
    with pytest.raises(ValueError, match=message):
        mock["run"]()
    assert not mock["metrics"].exists()


# ---------------------------------------------------------------------------
# 실제 청커로 두 세트 전체 경로 실행 (Fixed256·R0·R1, A0는 체크포인트가 있을 때만)
# ---------------------------------------------------------------------------

@pytest.fixture
def real_metrics(mock, monkeypatch):
    """가짜 청커 대신 registry의 실제 청커로 main()을 돌린 metrics.json."""
    monkeypatch.setattr(eg, "_chunk", lambda method, records, config: get_chunker(method, CONFIG)(records))
    if not (learned_chunker.checkpoint_dir("learned_a0", CONFIG) / "config.json").exists():
        methods = [m for m in eg.evaluation_methods(CONFIG) if not m.startswith("learned_")]
        monkeypatch.setattr(eg, "evaluation_methods", lambda config: methods)
    mock["run"]()
    return json.loads(mock["metrics"].read_text(encoding="utf-8"))


def test_real_chunkers_on_both_sets(real_metrics):
    methods = {key.split("/")[1] for key in real_metrics}
    assert {"fixed_256", "simple_rule", "simple_rule_date"} <= methods
    for set_name in ("original", "generalization"):
        for method in methods:
            m = real_metrics[f"{set_name}/{method}"]
            for fmt in eg.FORMATS:
                # 형식별 분모가 양수
                assert m["rx"][fmt]["rx_total"] > 0
                assert m["size"][fmt]["n_chunks"] > 0
                b = m["boundary"][fmt]["all"]
                assert b["tp"] + b["fn"] > 0


def test_real_date_link_counts_sum_to_total(real_metrics):
    for set_name in ("original", "generalization"):
        m = real_metrics[f"{set_name}/simple_rule_date"]
        for key in ("date_link", "date_link_all_spans"):
            for fmt in eg.FORMATS:
                d = m[key][fmt]
                assert d["rx_total"] == m["rx"][fmt]["rx_total"] > 0
                assert d["correct"] + d["wrong"] + d["missing"] == d["rx_total"]


def test_real_r0_r1_boundary_and_rx_equal(real_metrics):
    # R1은 start/end가 R0와 같으므로 경계 지표·처방 보존율이 같아야 한다
    for set_name in ("original", "generalization"):
        r0, r1 = real_metrics[f"{set_name}/simple_rule"], real_metrics[f"{set_name}/simple_rule_date"]
        assert r0["boundary"] == r1["boundary"]
        assert r0["rx"] == r1["rx"]


def test_real_learned_a0_runs(real_metrics):
    if "original/learned_a0" not in real_metrics:
        pytest.skip("learned_a0 체크포인트가 로컬에 없음")
    for set_name in ("original", "generalization"):
        assert real_metrics[f"{set_name}/learned_a0"]["rx"]["narrative"]["rx_total"] > 0
