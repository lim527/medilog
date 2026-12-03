"""
청킹 방법 목록(src/chunking/registry.py)과 방법별 인덱스·검색 평가 연결 테스트.

- 기존 fixed_* 동작이 바뀌지 않는지 (방법 이름, 인덱스 폴더, 기본 실행 대상)
- simple_rule, learned_a0~a3 이름을 받는지
- 검색 결과 파일에서 실행한 방법의 행만 바뀌고, (qid, chunk_method, doc_format, k) 키가 겹치면 저장하지 않는지

실행: 저장소 최상위 폴더에서  python -m pytest tests/test_chunk_methods.py -q
"""

from __future__ import annotations

import json

import pytest

from src.chunking.registry import available_chunk_methods, fixed_chunk_methods, get_chunker
from src.evaluation import run_evaluation
from src.retrieval import build_indexes

CONFIG = {"chunking": {"chunk_size_candidates": [64, 256],
                       "learned_variants": ["learned_a0", "learned_a1", "learned_a2", "learned_a3"]}}


# ---------------------------------------------------------------------------
# 1. 방법 이름 목록
# ---------------------------------------------------------------------------

def test_available_methods_order_and_names():
    assert available_chunk_methods(CONFIG) == [
        "fixed_64", "fixed_256", "simple_rule", "simple_rule_date", "learned_a0", "learned_a1", "learned_a2", "learned_a3"]


def test_minimal_config_without_learned_variants_uses_default():
    # run_rag 테스트처럼 chunk_size_candidates만 있는 설정에서도 동작해야 한다
    methods = available_chunk_methods({"chunking": {"chunk_size_candidates": [256]}})
    assert methods[:2] == ["fixed_256", "simple_rule"]
    assert "learned_a2" in methods


def test_real_config_keeps_existing_fixed_methods():
    assert run_evaluation.CHUNK_METHODS == ["fixed_64", "fixed_128", "fixed_256", "fixed_512", "fixed_1024"]
    assert run_evaluation.CHUNK_METHODS == fixed_chunk_methods(run_evaluation.CONFIG)
    assert {"simple_rule", "simple_rule_date", "learned_a0", "learned_a3"} <= set(run_evaluation.AVAILABLE_CHUNK_METHODS)


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        get_chunker("fixed_999", CONFIG)
    with pytest.raises(ValueError):
        get_chunker("learned", CONFIG)


def test_learned_without_checkpoint_raises(tmp_path):
    # 체크포인트 폴더가 없으면 조용히 넘어가지 않고 FileNotFoundError를 낸다
    real = run_evaluation.CONFIG
    config = {**real, "chunking": {**real["chunking"], **CONFIG["chunking"]},
              "paths": {**real["paths"], "boundary_models_dir": str(tmp_path / "none")}}
    with pytest.raises(FileNotFoundError):
        get_chunker("learned_a0", config)([{"text": "x", "document_id": "P001-narrative", "patient_id": "P001"}])


RECORDS = [{"document_id": "P001-narrative", "patient_id": "P001", "format": "narrative",
            "text": "2026년 5월 15일 내과 진료. 암로디핀 5mg을 1일 1회 복용하도록 처방하였다."}]


def test_build_chunks_int_is_same_as_before():
    from src.chunking.fixed_chunker import chunk_document

    expected = chunk_document(RECORDS[0]["text"], "P001-narrative", "P001", chunk_size=64)
    assert build_indexes.build_chunks(RECORDS, 64, CONFIG) == expected
    assert build_indexes.build_chunks(RECORDS, "fixed_64", CONFIG) == expected


def test_build_chunks_simple_rule():
    chunks = build_indexes.build_chunks(RECORDS, "simple_rule", CONFIG)
    assert [c["chunk_method"] for c in chunks] == ["simple_rule", "simple_rule"]


def test_index_paths_and_metadata_use_method_name(tmp_path, monkeypatch):
    # 실제 실험 결과에 영향을 주지 않도록 임시 경로를 사용한다.
    index_root = tmp_path / "results" / "retrieval-200" / "indexes"

    monkeypatch.setattr(
        build_indexes,
        "get_index_root",
        lambda config=None: index_root,
    )

    assert build_indexes.to_chunk_method(256) == "fixed_256"
    assert build_indexes.to_chunk_method("simple_rule") == "simple_rule"

    # 테스트용 원본 문서의 데이터셋 해시를 계산한다.
    dataset_hash = build_indexes.compute_dataset_hash(RECORDS)

    out = index_root / "simple_rule" / "all"
    out.mkdir(parents=True)

    # 문자열 청킹 방법 이름을 사용하는 경우
    build_indexes.save_index_metadata(
        str(out),
        "fake-model",
        4,
        "simple_rule",
        dataset_hash,
    )

    metadata = json.loads(
        (out / "metadata.json").read_text(encoding="utf-8")
    )

    assert metadata["chunk_method"] == "simple_rule"
    assert metadata["dataset_hash"] == dataset_hash

    # 기존처럼 정수 청크 크기를 사용하는 경우
    build_indexes.save_index_metadata(
        str(out),
        "fake-model",
        4,
        256,
        dataset_hash,
    )

    metadata = json.loads(
        (out / "metadata.json").read_text(encoding="utf-8")
    )

    assert metadata["chunk_method"] == "fixed_256"
    assert metadata["dataset_hash"] == dataset_hash

    # 파일이 없으면 기존 인덱스를 재사용하지 않는다.
    assert build_indexes.check_existing_index(
        "learned_a0",
        [],
        "fake-model",
        dataset_hash,
    ) is False


def test_build_indexes_main_rejects_unknown_method():
    with pytest.raises(ValueError):
        build_indexes.main(["no_such_method"])


# ---------------------------------------------------------------------------
# 2. 검색 결과 파일: 방법 B (실행한 방법의 행만 교체)
# ---------------------------------------------------------------------------

def _row(qid, method, fmt="narrative", k=1, recall=1):
    return {"qid": qid, "chunk_method": method, "doc_format": fmt, "k": k, "evidence_recall": recall}


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_save_replaces_only_executed_method(tmp_path):
    path = tmp_path / "retrieval_results.jsonl"
    fixed_rows = [_row("P001-Q1", "fixed_256"), _row("P001-Q1", "fixed_256", k=3)]
    run_evaluation.save_retrieval_results(fixed_rows, path)

    # simple_rule을 추가해도 fixed 행은 남는다
    r0_old = [_row("P001-Q1", "simple_rule", recall=0)]
    run_evaluation.save_retrieval_results(r0_old, path)
    assert _read(path) == fixed_rows + r0_old

    # simple_rule을 다시 돌리면 simple_rule 행만 통째로 바뀐다
    r0_new = [_row("P001-Q1", "simple_rule", recall=1), _row("P001-Q2", "simple_rule")]
    run_evaluation.save_retrieval_results(r0_new, path)
    assert _read(path) == fixed_rows + r0_new


def test_save_rejects_duplicate_keys_and_keeps_file(tmp_path):
    path = tmp_path / "retrieval_results.jsonl"
    original = [_row("P001-Q1", "fixed_256")]
    run_evaluation.save_retrieval_results(original, path)

    dup = [_row("P001-Q1", "simple_rule"), _row("P001-Q1", "simple_rule")]
    with pytest.raises(ValueError):
        run_evaluation.save_retrieval_results(dup, path)
    assert _read(path) == original
    assert not (tmp_path / "retrieval_results.jsonl.tmp").exists()


def test_merge_rejects_duplicates_already_in_existing_file():
    existing = [_row("P001-Q1", "fixed_256"), _row("P001-Q1", "fixed_256")]
    with pytest.raises(ValueError):
        run_evaluation.merge_retrieval_results(existing, [_row("P001-Q1", "simple_rule")])


def test_same_qid_different_method_is_not_duplicate():
    rows = [_row("P001-Q1", "fixed_256"), _row("P001-Q1", "simple_rule"),
            _row("P001-Q1", "simple_rule", fmt="table"), _row("P001-Q1", "simple_rule", k=3)]
    assert run_evaluation.find_duplicate_keys(rows) == []


def test_evaluation_main_rejects_unknown_method():
    with pytest.raises(ValueError):
        run_evaluation.main(["no_such_method"])


def test_cli_parsing():
    assert run_evaluation.parse_args([]).methods is None
    assert run_evaluation.parse_args(["--methods", "simple_rule", "fixed_256"]).methods == ["simple_rule", "fixed_256"]
    assert build_indexes.parse_args(["--methods", "simple_rule"]).methods == ["simple_rule"]
