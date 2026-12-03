"""
청킹 방법 이름 ↔ 청킹 함수 목록 (인덱스 생성·검색 평가·RAG 공용).

src/retrieval/build_indexes.py, src/evaluation/run_evaluation.py, src/evaluation/run_rag.py가
모두 이 목록 하나만 보고 "어떤 chunk_method가 있는지", "그 청크를 어떻게 만드는지"를 정한다.
새 청킹 방법을 추가할 때는 여기에 한 줄만 추가하면 된다.

방법 이름 규칙 (results/indexes/{chunk_method}/, 결과 파일의 chunk_method 값과 같다):
    - fixed_{크기}       : Fixed-size (configs/default.yaml chunking.chunk_size_candidates)
    - simple_rule        : R0 Simple Rule (A안·B안 공통 기준선)
    - simple_rule_date   : 날짜 포함 규칙 (R0 + 처방 청크마다 방문 날짜 문장 연결, date_rule_chunker.py)
    - learned_a0 ~ a3    : A안 학습 기반 (configs/default.yaml chunking.learned_variants)
                           Ablation 버전은 learned_{버전}_{제거 요소} 형식으로 추가한다 (예: learned_a2_no_date)
    - structure_aware, rule_based : 구현되면 추가

청킹 함수는 모두 같은 형태다: records(records.jsonl 항목 목록) → 청크 목록 (docs/schemas.md 3장).
청킹 함수는 원문(text)만 쓰고 정답 파일(data/gold/)은 읽지 않는다.
"""

from __future__ import annotations

from typing import Any, Callable

ChunkFn = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]

SIMPLE_RULE = "simple_rule"
SIMPLE_RULE_DATE = "simple_rule_date"
DEFAULT_LEARNED_VARIANTS = ["learned_a0", "learned_a1", "learned_a2", "learned_a3"]


def fixed_method_name(chunk_size: int) -> str:
    """Fixed-size 청크 크기 → 방법 이름 (예: 256 → "fixed_256")."""
    return f"fixed_{chunk_size}"


def fixed_chunk_methods(config: dict[str, Any]) -> list[str]:
    """설정의 청크 크기 후보로 만든 Fixed-size 방법 이름 (기존 실험 순서 그대로)."""
    sizes = config.get("chunking", {}).get("chunk_size_candidates", [])
    return [fixed_method_name(size) for size in sizes]


def learned_chunk_methods(config: dict[str, Any]) -> list[str]:
    """A안 버전별 방법 이름 (설정에 없으면 기본 learned_a0 ~ learned_a3)."""
    return list(config.get("chunking", {}).get("learned_variants", DEFAULT_LEARNED_VARIANTS))


def available_chunk_methods(config: dict[str, Any]) -> list[str]:
    """이름으로 지정할 수 있는 모든 청킹 방법 (fixed → simple_rule → simple_rule_date → learned 순서)."""
    return fixed_chunk_methods(config) + [SIMPLE_RULE, SIMPLE_RULE_DATE] + learned_chunk_methods(config)


def _fixed_chunker(chunk_size: int) -> ChunkFn:
    def chunk_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from src.chunking.fixed_chunker import chunk_document

        chunks: list[dict[str, Any]] = []
        for rec in records:
            chunks.extend(chunk_document(
                document_text=rec["text"], document_id=rec["document_id"],
                patient_id=rec["patient_id"], chunk_size=chunk_size,
            ))
        return chunks

    return chunk_records


def _simple_rule_chunker(config: dict[str, Any]) -> ChunkFn:
    def chunk_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from src.chunking.simple_rule_chunker import chunk_all_documents
        from src.chunking.sentence_splitter import DEFAULT_BACKEND

        backend = config.get("chunking", {}).get("sentence_splitter", DEFAULT_BACKEND)
        return chunk_all_documents(records, backend)

    return chunk_records


def _date_rule_chunker(config: dict[str, Any]) -> ChunkFn:
    def chunk_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from src.chunking.date_rule_chunker import chunk_all_documents
        from src.chunking.sentence_splitter import DEFAULT_BACKEND

        backend = config.get("chunking", {}).get("sentence_splitter", DEFAULT_BACKEND)
        return chunk_all_documents(records, backend)

    return chunk_records


def _learned_chunker(method: str, config: dict[str, Any]) -> ChunkFn:
    def chunk_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from src.chunking.learned_chunker import chunk_all_documents

        # 체크포인트가 없으면 learned_chunker가 FileNotFoundError로 알려 준다
        return chunk_all_documents(records, method, config)

    return chunk_records


def get_chunker(chunk_method: str, config: dict[str, Any]) -> ChunkFn:
    """방법 이름 → records를 청크 목록으로 바꾸는 함수. 모르는 이름이면 ValueError."""
    if chunk_method not in available_chunk_methods(config):
        raise ValueError(
            f"설정에 없는 청킹 방법입니다: {chunk_method} "
            f"(가능: {', '.join(available_chunk_methods(config))})"
        )
    if chunk_method.startswith("fixed_"):
        return _fixed_chunker(int(chunk_method.removeprefix("fixed_")))
    if chunk_method == SIMPLE_RULE:
        return _simple_rule_chunker(config)
    if chunk_method == SIMPLE_RULE_DATE:
        return _date_rule_chunker(config)
    return _learned_chunker(chunk_method, config)
