"""
Fixed-size 청킹: 문서를 고정된 토큰 수 단위로 잘라내는 베이스라인 방법.

약물명/용량/날짜 같은 관계는 전혀 고려하지 않고, 단순히 chunk_size 토큰마다
자르는 비교 기준(baseline)이다. configs/default.yaml의 chunk_size_candidates
(64/128/256/512/1024) 각각에 대해 실행해서 비교한다.

출력은 docs/schemas.md의 "청크" 공통 스키마를 따른다.
"""

from __future__ import annotations

from typing import Any


def chunk_document(document_text: str, document_id: str, patient_id: str, chunk_size: int, overlap: int = 0) -> list[dict[str, Any]]:
    """문서를 고정 크기(chunk_size 토큰)로 분할.

    입력:
        document_text: 원본 문서 전체 텍스트
        document_id, patient_id: 식별자
        chunk_size: 청크당 토큰 수 (configs/default.yaml의 chunk_size_candidates 중 하나)
        overlap: 청크 간 겹치는 토큰 수 (기본 0)
    출력:
        docs/schemas.md "청크" 스키마를 따르는 dict 리스트
        (chunk_method는 "fixed_{chunk_size}" 형태로 기록)
    """
    raise NotImplementedError  # TODO: 토크나이저로 토큰화 후 chunk_size 단위로 슬라이딩


def chunk_all_documents(documents: dict[str, str], chunk_size: int) -> list[dict[str, Any]]:
    """여러 문서에 대해 chunk_document()를 반복 실행.

    입력: documents ({document_id: text} 매핑), chunk_size
    출력: 모든 문서의 청크를 합친 리스트
    """
    raise NotImplementedError  # TODO: documents 순회하며 chunk_document 호출 후 합치기
