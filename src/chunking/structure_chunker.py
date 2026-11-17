"""
Structure-aware 청킹: 문서의 구조(방문 단위, 문단 경계 등)를 기준으로 분할하는 방법.

Fixed-size보다는 낫지만, 약물명-용량-날짜 관계를 명시적으로 묶지는 않는
중간 비교 기준(baseline)이다. 방문(visit) 단위 또는 문단 단위로 자르고,
chunk_size를 넘으면 그 안에서 다시 분할한다.
"""

from __future__ import annotations

from typing import Any


def split_by_structure(document_text: str) -> list[tuple[int, int]]:
    """문서를 구조적 단위(방문/문단)로 나눈 구간 목록을 반환.

    입력: 원본 문서 전체 텍스트 (render_records.py가 생성한 방문 단위 문단으로 구성됨)
    출력: [(start, end), ...] 형태의 구간 리스트 (문자 오프셋 기준)
    """
    raise NotImplementedError  # TODO: 방문 구분자(빈 줄 등) 기준으로 문단 분리


def chunk_document(document_text: str, document_id: str, patient_id: str, chunk_size: int) -> list[dict[str, Any]]:
    """구조 단위로 나눈 뒤, 각 단위가 chunk_size를 넘으면 추가로 분할.

    입력:
        document_text, document_id, patient_id: fixed_chunker.chunk_document와 동일
        chunk_size: 구조 단위가 넘지 말아야 할 최대 토큰 수
    출력:
        docs/schemas.md "청크" 스키마를 따르는 dict 리스트
        (chunk_method는 "structure_aware" 로 기록)
    """
    raise NotImplementedError  # TODO: split_by_structure() 결과를 chunk_size로 재분할
