"""
Simple Rule 청킹 (R0): 처방 1건(약물명+용량+횟수+날짜)을 하나의 청크로 묶는
가장 기본적인 규칙 기반 방법.

B안의 R1/R2/R3(rule_chunker.py)보다 단순한 버전으로, 처방 간 연결(과거-현재 연결 등)은
하지 않고 "처방 하나 = 청크 하나"만 보장한다. 규칙 기반 비교의 기준점(R0) 역할을 한다.
"""

from __future__ import annotations

from typing import Any


def chunk_document(document_text: str, document_id: str, patient_id: str, offsets: dict[str, Any]) -> list[dict[str, Any]]:
    """처방(rx_id) 단위로 청크를 생성 (R0: 약물+용량+횟수+날짜를 한 청크에 유지).

    입력:
        document_text: 원본 문서 전체 텍스트
        document_id, patient_id: 식별자
        offsets: {rx_id: {"start", "end"}} 형태의 처방 구간 (형식 미정. 정답 위치 data/gold/record_spans.jsonl은 청킹 코드에서 읽으면 안 됨)
    출력:
        docs/schemas.md "청크" 스키마를 따르는 dict 리스트
        (chunk_method는 "simple_rule" 로 기록, 청크 1개 = 처방 1건)
    """
    raise NotImplementedError  # TODO: offsets의 각 rx_id 구간을 그대로 청크로 변환
