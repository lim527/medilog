"""
B안 대비용, 일요일(2026-11-22) 결정 전까지 보류.
(팀은 A안(KLUE-RoBERTa 경계 분류, learned_chunker.py)을 2026-11-17 기준 잠정 방향으로
정했고, 일요일에 ambiguous 비율 등을 보고 B안과 최종 비교해 결정한다.)

규칙 기반 청킹 (B안): R1/R2/R3 규칙을 적용해 simple_rule_chunker(R0)보다
관계를 더 적극적으로 보존하는 방법.

- R1: 같은 처방의 약물명 + 속성(용량/횟수/타이밍/기간)을 하나의 청크로 묶는다.
- R2: 처방과 그 처방이 속한 진료 날짜를 같은 청크에 연결한다.
- R3: 같은 약물의 과거 처방 청크와 현재 처방 청크를 연결한다 (status가 유지/용량변경/중단일 때,
      previous_rx_id로 이어지는 처방들을 함께 묶거나 상호 참조시킨다).

주의: previous_rx_id는 정답 필드이므로, 이 모듈은 "같은 약물명" 같은 관찰 가능한 정보로
연결 여부를 판단해야 하며 정답 필드를 직접 사용하지 않는다 (CLAUDE.md 규칙).
"""

from __future__ import annotations

from typing import Any


def apply_r1_group_attributes(document_text: str, offsets: dict[str, Any]) -> list[dict[str, Any]]:
    """R1: 처방 1건의 약물명+속성을 하나의 청크로 묶는다 (simple_rule_chunker의 R0와 동일 출발점).

    입력: document_text, offsets ({rx_id: {"start", "end"}})
    출력: 처방 단위 청크 dict 리스트 (아직 chunk_id는 임시, R2/R3에서 재조정될 수 있음)
    """
    raise NotImplementedError  # TODO: R0와 동일하게 처방 단위로 묶기


def apply_r2_link_dates(chunks: list[dict[str, Any]], document_text: str) -> list[dict[str, Any]]:
    """R2: 각 처방 청크에 해당 진료 날짜 정보를 연결한다.

    입력: R1 결과 청크 리스트, document_text
    출력: 각 청크의 text/metadata.dates에 진료 날짜가 포함되도록 보강된 청크 리스트
          (날짜가 처방과 떨어져 있으면 source_spans에 날짜 구간을 추가)
    """
    raise NotImplementedError  # TODO: 처방 근처 날짜 패턴 탐색 + source_spans 확장


def apply_r3_link_history(chunks: list[dict[str, Any]], document_text: str) -> list[dict[str, Any]]:
    """R3: 같은 약물명을 가진 과거 처방 청크와 현재 처방 청크를 연결한다.

    입력: R2 결과 청크 리스트, document_text
    출력: 같은 약물의 과거/현재 청크가 연결된(혹은 병합된) 청크 리스트
          (연결 판단은 metadata.drugs의 약물명 일치로 수행, previous_rx_id는 사용하지 않음)
    """
    raise NotImplementedError  # TODO: 약물명 기준으로 그룹핑 후 같은 그룹 청크를 연결/병합


def chunk_document(document_text: str, document_id: str, patient_id: str, offsets: dict[str, Any]) -> list[dict[str, Any]]:
    """R1 -> R2 -> R3 규칙을 순서대로 적용하는 통합 함수.

    입력: simple_rule_chunker.chunk_document와 동일
    출력: docs/schemas.md "청크" 스키마를 따르는 dict 리스트
          (chunk_method는 "rule_based" 로 기록)
    """
    raise NotImplementedError  # TODO: apply_r1 -> apply_r2 -> apply_r3 순서로 호출
