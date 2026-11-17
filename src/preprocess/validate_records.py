"""
생성된 가상 환자 데이터(data/gold/, data/synthetic/)의 무결성을 검증하는 모듈.

예: previous_rx_id가 실제로 존재하는 rx_id를 가리키는지, status가 4종류
(신규/유지/용량변경/중단) 중 하나인지, 렌더링된 문서의 오프셋이 실제 텍스트와
일치하는지 등을 점검한다. 데이터 생성 파이프라인 마지막 단계에서 실행한다.
"""

from __future__ import annotations

from typing import Any


def validate_patient_schema(patient: dict[str, Any]) -> list[str]:
    """정답 JSON 스키마(docs/schemas.md)를 따르는지 검증.

    입력: 환자 dict (patient_id, visits 포함)
    출력: 발견된 오류 메시지 리스트 (문제 없으면 빈 리스트)
    """
    raise NotImplementedError  # TODO: 필수 필드 존재 여부, status 값 범위 등 체크


def validate_prescription_links(patient: dict[str, Any]) -> list[str]:
    """처방 간 연결 관계(previous_rx_id)가 올바른지 검증.

    입력: 환자 dict
    출력: 오류 메시지 리스트
        - previous_rx_id가 실제 존재하는 rx_id를 가리키는지
        - status='신규'인데 previous_rx_id가 있으면 오류
        - status='유지'/'용량변경'/'중단'인데 previous_rx_id가 없으면 오류
    """
    raise NotImplementedError  # TODO: rx_id 집합을 만들고 참조 유효성 검사


def validate_document_offsets(document_text: str, offsets: dict[str, Any]) -> list[str]:
    """render_records.py가 만든 오프셋이 실제 문서 텍스트와 일치하는지 검증.

    입력:
        document_text: 렌더링된 문서 전체 텍스트
        offsets: {rx_id: {"start": int, "end": int}} 형태의 매핑
    출력: 오류 메시지 리스트 (예: "start/end가 문서 범위를 벗어남")
    """
    raise NotImplementedError  # TODO: document_text[start:end]가 기대값과 일치하는지 확인


def validate_all(gold_dir: str, synthetic_dir: str) -> dict[str, list[str]]:
    """data/gold/, data/synthetic/ 전체에 대해 위 검증 함수들을 일괄 실행.

    입력: gold_dir, synthetic_dir 경로 (configs/default.yaml 참조)
    출력: {patient_id: [오류 메시지, ...]} 형태의 dict (오류 없는 환자는 포함 안 함)
    """
    raise NotImplementedError  # TODO: 파일 목록 순회 + 위 검증 함수 호출 + 결과 집계
