"""
가상 환자 정답 JSON(data/gold/)을 실제 진료 기록처럼 읽히는 자연어 문서로 변환하는 모듈.

generate_patients.py가 만든 구조화된 데이터(dict)를 사람이 읽는 형태의 텍스트
(예: "2026-09-03 내과 진료. 고혈압 진단. 암로디핀 5mg 1일 1회 아침 식후 30일분 처방.")
로 렌더링해서 data/synthetic/에 저장한다. 이 텍스트가 청킹 실험의 원본 문서가 된다.

주의: 렌더링 과정에서 정답 JSON의 각 필드가 문서 내 어느 글자 위치(character offset)에
들어가는지 기록해야 한다 (gold_evidence_spans, source_spans 계산에 필요).
"""

from __future__ import annotations

from typing import Any


def render_visit(visit: dict[str, Any]) -> str:
    """방문(visit) 하나를 자연어 문단으로 렌더링.

    입력: docs/schemas.md의 visit dict (date, department, diagnoses, prescriptions, note 포함)
    출력: 해당 방문을 서술하는 자연어 문단 (문자열)
    """
    raise NotImplementedError  # TODO: 템플릿 문장으로 조합 (날짜/진단/처방 정보 포함)


def render_patient_document(patient: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """환자 한 명의 전체 방문 기록을 하나의 문서(텍스트)로 렌더링.

    입력: generate_patients.generate_patient()가 만든 환자 dict
    출력: (문서 전체 텍스트, 오프셋 매핑 정보)
        오프셋 매핑 정보 예: {"P001-V1-R1": {"start": 120, "end": 145}, ...}
        각 처방(rx_id)이 문서 내 어느 글자 구간에 있는지 기록 (평가용 span 계산에 사용)
    """
    raise NotImplementedError  # TODO: render_visit()을 이어붙이며 각 구간의 start/end 추적


def save_document(patient_id: str, document_id: str, text: str, offsets: dict[str, Any], out_dir: str) -> None:
    """렌더링된 문서와 오프셋 매핑을 data/synthetic/에 저장.

    입력:
        patient_id, document_id: 식별자
        text: 문서 전체 텍스트
        offsets: render_patient_document()가 반환한 오프셋 매핑
        out_dir: 저장 경로 (configs/default.yaml의 paths.synthetic_dir)
    출력: 없음 (파일로 저장)
    """
    raise NotImplementedError  # TODO: {document_id}.txt + {document_id}.offsets.json 저장
