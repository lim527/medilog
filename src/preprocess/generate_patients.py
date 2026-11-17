"""
가상 환자 + 진료 기록 데이터 생성 모듈.

실제 환자 정보를 쓰지 않고, Python으로 가상의 환자/방문/처방 데이터를 만든다.
출력은 docs/schemas.md의 "가상 환자 정답 JSON" 스키마를 따르며 data/gold/에 저장된다.

시드는 configs/default.yaml의 seed(42)를 사용해서 재현 가능하게 생성한다.
"""

from __future__ import annotations

from typing import Any


def generate_patient(patient_id: str, seed: int) -> dict[str, Any]:
    """한 명의 가상 환자 + 전체 방문 기록을 생성.

    입력:
        patient_id: 환자 id (예: "P001")
        seed: 난수 시드 (configs/default.yaml의 seed 사용)
    출력:
        docs/schemas.md의 "가상 환자 정답 JSON" 스키마를 따르는 dict
        (patient_id, visits 리스트를 포함)
    """
    raise NotImplementedError  # TODO: 진단/처방 템플릿 기반으로 방문 이력을 랜덤 생성


def generate_visit(visit_id: str, date: str, previous_prescriptions: list[dict] | None) -> dict[str, Any]:
    """한 번의 방문(진료) 기록을 생성.

    입력:
        visit_id: 방문 id (예: "P001-V2")
        date: 방문 날짜 ("YYYY-MM-DD")
        previous_prescriptions: 직전 방문의 처방 목록 (status: 유지/용량변경/중단 판단에 사용,
            없으면 None -> 모두 '신규'로 생성)
    출력:
        docs/schemas.md의 visit 스키마를 따르는 dict
        (visit_id, date, department, diagnoses, prescriptions, note)
    """
    raise NotImplementedError  # TODO: previous_prescriptions를 참고해 status/previous_rx_id 결정


def generate_patient_cohort(num_patients: int, seed: int) -> list[dict[str, Any]]:
    """지정한 수만큼 가상 환자 전체를 생성.

    입력:
        num_patients: 생성할 환자 수
        seed: 난수 시드
    출력:
        generate_patient() 결과를 모은 리스트 (환자 수만큼)
    """
    raise NotImplementedError  # TODO: patient_id를 P001, P002, ... 로 부여하며 반복 생성
