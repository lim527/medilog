"""
평가용 질문(data/evaluation/) 생성 모듈.

가상 환자 정답 JSON(data/gold/)을 바탕으로, docs/schemas.md의 "평가 질문" 스키마에
맞는 질문들을 생성한다. 질문 말투는 AI-Hub 71762 데이터를 참고한다(convert_aihub.py로
변환된 질문 말투 샘플을 참고 자료로만 사용, 그대로 복사하지 않음).

question_type 예시: current_dose(현재 용량), dose_history(용량 변경 이력),
drug_change(약물 변경 여부) 등.
"""

from __future__ import annotations

from typing import Any


def generate_question_for_visit(patient: dict[str, Any], visit_index: int, question_type: str) -> dict[str, Any]:
    """특정 환자의 특정 방문 시점을 기준으로 질문 하나를 생성.

    입력:
        patient: 환자 dict (data/gold/ 스키마)
        visit_index: 몇 번째 방문을 기준으로 질문을 만들지
        question_type: 질문 종류 (예: "current_dose")
    출력:
        docs/schemas.md의 "평가 질문" 스키마를 따르는 dict
        (qid, patient_id, question, question_type, answer, gold_rx_ids,
         gold_evidence_spans, distractor_rx_ids)
    """
    raise NotImplementedError  # TODO: question_type별 질문 템플릿 + 정답 처방 추적


def generate_questions_for_patient(patient: dict[str, Any], question_types: list[str]) -> list[dict[str, Any]]:
    """환자 한 명에 대해 여러 종류의 질문을 생성.

    입력: patient dict, question_types (생성할 질문 유형 목록)
    출력: generate_question_for_visit() 결과 리스트
    """
    raise NotImplementedError  # TODO: 방문/약물 조합을 순회하며 질문 생성


def save_questions(questions: list[dict[str, Any]], out_path: str) -> None:
    """생성된 질문 목록을 data/evaluation/에 JSON으로 저장.

    입력: questions 리스트, out_path (저장 경로)
    출력: 없음 (파일로 저장)
    """
    raise NotImplementedError  # TODO: json.dump (ensure_ascii=False)
