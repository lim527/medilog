"""
답변(answer) 품질 평가 모듈.

generate_answer.py가 생성한 답변을 data/evaluation/의 정답(answer 필드)과 비교해서
정확도를 평가한다. 이 모듈만 정답 JSON과 정답 필드를 직접 읽는다 (CLAUDE.md 규칙).
"""

from __future__ import annotations

from typing import Any


def is_answer_correct(predicted_answer: str, gold_answer: str) -> bool:
    """생성된 답변이 정답과 일치하는지 판단.

    입력: predicted_answer (generate_answer 결과), gold_answer (평가 질문의 answer 필드)
    출력: 정답 여부 (True/False). 단순 문자열 일치가 아니라 정규화 후 비교하거나
          핵심 값(예: 용량 수치)만 추출해 비교하는 방식을 고려한다.
    """
    raise NotImplementedError  # TODO: normalize.py의 정규화 함수로 비교 전 정규화


def evaluate_answers(questions: list[dict[str, Any]], generated_answers: list[dict[str, Any]]) -> dict[str, Any]:
    """전체 질문셋에 대한 답변 정확도를 집계.

    입력:
        questions: data/evaluation/의 평가 질문 리스트 (정답 포함)
        generated_answers: generate_answer.generate_answer() 결과 리스트 (질문과 같은 순서)
    출력: {"accuracy": ..., "by_question_type": {...}} 형태의 집계 결과
    """
    raise NotImplementedError  # TODO: qid로 매칭 후 is_answer_correct 집계


def extract_answer_fields(answer_text: str) -> dict[str, Any]:
    """답변 문장에서 약물명/용량/횟수/날짜를 추출.

    입력: answer_text (generate_answer 결과 또는 gold answer 문자열)
    출력: {"drug": ..., "dose": ..., "freq": ..., "date": ...} 형태의 dict
          (추출 후 normalize.py의 normalize_dose_unit/normalize_frequency/normalize_date로
           정규화해야 비교가 가능함 - CLAUDE.md 규칙)
    """
    raise NotImplementedError  # TODO: 정규식/NER로 필드 추출 후 normalize.py 함수로 정규화


def is_mislink_error(predicted_answer: str, question: dict[str, Any], patient: dict[str, Any]) -> bool:
    """처방 오연결 오류(mislink_error) 판단: 정답과 값은 일부 맞지만 다른 약/다른 날짜의
    값을 답했는지 확인.

    입력:
        predicted_answer: generate_answer 결과 답변 문자열
        question: docs/schemas.md "평가 질문" 스키마 dict (answer, gold_rx_ids 포함)
        patient: data/gold/의 환자 dict (predicted_answer의 값이 어느 처방에서 나온
                 값인지 역추적하기 위해 사용)
    출력: predicted_answer가 오답이면서, 그 값이 question["gold_rx_ids"]가 아닌 다른
          처방(다른 약물 또는 다른 진료 날짜)의 약물/용량/횟수/날짜 값과 일치하면 True,
          그렇지 않은 오답(값 자체가 존재하지 않는 등)이면 False
          (extract_answer_fields로 추출 후 normalize.py 함수로 정규화한 뒤 비교할 것)
    """
    raise NotImplementedError  # TODO: extract_answer_fields + normalize.py 정규화 후 patient의 다른 처방들과 비교


def compute_mislink_error_rate(questions: list[dict[str, Any]], generated_answers: list[dict[str, Any]], patients_by_id: dict[str, dict[str, Any]]) -> float:
    """전체 질문셋에 대한 처방 오연결 오류율을 집계.

    입력:
        questions: 평가 질문 리스트
        generated_answers: generate_answer.generate_answer() 결과 리스트 (질문과 같은 순서)
        patients_by_id: {patient_id: 환자 dict} 매핑 (data/gold/ 전체)
    출력: is_mislink_error가 True인 질문의 비율 (0.0 ~ 1.0)
    """
    raise NotImplementedError  # TODO: qid로 매칭 후 is_mislink_error 호출해 비율 계산
