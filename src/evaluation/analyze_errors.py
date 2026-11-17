"""
오류 분석 모듈.

evaluate_retrieval.py / evaluate_answers.py의 결과 중 실패한 사례들을 모아서
어떤 question_type, chunk_method에서 주로 실패하는지 분석한다.
distractor_rx_ids(평가 질문의 오답 유도 처방)도 이 모듈에서만 참고한다 (CLAUDE.md 규칙).
"""

from __future__ import annotations

from typing import Any


def collect_failures(questions: list[dict[str, Any]], retrieval_results: list[dict[str, Any]], answer_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """검색/답변 평가에서 실패한 질문들을 모아서 상세 정보와 함께 정리.

    입력:
        questions: 평가 질문 리스트
        retrieval_results: evaluate_retrieval.py 단계의 질문별 결과 (recall 등)
        answer_results: evaluate_answers.py 단계의 질문별 결과 (correct 여부 등)
    출력: 실패한 질문들에 대한 {"qid", "question_type", "chunk_method", "reason"} dict 리스트
    """
    raise NotImplementedError  # TODO: 실패 조건(recall=0 또는 답변 불일치) 필터링


def summarize_by_category(failures: list[dict[str, Any]]) -> dict[str, Any]:
    """실패 사례를 question_type/chunk_method 기준으로 집계.

    입력: collect_failures() 결과
    출력: {"by_question_type": {...}, "by_chunk_method": {...}} 형태의 집계 결과
    """
    raise NotImplementedError  # TODO: Counter 등으로 카테고리별 집계


def check_distractor_confusion(failures: list[dict[str, Any]], questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """distractor_rx_ids(오답 유도 처방)가 실제로 혼동을 일으켰는지 분석.

    입력: failures (실패 사례), questions (distractor_rx_ids 포함한 평가 질문)
    출력: 모델/검색이 distractor로 혼동된 것으로 보이는 사례 리스트
    """
    raise NotImplementedError  # TODO: 검색된 청크/답변이 distractor_rx_ids와 연관되는지 확인
