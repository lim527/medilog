"""
답변 생성 모듈.

search.py가 찾은 Top-K 청크를 컨텍스트로 사용해 질문에 대한 답변을 생성하는
기본 RAG 파이프라인의 마지막 단계. LLM 호출 방식(API 또는 로컬 모델)은
이번 주 결정에 따라 추후 구현한다.
"""

from __future__ import annotations

from typing import Any


def build_prompt(question: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    """질문과 검색된 청크들로 LLM에 전달할 프롬프트를 구성.

    입력:
        question: 질문 문자열
        retrieved_chunks: search.search()가 반환한 청크 리스트
    출력: LLM에 전달할 프롬프트 문자열 (컨텍스트 + 질문 포함)
    """
    raise NotImplementedError  # TODO: 청크 text들을 나열한 뒤 질문을 덧붙이는 템플릿 구성


def generate_answer(question: str, retrieved_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """질문 + 검색된 청크로 최종 답변을 생성.

    입력: question, retrieved_chunks
    출력: {"question": ..., "answer": ..., "used_chunk_ids": [...]} 형태의 dict
    """
    raise NotImplementedError  # TODO: build_prompt -> LLM 호출 -> 답변 파싱
