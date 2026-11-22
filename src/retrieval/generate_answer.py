"""
답변 생성 모듈.

search.py가 찾은 Top-K 청크를 컨텍스트로 사용해 질문에 대한 답변을 생성하는
기본 RAG 파이프라인의 마지막 단계. LLM 호출 방식(API 또는 로컬 모델)은
이번 주 결정에 따라 추후 구현한다.
"""

from __future__ import annotations

from typing import Any, Callable


def build_prompt(question: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    """질문과 검색된 청크들로 LLM에 전달할 프롬프트를 구성한다.

    입력:
        question: 질문 문자열
        retrieved_chunks: search.search()가 반환한 청크 리스트
    출력:
        검색된 근거와 질문이 포함된 프롬프트 문자열
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("질문은 비어 있지 않은 문자열이어야 합니다.")

    # 검색된 근거가 없는 경우
    if not retrieved_chunks:
        context = "제공된 근거가 없습니다."
    else:
        context_parts = []

        for i, chunk in enumerate(retrieved_chunks, start=1):
            chunk_id = chunk["chunk_id"]
            chunk_text = chunk["text"]

            context_parts.append(
                f"[근거 {i}]\n"
                f"청크 ID: {chunk_id}\n"
                f"내용: {chunk_text}"
            )

        context = "\n\n".join(context_parts)

    prompt = (
        "당신은 환자의 진료 기록을 바탕으로 처방약 관련 질문에 "
        "답변하는 의료 정보 설명 도우미입니다.\n\n"
        "다음 규칙을 반드시 따르세요.\n"
        "1. 제공된 근거에 있는 정보만 사용하세요.\n"
        "2. 근거에 없는 내용을 추측하거나 만들어내지 마세요.\n"
        "3. 근거가 부족하면 확인할 수 없다고 답하세요.\n"
        "4. 복용량 변경, 복용 중단 등 의료적 판단이 필요한 경우 "
        "의료진에게 확인하도록 안내하세요.\n"
        "5. 환자가 이해하기 쉬운 한국어로 답변하세요.\n\n"
        f"[검색된 근거]\n{context}\n\n"
        f"[환자 질문]\n{question}\n\n"
        "[답변]\n"
    )

    return prompt


def build_evaluation_prompt(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> str:
    """자동 평가에 사용할 짧은 정답 형식의 프롬프트를 구성한다."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("질문은 비어 있지 않은 문자열이어야 합니다.")

    if not retrieved_chunks:
        context = "제공된 근거가 없습니다."
    else:
        context_parts = []

        for i, chunk in enumerate(retrieved_chunks, start=1):
            context_parts.append(
                f"[근거 {i}]\n"
                f"청크 ID: {chunk['chunk_id']}\n"
                f"내용: {chunk['text']}"
            )

        context = "\n\n".join(context_parts)

    prompt = (
        "당신은 진료 기록에 근거하여 질문에 답하는 시스템입니다.\n\n"
        "다음 규칙을 반드시 따르세요.\n"
        "1. 제공된 진료 기록에 있는 정보만 사용하세요.\n"
        "2. 질문에서 특정 방문 날짜나 시점을 지정하면 해당 시점의 기록을 기준으로 답하세요. "
        "시점이 지정되지 않은 현재 상태 질문은 가장 최근 방문 날짜를 기준으로 답하세요.\n"
        "3. 질문에서 요구하는 값이나 상태만 짧고 명확하게 답하세요.\n"
        "4. 현재 약을 복용 중인지 묻는 질문에는 '네', '아니요' 대신 "
        "'복용 중' 또는 '중단'으로 답하세요.\n"
        "5. 의료진 상담 안내, 주의사항, 부연 설명은 추가하지 마세요.\n"
        "6. 과거 값과 현재 값을 함께 나열하지 마세요. "
        "질문에서 요구하는 시점의 값만 답하세요.\n"
        "7. 근거가 부족하거나 판단할 수 없으면 "
        "'확인할 수 없습니다'라고 답하세요.\n"
        "8. 한국어로 답하세요.\n\n"
        f"[검색된 근거]\n{context}\n\n"
        f"[질문]\n{question}\n\n"
        "[답변]\n"
    )

    return prompt


def generate_answer(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    llm_fn: Callable[[str], str],
    mode: str = "patient",
) -> dict[str, Any]:
    """검색된 근거를 바탕으로 LLM 답변을 생성한다.

    입력:
        question: 환자 질문
        retrieved_chunks: 검색된 청크 리스트
        llm_fn: 프롬프트를 받아 답변 문자열을 반환하는 함수
        mode: "patient"(환자용) 또는 "evaluation"(평가용)

    출력:
        question, answer, used_chunk_ids를 포함한 dict
    """
    # 지원하는 답변 생성 모드인지 확인한다.
    if mode not in ("patient", "evaluation"):
        raise ValueError("mode는 'patient' 또는 'evaluation'이어야 합니다.")

    # 모드에 따라 사용할 프롬프트를 선택한다.
    if mode == "evaluation":
        prompt = build_evaluation_prompt(question, retrieved_chunks)
    else:
        prompt = build_prompt(question, retrieved_chunks)

    # 검색된 근거가 없으면 LLM을 호출하지 않는다.
    if not retrieved_chunks:
        if mode == "evaluation":
            answer = "확인할 수 없습니다"
        else:
            answer = (
                "제공된 진료 기록에서 관련 근거를 찾지 못했습니다. "
                "의료진에게 확인해 주세요."
            )

        return {
            "question": question,
            "answer": answer,
            "used_chunk_ids": [],
        }

    # 전달받은 LLM 함수를 호출한다.
    answer = llm_fn(prompt)

    # LLM 응답이 올바른 문자열인지 확인한다.
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("LLM이 유효한 답변 문자열을 반환하지 않았습니다.")

    return {
        "question": question,
        "answer": answer.strip(),
        "used_chunk_ids": [
            chunk["chunk_id"] for chunk in retrieved_chunks
        ],
    }
