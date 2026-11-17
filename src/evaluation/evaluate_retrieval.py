"""
검색(retrieval) 성능 평가 모듈.

data/evaluation/의 평가 질문(gold_rx_ids, gold_evidence_spans)을 정답으로 사용해서,
search.py가 찾은 Top-K 청크가 정답 근거를 포함하는지 평가한다.
이 모듈만 정답 JSON(data/gold/)과 정답 필드를 직접 읽는다 (CLAUDE.md 규칙).
"""

from __future__ import annotations

from typing import Any


def is_chunk_relevant(chunk: dict[str, Any], gold_rx_ids: list[str], gold_evidence_spans: list[dict[str, int]]) -> bool:
    """청크가 정답 근거를 포함하는지 판단.

    입력:
        chunk: docs/schemas.md "청크" 스키마 dict
        gold_rx_ids: 평가 질문의 정답 처방 id 목록
        gold_evidence_spans: 평가 질문의 정답 근거 글자 구간 목록
    출력: 정답 근거를 포함하면 True, 아니면 False
    """
    raise NotImplementedError  # TODO: chunk의 source_spans와 gold_evidence_spans가 겹치는지 확인


def compute_recall_at_k(retrieved_chunks: list[dict[str, Any]], question: dict[str, Any], k: int) -> float:
    """Top-K 검색 결과에 대한 Recall@K를 계산.

    입력:
        retrieved_chunks: search.search()가 반환한 청크 리스트 (유사도 순)
        question: docs/schemas.md "평가 질문" 스키마 dict
        k: 평가할 Top-K 값 (configs/default.yaml의 top_k_candidates 중 하나)
    출력: Recall@K 값 (0.0 ~ 1.0)
    """
    raise NotImplementedError  # TODO: retrieved_chunks[:k] 중 is_chunk_relevant True가 있는지 확인


def evaluate_retrieval(questions: list[dict[str, Any]], search_fn, top_k_candidates: list[int]) -> dict[str, Any]:
    """전체 평가 질문셋에 대해 청킹/검색 방법의 Recall@K를 집계.

    입력:
        questions: data/evaluation/의 평가 질문 리스트
        search_fn: 질문을 받아 Top-K 청크를 반환하는 함수 (search.search를 래핑)
        top_k_candidates: 평가할 Top-K 값 목록
    출력: {chunk_method: {k: recall_at_k, ...}, ...} 형태의 집계 결과
    """
    raise NotImplementedError  # TODO: questions 순회하며 compute_recall_at_k 호출 후 평균 집계


def compute_relation_completeness(retrieved_chunks: list[dict[str, Any]], question: dict[str, Any]) -> bool:
    """관계 완전성(relation_completeness): 정답 근거가 검색 결과에 '전부' 포함되는지 판단.

    입력:
        retrieved_chunks: search.search()가 반환한 청크 리스트 (선택된 Top-K)
        question: docs/schemas.md "평가 질문" 스키마 dict (gold_evidence_spans 포함)
    출력: question["gold_evidence_spans"]의 모든 구간이 retrieved_chunks 중 하나 이상의
          source_spans 안에 포함되면 True, 하나라도 빠지면 False
          (is_chunk_relevant처럼 "일부 포함"이 아니라 "전부 포함"을 요구하는 점이 다름)
    """
    raise NotImplementedError  # TODO: gold_evidence_spans 각각이 어느 chunk의 source_spans에 들어가는지 확인


def compute_distractor_contamination(retrieved_chunks: list[dict[str, Any]], question: dict[str, Any]) -> bool:
    """혼입률(distractor_contamination) 계산을 위한 질문 단위 판정.

    입력:
        retrieved_chunks: search.search()가 반환한 청크 리스트 (선택된 Top-K)
        question: docs/schemas.md "평가 질문" 스키마 dict (distractor_rx_ids 포함)
    출력: retrieved_chunks 중 question["distractor_rx_ids"]에 해당하는 처방의 근거를
          포함한 청크가 하나라도 있으면 True, 없으면 False
          (evaluate_retrieval에서 전체 질문 중 True 비율을 집계해 혼입률로 사용)
    """
    raise NotImplementedError  # TODO: distractor_rx_ids와 연관된 chunk.metadata/source_spans 매칭 확인


def compute_retrieved_context_token_count(retrieved_chunks: list[dict[str, Any]]) -> int:
    """검색 컨텍스트 토큰 수: 선택된 Top-K 청크 전체를 합친 토큰 수.

    입력: retrieved_chunks (search.search()가 반환한 청크 리스트)
    출력: 각 청크의 token_count 합계 (int). LLM에 전달되는 컨텍스트 길이를 비교하는 데 사용
          (generate_answer.build_prompt에 들어가는 실제 길이와 비례)
    """
    raise NotImplementedError  # TODO: sum(chunk["token_count"] for chunk in retrieved_chunks)
