"""
검색(retrieval) 모듈.

embed_chunks.py가 만든 FAISS 인덱스를 사용해 질문(query)에 가장 관련된 청크를
Top-K개 찾는다. Top-K 후보는 configs/default.yaml의 retrieval.top_k_candidates (1/3/5).
"""

from __future__ import annotations

from typing import Any


def embed_query(query: str, model) -> Any:
    """질문 텍스트를 임베딩.

    입력: query (질문 문자열), model (embed_chunks.load_embedding_model 결과)
    출력: 임베딩 벡터 (numpy 배열)
    """
    raise NotImplementedError  # TODO: model.encode(query)


def search_top_k(query_embedding: Any, index: Any, chunks: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """질문 임베딩으로 인덱스에서 Top-K 청크를 검색.

    입력:
        query_embedding: embed_query 결과
        index: embed_chunks.build_faiss_index 결과
        chunks: 인덱스와 같은 순서로 저장된 청크 메타데이터 리스트
        top_k: 반환할 청크 수 (configs/default.yaml의 top_k_candidates 중 하나)
    출력: 유사도 순으로 정렬된 청크 dict 리스트 (각 청크에 "score" 필드 추가)
    """
    raise NotImplementedError  # TODO: index.search() 호출 후 chunks에서 해당 항목 조회


def search(query: str, model, index: Any, chunks: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """질문 문자열로부터 바로 Top-K 청크를 검색하는 통합 함수.

    입력: query, model, index, chunks, top_k
    출력: search_top_k와 동일한 형태의 결과
    """
    raise NotImplementedError  # TODO: embed_query -> search_top_k 순서로 호출
