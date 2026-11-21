"""
검색(retrieval) 모듈.

embed_chunks.py가 만든 FAISS 인덱스를 사용해 질문(query)에 가장 관련된 청크를
Top-K개 찾는다. Top-K 후보는 configs/default.yaml의 retrieval.top_k_candidates (1/3/5).
"""

from __future__ import annotations

from typing import Any

import faiss
import numpy as np


def embed_query(query: str, model) -> np.ndarray:
    """질문 텍스트를 KURE-v1로 임베딩한다.

    입력: query (질문 문자열), model (임베딩 모델)
    출력: (1, embedding_dim) 형태의 float32 배열
    """
    embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return np.ascontiguousarray(embedding, dtype=np.float32)


def search_top_k(
    query_embedding: np.ndarray,
    index: Any,
    chunks: list[dict[str, Any]],
    top_k: int,
    patient_id: str,
    doc_format: str,
) -> list[dict[str, Any]]:
    """지정한 환자와 문서 형식에서 유사도가 높은 Top-K 청크를 검색한다.

    입력:
        query_embedding: (1, embedding_dim) 형태의 질문 임베딩
        index: FAISS 인덱스
        chunks: 인덱스와 같은 순서로 저장된 청크 정보
        top_k: 반환할 청크 수
        patient_id: 검색 대상 환자 ID
        doc_format: 검색 대상 문서 형식 (table 또는 narrative)

    출력:
        유사도 순으로 정렬된 청크 dict 리스트
        각 청크에는 score 필드를 추가한다.
    """
    # Top-K는 1 이상의 정수여야 한다.
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k는 1 이상의 정수여야 합니다.")

    # 지원하는 문서 형식인지 확인한다.
    if doc_format not in ("table", "narrative"):
        raise ValueError("doc_format은 table 또는 narrative여야 합니다.")

    # FAISS 인덱스와 청크 정보의 개수가 일치하는지 확인한다.
    if index.ntotal != len(chunks):
        raise ValueError("FAISS 인덱스와 청크 개수가 일치하지 않습니다.")

    # 질문 임베딩의 형태와 차원을 확인한다.
    if query_embedding.ndim != 2 or query_embedding.shape != (1, index.d):
        raise ValueError("질문 임베딩의 형태 또는 차원이 올바르지 않습니다.")

    # 질문 임베딩에 NaN이나 무한대가 포함되어 있는지 확인한다.
    if not np.isfinite(query_embedding).all():
        raise ValueError("질문 임베딩에 유효하지 않은 값이 포함되어 있습니다.")

    # 검색 대상 환자와 문서 형식에 해당하는 청크의 인덱스를 찾는다.
    selected_indices = []

    for i, chunk in enumerate(chunks):
        if (
            chunk["patient_id"] == patient_id
            and chunk["document_id"].endswith(f"-{doc_format}")
        ):
            selected_indices.append(i)

    # 조건에 맞는 청크가 없으면 빈 결과를 반환한다.
    if not selected_indices:
        return []
    
    # 선택된 청크에 대응하는 임베딩 벡터를 가져온다.
    selected_vectors = []

    for i in selected_indices:
        vector = index.reconstruct(i)
        selected_vectors.append(vector)

    # FAISS에서 사용할 수 있도록 float32 배열로 변환한다.
    selected_vectors = np.ascontiguousarray(
        selected_vectors,
        dtype=np.float32,
    )

    # 필터링된 벡터로 임시 FAISS 인덱스를 생성한다.
    filtered_index = faiss.IndexFlatIP(selected_vectors.shape[1])
    filtered_index.add(selected_vectors)

    # 검색할 청크 수가 실제 청크 개수를 초과하지 않도록 제한한다.
    k = min(top_k, len(selected_indices))

    # 질문 임베딩과 유사도가 높은 상위 K개 벡터를 검색한다.
    scores, indices = filtered_index.search(query_embedding, k)

    # 검색된 벡터의 위치를 원본 청크 인덱스로 변환한다.
    results = []

    for score, filtered_idx in zip(scores[0], indices[0]):
        original_idx = selected_indices[int(filtered_idx)]

        # 원본 청크 정보를 복사하고 유사도 점수를 추가한다.
        result = chunks[original_idx].copy()
        result["score"] = float(score)

        results.append(result)

    return results


def search(
    query: str,
    model,
    index: Any,
    chunks: list[dict[str, Any]],
    top_k: int,
    patient_id: str,
    doc_format: str,
) -> list[dict[str, Any]]:
    """질문 문자열을 임베딩하고 지정한 환자의 Top-K 청크를 검색한다.

    입력:
        query: 질문 문자열
        model: KURE-v1 임베딩 모델
        index: FAISS 인덱스
        chunks: 인덱스와 같은 순서로 저장된 청크 정보
        top_k: 반환할 청크 수
        patient_id: 검색 대상 환자 ID
        doc_format: 검색 대상 문서 형식 (table 또는 narrative)

    출력:
        유사도 순으로 정렬된 청크 dict 리스트
    """
    # 질문 문자열을 임베딩한다.
    query_embedding = embed_query(query, model)

    # 환자와 문서 형식에 맞는 Top-K 청크를 검색한다.
    results = search_top_k(
        query_embedding=query_embedding,
        index=index,
        chunks=chunks,
        top_k=top_k,
        patient_id=patient_id,
        doc_format=doc_format,
    )

    return results
