"""검색 모듈 테스트."""

import faiss
import numpy as np
import pytest

from src.retrieval.search import search, search_top_k


def test_search_filters_patient_and_doc_format():
    """지정한 환자와 문서 형식의 청크만 검색되는지 확인한다."""

    # 테스트용 임베딩 벡터
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.8, 0.2],
        ],
        dtype=np.float32,
    )

    # FAISS 인덱스 생성
    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    # 테스트용 청크
    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
        {
            "chunk_id": "chunk_2",
            "patient_id": "P002",
            "document_id": "P002-table",
        },
        {
            "chunk_id": "chunk_3",
            "patient_id": "P001",
            "document_id": "P001-narrative",
        },
    ]

    # 질문 임베딩
    query_embedding = np.array([[1.0, 0.0]], dtype=np.float32)

    # P001 환자의 table 청크만 검색
    results = search_top_k(
        query_embedding=query_embedding,
        index=index,
        chunks=chunks,
        top_k=3,
        patient_id="P001",
        doc_format="table",
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk_1"
    assert results[0]["patient_id"] == "P001"
    assert "score" in results[0]


def test_search_returns_top_k_in_score_order():
    """검색 결과가 유사도 높은 순서대로 Top-K개 반환되는지 확인한다."""

    # 정규화된 테스트용 벡터
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.6, 0.8],
        ],
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
        {
            "chunk_id": "chunk_2",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
        {
            "chunk_id": "chunk_3",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
    ]

    query_embedding = np.array([[1.0, 0.0]], dtype=np.float32)

    results = search_top_k(
        query_embedding=query_embedding,
        index=index,
        chunks=chunks,
        top_k=2,
        patient_id="P001",
        doc_format="table",
    )

    # 정확히 2개의 청크가 반환되어야 한다.
    assert len(results) == 2

    # 유사도가 높은 순서대로 반환되어야 한다.
    assert results[0]["chunk_id"] == "chunk_1"
    assert results[1]["chunk_id"] == "chunk_3"

    # 첫 번째 결과의 유사도가 두 번째보다 높아야 한다.
    assert results[0]["score"] > results[1]["score"]


def test_search_rejects_invalid_top_k():
    """top_k가 0 이하이면 ValueError가 발생하는지 확인한다."""

    vectors = np.array([[1.0, 0.0]], dtype=np.float32)

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
    ]

    query_embedding = np.array([[1.0, 0.0]], dtype=np.float32)

    # top_k=0이면 ValueError가 발생해야 한다.
    with pytest.raises(ValueError, match="top_k"):
        search_top_k(
            query_embedding=query_embedding,
            index=index,
            chunks=chunks,
            top_k=0,
            patient_id="P001",
            doc_format="table",
        )


def test_search_rejects_invalid_doc_format():
    """지원하지 않는 문서 형식이면 ValueError가 발생하는지 확인한다."""

    vectors = np.array([[1.0, 0.0]], dtype=np.float32)

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
    ]

    query_embedding = np.array([[1.0, 0.0]], dtype=np.float32)

    # 지원하지 않는 문서 형식을 입력하면 ValueError가 발생해야 한다.
    with pytest.raises(ValueError, match="doc_format"):
        search_top_k(
            query_embedding=query_embedding,
            index=index,
            chunks=chunks,
            top_k=1,
            patient_id="P001",
            doc_format="unknown",
        )


def test_search_rejects_index_chunk_count_mismatch():
    """FAISS 인덱스와 청크 개수가 다르면 ValueError가 발생하는지 확인한다."""

    # FAISS 인덱스에는 벡터 2개를 저장한다.
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    # 청크 정보는 1개만 준비한다.
    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
    ]

    query_embedding = np.array([[1.0, 0.0]], dtype=np.float32)

    # 인덱스 벡터 2개와 청크 1개가 일치하지 않으므로 오류가 발생해야 한다.
    with pytest.raises(ValueError, match="청크 개수"):
        search_top_k(
            query_embedding=query_embedding,
            index=index,
            chunks=chunks,
            top_k=1,
            patient_id="P001",
            doc_format="table",
        )


def test_search_rejects_embedding_dimension_mismatch():
    """질문 임베딩과 FAISS 인덱스의 차원이 다르면 오류가 발생하는지 확인한다."""

    # FAISS 인덱스는 2차원 벡터를 사용한다.
    vectors = np.array([[1.0, 0.0]], dtype=np.float32)

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
    ]

    # 질문 임베딩은 3차원으로 설정한다.
    query_embedding = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    # 질문 임베딩과 인덱스의 차원이 다르므로 오류가 발생해야 한다.
    with pytest.raises(ValueError, match="차원"):
        search_top_k(
            query_embedding=query_embedding,
            index=index,
            chunks=chunks,
            top_k=1,
            patient_id="P001",
            doc_format="table",
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_search_rejects_non_finite_embedding(invalid_value):
    """질문 임베딩에 NaN 또는 무한대가 포함되면 오류가 발생하는지 확인한다."""

    vectors = np.array([[1.0, 0.0]], dtype=np.float32)

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
    ]

    # 유효하지 않은 값을 포함한 질문 임베딩
    query_embedding = np.array(
        [[invalid_value, 0.0]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="유효하지 않은 값"):
        search_top_k(
            query_embedding=query_embedding,
            index=index,
            chunks=chunks,
            top_k=1,
            patient_id="P001",
            doc_format="table",
        )


def test_search_integrates_embedding_and_retrieval():
    """질문 임베딩부터 Top-K 검색까지 정상적으로 연결되는지 확인한다."""

    # 실제 KURE-v1 대신 사용할 가짜 임베딩 모델
    class FakeModel:
        def encode(
            self,
            sentences,
            convert_to_numpy,
            normalize_embeddings,
            show_progress_bar,
        ):
            assert sentences == ["복용 방법이 궁금합니다."]
            assert convert_to_numpy is True
            assert normalize_embeddings is True
            assert show_progress_bar is False

            return np.array([[1.0, 0.0]], dtype=np.float32)

    model = FakeModel()

    # 테스트용 FAISS 인덱스
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
        {
            "chunk_id": "chunk_2",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
    ]

    # 질문 문자열을 전달해 통합 검색 실행
    results = search(
        query="복용 방법이 궁금합니다.",
        model=model,
        index=index,
        chunks=chunks,
        top_k=1,
        patient_id="P001",
        doc_format="table",
    )

    # 질문과 가장 유사한 청크가 반환되는지 확인
    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk_1"
    assert results[0]["score"] == pytest.approx(1.0)


def test_search_returns_empty_when_patient_has_no_chunks():
    """해당 환자의 청크가 없으면 빈 리스트를 반환하는지 확인한다."""

    # 테스트용 벡터와 FAISS 인덱스 생성
    vectors = np.array(
        [[1.0, 0.0], [0.0, 1.0]],
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    # P001 환자의 청크만 존재
    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
        {
            "chunk_id": "chunk_2",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
    ]

    # 존재하지 않는 P999 환자로 검색
    query_embedding = np.array(
        [[1.0, 0.0]],
        dtype=np.float32,
    )

    results = search_top_k(
        query_embedding=query_embedding,
        index=index,
        chunks=chunks,
        top_k=3,
        patient_id="P999",
        doc_format="table",
    )

    assert results == []


def test_search_returns_available_chunks_when_k_is_larger():
    """K가 검색 대상 청크 수보다 크면 존재하는 청크만 반환한다."""

    # 테스트용 벡터 3개 생성
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.6, 0.8],
        ],
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    # P001 환자의 table 청크는 2개만 존재
    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
        {
            "chunk_id": "chunk_2",
            "patient_id": "P002",
            "document_id": "P002-table",
        },
        {
            "chunk_id": "chunk_3",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
    ]

    query_embedding = np.array(
        [[1.0, 0.0]],
        dtype=np.float32,
    )

    # 검색 대상은 2개지만 Top-5 요청
    results = search_top_k(
        query_embedding=query_embedding,
        index=index,
        chunks=chunks,
        top_k=5,
        patient_id="P001",
        doc_format="table",
    )

    # 실제 존재하는 청크 2개만 반환
    assert len(results) == 2

    # 다른 환자의 청크가 포함되지 않아야 한다.
    assert [result["chunk_id"] for result in results] == [
        "chunk_1",
        "chunk_3",
    ]

    # 유사도 내림차순 확인
    assert results[0]["score"] >= results[1]["score"]


def test_search_filters_narrative_and_patient():
    """narrative 검색에서 다른 환자와 table 청크가 제외되는지 확인한다."""

    vectors = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.8, 0.2],
            [0.7, 0.3],
        ],
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    chunks = [
        {
            "chunk_id": "chunk_1",
            "patient_id": "P001",
            "document_id": "P001-table",
        },
        {
            "chunk_id": "chunk_2",
            "patient_id": "P002",
            "document_id": "P002-narrative",
        },
        {
            "chunk_id": "chunk_3",
            "patient_id": "P001",
            "document_id": "P001-narrative",
        },
        {
            "chunk_id": "chunk_4",
            "patient_id": "P001",
            "document_id": "P001-visit02-narrative",
        },
    ]

    query_embedding = np.array([[1.0, 0.0]], dtype=np.float32)

    results = search_top_k(
        query_embedding=query_embedding,
        index=index,
        chunks=chunks,
        top_k=3,
        patient_id="P001",
        doc_format="narrative",
    )

    # P001 환자의 narrative 청크 2개만 반환되어야 한다.
    assert len(results) == 2

    assert [result["chunk_id"] for result in results] == [
        "chunk_3",
        "chunk_4",
    ]

    assert all(result["patient_id"] == "P001" for result in results)
    assert all(
        result["document_id"].endswith("-narrative")
        for result in results
    )
