"""실제 MediLog FAISS 인덱스 검색 테스트."""

import pytest

faiss = pytest.importorskip("faiss")
SentenceTransformer = pytest.importorskip(
    "sentence_transformers"
).SentenceTransformer

from src.retrieval.build_indexes import load_config, get_index_root
from src.evaluation.run_evaluation import load_search_index
from src.retrieval.search import search


# 프로젝트 공통 설정을 불러온다.
CONFIG = load_config()

# 테스트에 사용할 청킹 방법
CHUNK_METHOD = "fixed_256"

# 확장 실험 인덱스가 저장된 경로
INDEX_DIR = get_index_root(CONFIG) / CHUNK_METHOD / "all"

# 필요한 인덱스 파일이 없으면 실제 검색 테스트를 건너뛴다.
pytestmark = pytest.mark.skipif(
    not (
        (INDEX_DIR / "index.faiss").is_file()
        and (INDEX_DIR / "chunks.json").is_file()
        and (INDEX_DIR / "metadata.json").is_file()
    ),
    reason="확장 실험 FAISS 인덱스 파일이 없어 테스트를 건너뜁니다.",
)


def test_load_real_faiss_index():
    """저장된 FAISS 인덱스와 청크 데이터를 정상적으로 불러오는지 확인한다."""

    # 확장 실험 인덱스와 청크 정보를 불러온다.
    # 현재 데이터셋과 인덱스의 일치 여부도 검증한다.
    index, chunks = load_search_index(CHUNK_METHOD)

    # 인덱스 벡터 개수와 청크 개수가 일치해야 한다.
    assert index.ntotal == len(chunks)

    # 임베딩 차원이 유효해야 한다.
    assert index.d > 0

    # 청크 데이터가 비어 있지 않아야 한다.
    assert len(chunks) > 0


def test_real_kure_search():
    """실제 KURE-v1 모델과 FAISS 인덱스로 검색이 실행되는지 확인한다."""

    # 확장 실험 인덱스와 청크 정보를 불러온다.
    index, chunks = load_search_index(CHUNK_METHOD)

    # 공통 설정에 정의된 임베딩 모델을 불러온다.
    model = SentenceTransformer(
        CONFIG["retrieval"]["embedding_model"]
    )

    # 검색 모델과 인덱스의 임베딩 차원이 일치해야 한다.
    assert index.d == model.get_embedding_dimension()

    # 테스트에 사용할 검색 조건
    patient_id = "P001"
    doc_format = "table"
    top_k = 3

    # 검색 대상 환자의 해당 문서 형식에 속하는 청크를 확인한다.
    eligible_chunks = [
        chunk
        for chunk in chunks
        if chunk["patient_id"] == patient_id
        and chunk["document_id"].endswith(f"-{doc_format}")
    ]

    assert len(eligible_chunks) > 0

    # P001 환자의 table 문서에서 검색
    results = search(
        query="이 약은 하루에 몇 번 복용해야 하나요?",
        model=model,
        index=index,
        chunks=chunks,
        top_k=top_k,
        patient_id=patient_id,
        doc_format=doc_format,
    )

    # 검색 가능한 청크 수와 top-k에 맞는 결과가 반환되어야 한다.
    assert len(results) == min(top_k, len(eligible_chunks))

    # 검색 대상에 포함되는 청크 ID를 확인한다.
    eligible_chunk_ids = {
        chunk["chunk_id"] for chunk in eligible_chunks
    }

    # 모든 결과가 지정한 환자의 문서 형식에 속해야 한다.
    for result in results:
        assert result["patient_id"] == patient_id
        assert result["document_id"].endswith(f"-{doc_format}")
        assert result["chunk_id"] in eligible_chunk_ids
        assert "score" in result

    # 유사도가 높은 순서대로 정렬되어야 한다.
    scores = [result["score"] for result in results]
    assert scores == sorted(scores, reverse=True)

    # 실제 검색 결과 출력
    for rank, result in enumerate(results, start=1):
        print(f"\n[{rank}위] 청크 ID: {result['chunk_id']}")
        print(f"유사도: {result['score']:.4f}")
        print(f"내용: {result['text'][:200]}")
