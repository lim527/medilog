"""실제 MediLog FAISS 인덱스 검색 테스트."""

import json
from pathlib import Path

import pytest

faiss = pytest.importorskip("faiss")
SentenceTransformer = pytest.importorskip(
    "sentence_transformers"
).SentenceTransformer

from src.retrieval.search import search


# 실제 인덱스 파일이 저장된 경로
INDEX_DIR = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "indexes"
    / "fixed_256"
    / "all"
)

# 필요한 인덱스 파일이 없으면 실제 검색 테스트를 건너뛴다.
pytestmark = pytest.mark.skipif(
    not (
        (INDEX_DIR / "index.faiss").is_file()
        and (INDEX_DIR / "chunks.json").is_file()
    ),
    reason="실제 FAISS 인덱스 파일이 없어 테스트를 건너뜁니다.",
)


def test_load_real_faiss_index():
    """저장된 FAISS 인덱스와 청크 데이터를 정상적으로 불러오는지 확인한다."""

    # 프로젝트 루트 디렉터리
    project_root = Path(__file__).resolve().parents[1]

    # fixed_256의 전체 문서 인덱스 경로
    index_dir = project_root / "results" / "indexes" / "fixed_256" / "all"

    # FAISS 인덱스 로드
    index = faiss.read_index(str(index_dir / "index.faiss"))

    # 청크 정보 로드
    with open(index_dir / "chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # 인덱스 벡터 개수와 청크 개수가 일치해야 한다.
    assert index.ntotal == len(chunks)

    # KURE-v1 임베딩 차원은 1024이다.
    assert index.d == 1024

    # 청크 데이터가 비어 있지 않아야 한다.
    assert len(chunks) > 0


def test_real_kure_search():
    """실제 KURE-v1 모델과 FAISS 인덱스로 검색이 실행되는지 확인한다."""

    # 프로젝트 루트 및 인덱스 경로
    project_root = Path(__file__).resolve().parents[1]
    index_dir = project_root / "results" / "indexes" / "fixed_256" / "all"

    # 저장된 FAISS 인덱스와 청크 정보 로드
    index = faiss.read_index(str(index_dir / "index.faiss"))

    with open(index_dir / "chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # 실제 KURE-v1 모델 로드
    model = SentenceTransformer("nlpai-lab/KURE-v1")

    # P001 환자의 table 문서에서 검색
    results = search(
        query="이 약은 하루에 몇 번 복용해야 하나요?",
        model=model,
        index=index,
        chunks=chunks,
        top_k=3,
        patient_id="P001",
        doc_format="table",
    )

    # 검색 결과 확인
    assert len(results) > 0
    assert len(results) <= 3

    # 모든 결과가 P001 환자의 table 문서에 속해야 한다.
    for result in results:
        assert result["patient_id"] == "P001"
        assert result["document_id"].endswith("-table")
        assert "score" in result

    # 유사도가 높은 순서대로 정렬되어야 한다.
    scores = [result["score"] for result in results]
    assert scores == sorted(scores, reverse=True)

    # 실제 검색 결과 출력
    for rank, result in enumerate(results, start=1):
        print(f"\n[{rank}위] 청크 ID: {result['chunk_id']}")
        print(f"유사도: {result['score']:.4f}")
        print(f"내용: {result['text'][:200]}")