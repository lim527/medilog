"""실제 Fixed-size 청크의 임베딩 테스트."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np

from src.chunking.fixed_chunker import chunk_document
from src.retrieval.build_indexes import load_config, load_records
from src.retrieval.embed_chunks import (
    load_embedding_model,
    embed_chunks,
    build_faiss_index,
    save_index,
)


def main(output_dir):
    # 프로젝트 공통 설정을 불러온다.
    config = load_config()

    project_root = Path(__file__).resolve().parents[1]
    records_path = project_root / config["paths"]["records"]

    # 실제 문서 데이터에서 첫 번째 문서를 불러온다.
    records = load_records(records_path)

    assert len(records) > 0

    record = records[0]

    # 첫 번째 문서를 256토큰 기준으로 청킹한다.
    chunks = chunk_document(
        document_text=record["text"],
        document_id=record["document_id"],
        patient_id=record["patient_id"],
        chunk_size=256,
    )

    assert len(chunks) > 0

    print("문서 ID:", record["document_id"])
    print("생성된 청크 개수:", len(chunks))

    # 공통 설정에 정의된 임베딩 모델을 불러온다.
    model = load_embedding_model(
        config["retrieval"]["embedding_model"]
    )

    embedding_dim = model.get_embedding_dimension()

    # 빈 청크 목록을 입력했을 때 올바른 크기의 배열을 반환하는지 확인한다.
    empty_embeddings = embed_chunks([], model)

    assert empty_embeddings.shape == (0, embedding_dim)
    assert empty_embeddings.dtype == np.float32

    print("빈 청크 임베딩 검증: 통과")

    # 실제 청크 텍스트를 임베딩한다.
    embeddings = embed_chunks(chunks, model)

    print("임베딩 배열 크기:", embeddings.shape)

    # 청크 개수와 임베딩 벡터 개수 및 차원이 일치하는지 확인한다.
    assert embeddings.shape == (len(chunks), embedding_dim)

    # 임베딩 벡터가 L2 정규화되었는지 확인한다.
    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(
        norms,
        1.0,
        rtol=1e-5,
        atol=1e-6,
    )

    print("실제 청크 임베딩 및 정규화 검증: 통과")

    # 실제 임베딩 벡터로 FAISS 인덱스를 생성한다.
    index = build_faiss_index(embeddings)

    # 등록된 벡터 개수와 차원을 확인한다.
    assert index.ntotal == len(chunks)
    assert index.d == embedding_dim

    print("FAISS 인덱스 벡터 개수:", index.ntotal)

    # 첫 번째 청크의 벡터로 유사한 청크를 검색한다.
    k = min(3, len(chunks))

    scores, indices = index.search(
        embeddings[:1],
        k=k,
    )

    print("검색된 청크 인덱스:", indices.tolist())
    print("유사도 점수:", scores.tolist())

    # 검색 결과의 개수와 인덱스 범위를 확인한다.
    assert scores.shape == (1, k)
    assert indices.shape == (1, k)
    assert np.all(indices >= 0)
    assert np.all(indices < len(chunks))

    # 정규화된 벡터의 자기 자신과의 유사도는 1이다.
    # 동일한 벡터가 존재할 경우 검색 순서가 달라질 수 있다.
    assert np.isclose(
        scores[0][0],
        1.0,
        rtol=1e-5,
        atol=1e-6,
    )

    print("실제 FAISS 인덱스 검증: 통과")

    # 실제 실험 결과와 분리된 임시 경로에 저장한다.
    output_dir = Path(output_dir)

    save_index(
        index=index,
        chunks=chunks,
        out_dir=str(output_dir),
    )

    # 저장한 FAISS 인덱스를 다시 불러온다.
    loaded_index = faiss.read_index(
        str(output_dir / "index.faiss")
    )

    # 저장한 청크 정보를 다시 불러온다.
    with (output_dir / "chunks.json").open(
        "r", encoding="utf-8"
    ) as f:
        loaded_chunks = json.load(f)

    # 저장 전후의 벡터 개수, 차원 및 청크 정보가 같은지 확인한다.
    assert loaded_index.ntotal == index.ntotal
    assert loaded_index.d == index.d
    assert loaded_chunks == chunks

    # 저장 전후의 실제 임베딩 벡터 값이 일치하는지 확인한다.
    for i in range(index.ntotal):
        original_vector = index.reconstruct(i)
        loaded_vector = loaded_index.reconstruct(i)

        assert np.allclose(
            original_vector,
            loaded_vector,
            rtol=1e-5,
            atol=1e-6,
        )

    print("저장 전후 임베딩 벡터 일치 검증: 통과")

    print("불러온 벡터 개수:", loaded_index.ntotal)
    print("불러온 청크 개수:", len(loaded_chunks))
    print("실제 인덱스 저장 및 불러오기 검증: 통과")


def test_embed_chunks(tmp_path):
    main(tmp_path / "test_real")


if __name__ == "__main__":
    with TemporaryDirectory() as temp_dir:
        main(Path(temp_dir) / "test_real")
