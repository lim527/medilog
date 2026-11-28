"""전체 문서의 Fixed-size 청킹 및 인덱스 생성 테스트."""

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

    # 실제 원본 문서를 불러온다.
    records = load_records(records_path)

    assert len(records) > 0

    # 우선 256토큰 기준으로 테스트한다.
    chunk_size = 256

    # 모든 문서에서 생성한 청크를 저장할 리스트
    all_chunks = []
    document_count = 0

    for record in records:
        # 각 문서를 Fixed-size 방식으로 청킹한다.
        chunks = chunk_document(
            document_text=record["text"],
            document_id=record["document_id"],
            patient_id=record["patient_id"],
            chunk_size=chunk_size,
        )

        # 각 문서에서 청크가 정상적으로 생성되었는지 확인한다.
        assert len(chunks) > 0

        # 생성된 청크가 올바른 문서와 환자에 속하는지 확인한다.
        for chunk in chunks:
            assert chunk["document_id"] == record["document_id"]
            assert chunk["patient_id"] == record["patient_id"]

        # 생성된 청크를 전체 리스트에 추가한다.
        all_chunks.extend(chunks)
        document_count += 1

    # 전체 문서와 청크 개수를 확인한다.
    print("전체 문서 개수:", document_count)
    print("전체 청크 개수:", len(all_chunks))

    # 청크 ID가 중복되지 않는지 확인한다.
    chunk_ids = [chunk["chunk_id"] for chunk in all_chunks]

    assert len(chunk_ids) == len(set(chunk_ids))

    # 데이터셋 규모에 관계없이 모든 문서가 처리되었는지 확인한다.
    assert document_count == len(records)

    # 모든 원본 문서가 청킹 결과에 포함되어 있는지 확인한다.
    expected_document_ids = {
        record["document_id"] for record in records
    }

    chunked_document_ids = {
        chunk["document_id"] for chunk in all_chunks
    }

    assert chunked_document_ids == expected_document_ids
    assert len(all_chunks) >= document_count

    print("전체 문서 청킹 및 ID 검증: 통과")

    # 공통 설정에 정의된 임베딩 모델을 불러온다.
    model = load_embedding_model(
        config["retrieval"]["embedding_model"]
    )

    # 전체 청크를 임베딩한다.
    embeddings = embed_chunks(all_chunks, model)

    # 모델의 실제 임베딩 차원을 확인한다.
    embedding_dim = model.get_embedding_dimension()

    # 임베딩 개수 및 차원이 일치하는지 확인한다.
    assert embeddings.shape == (len(all_chunks), embedding_dim)

    print("전체 임베딩 배열 크기:", embeddings.shape)

    # 전체 임베딩 벡터로 FAISS 인덱스를 생성한다.
    index = build_faiss_index(embeddings)

    assert index.ntotal == len(all_chunks)
    assert index.d == embedding_dim

    print("전체 FAISS 벡터 개수:", index.ntotal)

    # 실제 실험 결과를 덮어쓰지 않도록 임시 경로에 저장한다.
    output_dir = Path(output_dir)

    save_index(
        index=index,
        chunks=all_chunks,
        out_dir=str(output_dir),
    )

    # 저장된 FAISS 인덱스와 청크 정보를 다시 불러온다.
    loaded_index = faiss.read_index(
        str(output_dir / "index.faiss")
    )

    with (output_dir / "chunks.json").open(
        "r", encoding="utf-8"
    ) as f:
        loaded_chunks = json.load(f)

    # 저장 전후의 벡터 개수, 차원 및 청크 정보가 일치하는지 확인한다.
    assert loaded_index.ntotal == index.ntotal
    assert loaded_index.d == index.d
    assert loaded_chunks == all_chunks

    # 저장 전후의 실제 임베딩 벡터 값이 일치하는지 확인한다.
    for i in range(index.ntotal):
        assert np.allclose(
            index.reconstruct(i),
            loaded_index.reconstruct(i),
            rtol=1e-5,
            atol=1e-6,
        )

    print("전체 인덱스 저장 및 불러오기 검증: 통과")
    print("임시 인덱스 저장 위치:", output_dir)
    print("전체 문서 임베딩 및 인덱스 생성: 통과")


def test_full_index(tmp_path):
    main(tmp_path / "test_full_256")


if __name__ == "__main__":
    with TemporaryDirectory() as temp_dir:
        main(Path(temp_dir) / "test_full_256")
