"""전체 문서의 Fixed-size 청크 수집 테스트."""

import json
from pathlib import Path

import faiss
import numpy as np

from src.chunking.fixed_chunker import chunk_document
from src.retrieval.embed_chunks import (
    load_embedding_model,
    embed_chunks,
    build_faiss_index,
    save_index,
)


def main():
    # 실제 문서 데이터 경로
    records_path = Path("data/synthetic/records.jsonl")

    # 우선 256토큰 기준으로 테스트한다.
    chunk_size = 256

    # 모든 문서에서 생성한 청크를 저장할 리스트
    all_chunks = []
    document_count = 0

    with records_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            # 각 문서를 Fixed-size 방식으로 청킹한다.
            chunks = chunk_document(
                document_text=record["text"],
                document_id=record["document_id"],
                patient_id=record["patient_id"],
                chunk_size=chunk_size,
            )

            # 생성된 청크를 전체 리스트에 추가한다.
            all_chunks.extend(chunks)
            document_count += 1

    # 전체 문서와 청크 개수를 확인한다.
    print("전체 문서 개수:", document_count)
    print("전체 청크 개수:", len(all_chunks))

    # 청크 ID가 중복되지 않는지 확인한다.
    chunk_ids = [chunk["chunk_id"] for chunk in all_chunks]

    assert len(chunk_ids) == len(set(chunk_ids))

    # 현재 합성 데이터셋(60개 문서)의 256토큰 청킹 결과를 검증한다.
    # TODO: 데이터셋 규모나 내용이 변경되면 예상 문서 수와 청크 수를 갱신한다.
    assert document_count == 60
    assert len(all_chunks) == 106

    print("전체 문서 청킹 및 ID 검증: 통과")

    # KURE-v1 임베딩 모델을 불러온다.
    model = load_embedding_model("nlpai-lab/KURE-v1")

    # 전체 106개 청크를 임베딩한다.
    embeddings = embed_chunks(all_chunks, model)

    # 임베딩 개수와 청크 개수가 일치하는지 확인한다.
    assert embeddings.shape == (len(all_chunks), 1024)

    print("전체 임베딩 배열 크기:", embeddings.shape)

    # 전체 임베딩 벡터로 FAISS 인덱스를 생성한다.
    index = build_faiss_index(embeddings)

    assert index.ntotal == len(all_chunks)

    print("전체 FAISS 벡터 개수:", index.ntotal)

    # 실제 실험용 인덱스를 덮어쓰지 않도록 테스트 전용 경로에 저장한다.
    output_dir = "results/indexes/test_full_256"

    save_index(
        index=index,
        chunks=all_chunks,
        out_dir=output_dir,
    )

    # 저장된 FAISS 인덱스와 청크 정보를 다시 불러온다.
    loaded_index = faiss.read_index(
        str(Path(output_dir) / "index.faiss")
    )

    with (Path(output_dir) / "chunks.json").open("r", encoding="utf-8") as f:
        loaded_chunks = json.load(f)

    # 저장 전후의 벡터 개수와 청크 정보가 일치하는지 확인한다.
    assert loaded_index.ntotal == index.ntotal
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

    print("인덱스 저장 위치:", output_dir)
    print("전체 문서 임베딩 및 인덱스 생성: 통과")


def test_full_index():
    main()


if __name__ == "__main__":
    main()