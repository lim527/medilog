"""전체 FAISS 인덱스를 문서 형식별로 분리하는 테스트."""

import json
from pathlib import Path

import faiss
import numpy as np

from src.retrieval.embed_chunks import build_faiss_index, save_index


def main():
    # 모든 청크 크기의 인덱스를 문서 형식별로 분리한다.
    chunk_sizes = [64, 128, 256, 512, 1024]

    for chunk_size in chunk_sizes:
        input_dir = Path(f"results/indexes/fixed_{chunk_size}/all")

        # 전체 FAISS 인덱스와 청크 정보를 불러온다.
        index = faiss.read_index(str(input_dir / "index.faiss"))

        with (input_dir / "chunks.json").open("r", encoding="utf-8") as f:
            chunks = json.load(f)

        assert index.ntotal == len(chunks)

        total_split_chunks = 0

        # 문서 형식별로 청크와 임베딩 벡터를 분리한다.
        for doc_format in ["table", "narrative"]:
            selected_chunks = []
            selected_vectors = []

            for i, chunk in enumerate(chunks):
                if chunk["document_id"].endswith(f"-{doc_format}"):
                    selected_chunks.append(chunk)
                    selected_vectors.append(index.reconstruct(i))

            # 분리한 벡터로 FAISS 인덱스를 생성한다.
            vectors = np.asarray(selected_vectors, dtype=np.float32)
            format_index = build_faiss_index(vectors)

            # 실제 실험용 인덱스를 덮어쓰지 않도록 테스트 전용 경로에 저장한다.
            output_dir = f"results/indexes/test_split/fixed_{chunk_size}/{doc_format}" 

            save_index(
                index=format_index,
                chunks=selected_chunks,
                out_dir=output_dir,
            )

            assert format_index.ntotal == len(selected_chunks)

            assert all(
                chunk["document_id"].endswith(f"-{doc_format}")
                for chunk in selected_chunks
            )

            # 분리 전후의 실제 임베딩 벡터가 일치하는지 확인한다.
            for i, original_vector in enumerate(selected_vectors):
                split_vector = format_index.reconstruct(i)

                assert np.allclose(
                    original_vector,
                    split_vector,
                    rtol=1e-5,
                    atol=1e-6,
                )

            print(f"fixed_{chunk_size} / {doc_format}: 벡터 일치 검증 통과")

            total_split_chunks += len(selected_chunks)

            print(
                f"fixed_{chunk_size} / {doc_format}: "
                f"{len(selected_chunks)}개 저장 완료"
            )

        # 분리 전후 청크 개수가 같은지 확인한다.
        assert total_split_chunks == len(chunks)

        print(f"fixed_{chunk_size}: 문서 형식별 분리 검증 통과\n")

    print("전체 청크 크기별 인덱스 분리 완료")


def test_split_index():
    main()


if __name__ == "__main__":
    main()