"""전체 FAISS 인덱스를 문서 형식별로 분리하는 테스트."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.retrieval.build_indexes import load_config
from src.evaluation.run_evaluation import load_search_index
from src.retrieval.embed_chunks import build_faiss_index, save_index


def main(output_root):
    # 프로젝트 공통 설정을 불러온다.
    config = load_config()

    # 설정에 정의된 모든 Fixed-size 청크 크기를 사용한다.
    chunk_sizes = config["chunking"]["chunk_size_candidates"]

    output_root = Path(output_root)

    for chunk_size in chunk_sizes:
        chunk_method = f"fixed_{chunk_size}"

        # 확장 실험의 전체 인덱스와 청크 정보를 불러온다.
        # 데이터셋 해시, 모델, 청킹 방법 등의 일치 여부도 검증한다.
        index, chunks = load_search_index(chunk_method)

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

            # 해당 문서 형식의 청크가 존재하는지 확인한다.
            assert len(selected_chunks) > 0

            # 분리한 벡터로 FAISS 인덱스를 생성한다.
            vectors = np.asarray(
                selected_vectors,
                dtype=np.float32,
            )

            format_index = build_faiss_index(vectors)

            # 실제 실험 결과와 분리된 임시 경로에 저장한다.
            output_dir = (
                output_root
                / chunk_method
                / doc_format
            )

            save_index(
                index=format_index,
                chunks=selected_chunks,
                out_dir=str(output_dir),
            )

            assert format_index.ntotal == len(selected_chunks)
            assert format_index.d == index.d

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

            print(
                f"{chunk_method} / {doc_format}: "
                "벡터 일치 검증 통과"
            )

            total_split_chunks += len(selected_chunks)

            print(
                f"{chunk_method} / {doc_format}: "
                f"{len(selected_chunks)}개 저장 완료"
            )

        # 분리 전후 청크 개수가 같은지 확인한다.
        assert total_split_chunks == len(chunks)

        print(
            f"{chunk_method}: "
            "문서 형식별 분리 검증 통과\n"
        )

    print("전체 청크 크기별 인덱스 분리 완료")


def test_split_index(tmp_path):
    main(tmp_path / "test_split")


if __name__ == "__main__":
    with TemporaryDirectory() as temp_dir:
        main(Path(temp_dir) / "test_split")
