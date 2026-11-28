"""
청킹 방법별 FAISS 인덱스 생성 모듈.

configs/default.yaml의 설정을 읽어
청킹(src/chunking/registry.py에 등록된 방법)과 임베딩을 수행한다.

인덱스 위치: results/retrieval-200/indexes/{chunk_method}/{all|table|narrative}
    - chunk_method 예: fixed_256, simple_rule, learned_a0
    - 함수의 chunk_size 인자에는 기존처럼 정수(256 → fixed_256)나 방법 이름 문자열을 넣을 수 있다.

실행 (저장소 최상위 폴더에서):
    python -m src.retrieval.build_indexes                          # 기존과 같음: fixed_* 전체
    python -m src.retrieval.build_indexes --methods simple_rule    # 지정한 방법만
"""

import argparse
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
import yaml

from src.chunking.registry import available_chunk_methods, fixed_method_name, get_chunker
from src.retrieval.embed_chunks import (
    load_embedding_model,
    embed_chunks,
    build_faiss_index,
    save_index,
)


def load_config(config_path: str = "configs/default.yaml") -> dict:
    """프로젝트 설정 파일을 불러온다."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_index_root(config: dict | None = None) -> Path:
    """확장 실험의 인덱스 저장 경로를 반환한다."""
    if config is None:
        config = load_config()

    project_root = Path(__file__).resolve().parents[2]

    return (
        project_root
        / config["paths"]["experiment_results_dir"]
        / "indexes"
    )


def load_records(records_path: str) -> list[dict]:
    """JSONL 형식의 원본 의료 문서를 불러온다."""
    records = []

    with Path(records_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            # 청킹에 필요한 필드가 있는지 확인한다.
            required_fields = {
                "document_id",
                "patient_id",
                "format",
                "text",
            }

            if not required_fields.issubset(record):
                raise ValueError(
                    f"필수 필드가 누락된 문서: {record}"
                )

            records.append(record)

    return records


def compute_dataset_hash(records: list[dict]) -> str:
    """청킹에 사용하는 원본 문서 데이터의 SHA-256 해시값을 계산한다."""

    corpus = [
        {
            "document_id": record["document_id"],
            "patient_id": record["patient_id"],
            "format": record["format"],
            "text": record["text"],
        }
        for record in records
    ]

    corpus.sort(key=lambda record: record["document_id"])

    serialized = json.dumps(
        corpus,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def to_chunk_method(chunk_size: int | str) -> str:
    """정수 청크 크기(기존 호출 방식)나 방법 이름을 방법 이름으로 바꾼다 (256 → "fixed_256")."""
    if isinstance(chunk_size, str):
        return chunk_size
    return fixed_method_name(chunk_size)


def build_chunks(records: list[dict], chunk_size: int | str, config: dict | None = None) -> list[dict]:
    """전체 의료 문서를 지정한 청킹 방법으로 청킹한다.

    chunk_size: 정수면 Fixed-size 크기(기존과 같음), 문자열이면 청킹 방법 이름 (예: "simple_rule")
    """
    chunk_method = to_chunk_method(chunk_size)
    if config is None:
        config = load_config()

    # 원본 문서의 환자 ID와 문서 ID를 그대로 전달한다.
    chunk_records = get_chunker(chunk_method, config)

    return chunk_records(records)

def check_existing_index(
    chunk_size: int | str,
    expected_chunks: list[dict],
    model_name: str,
    dataset_hash: str,
) -> bool:
    """기존 인덱스의 청크, 벡터 및 모델 설정이 일치하는지 확인한다."""

    index_dir = get_index_root() / to_chunk_method(chunk_size) / "all"

    index_path = index_dir / "index.faiss"
    chunks_path = index_dir / "chunks.json"
    metadata_path = index_dir / "metadata.json"

    # 필요한 파일이 모두 있는지 확인한다.
    if not all(
        path.exists()
        for path in [index_path, chunks_path, metadata_path]
    ):
        return False

    # 저장된 청크와 메타데이터를 불러온다.
    with chunks_path.open("r", encoding="utf-8") as f:
        saved_chunks = json.load(f)

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    # 현재 청킹 결과와 일치하는지 확인한다.
    if saved_chunks != expected_chunks:
        return False

    # 모델명과 청킹 방식이 일치하는지 확인한다.
    if metadata.get("embedding_model") != model_name:
        return False

    if metadata.get("chunk_method") != to_chunk_method(chunk_size):
        return False

    # 현재 데이터셋과 인덱스 생성 당시 데이터셋이 일치하는지 확인한다.
    if metadata.get("dataset_hash") != dataset_hash:
        return False

    # FAISS 인덱스를 불러온다.
    index = faiss.read_index(str(index_path))

    # 벡터 개수와 차원이 일치하는지 확인한다.
    if index.ntotal != len(expected_chunks):
        return False

    if index.d != metadata.get("embedding_dim"):
        return False

    return True

def save_index_metadata(
    output_dir: str,
    model_name: str,
    embedding_dim: int,
    chunk_size: int | str,
    dataset_hash: str,
) -> None:
    """인덱스 생성에 사용한 설정 및 데이터셋 정보를 저장한다."""

    metadata = {
        "embedding_model": model_name,
        "embedding_dim": embedding_dim,
        "chunk_method": to_chunk_method(chunk_size),
        "dataset_hash": dataset_hash,
    }

    metadata_path = Path(output_dir) / "metadata.json"

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def create_index(
    chunks: list[dict],
    chunk_size: int | str,
    model,
    model_name: str,
    dataset_hash: str,
) -> None:
    """지정한 크기의 청크를 임베딩하고 FAISS 인덱스로 저장한다."""

    # 청크 텍스트를 KURE-v1 임베딩 벡터로 변환한다.
    embeddings = embed_chunks(chunks, model)

    # 임베딩 벡터 개수와 청크 개수가 일치하는지 확인한다.
    assert embeddings.shape[0] == len(chunks)

    # 임베딩 벡터로 FAISS 인덱스를 생성한다.
    index = build_faiss_index(embeddings)

    # 생성한 인덱스를 저장한다.
    output_dir = str(
        get_index_root() / to_chunk_method(chunk_size) / "all"
    )

    save_index(
        index=index,
        chunks=chunks,
        out_dir=output_dir,
    )

    # 인덱스 생성에 사용한 모델과 벡터 차원을 기록한다.
    save_index_metadata(
        output_dir=output_dir,
        model_name=model_name,
        embedding_dim=index.d,
        chunk_size=chunk_size,
        dataset_hash=dataset_hash,
    )

    print(f"{to_chunk_method(chunk_size)}: 임베딩 배열 크기 {embeddings.shape}")
    print(f"{to_chunk_method(chunk_size)}: FAISS 벡터 개수 {index.ntotal}")
    print(f"{to_chunk_method(chunk_size)}: 인덱스 저장 완료")

def split_index_by_format(chunk_size: int | str, model_name: str, dataset_hash: str) -> None:
    """전체 FAISS 인덱스를 문서 형식별로 분리하여 저장한다."""

    # 전체 인덱스와 청크 정보를 불러온다.
    input_dir = get_index_root() / to_chunk_method(chunk_size) / "all"

    index = faiss.read_index(str(input_dir / "index.faiss"))

    with (input_dir / "chunks.json").open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    # 전체 벡터 개수와 청크 개수를 확인한다.
    if index.ntotal != len(chunks):
        raise ValueError("전체 인덱스의 벡터 수와 청크 수가 일치하지 않습니다.")

    total_count = 0

    for doc_format in ["table", "narrative"]:
        selected_chunks = []
        selected_vectors = []

        # 원본 인덱스의 순서를 유지하면서 문서 형식별로 분리한다.
        for i, chunk in enumerate(chunks):
            if chunk["document_id"].endswith(f"-{doc_format}"):
                selected_chunks.append(chunk)
                selected_vectors.append(index.reconstruct(i))

        if not selected_vectors:
            raise ValueError(
                f"{to_chunk_method(chunk_size)}: {doc_format} 청크가 없습니다."
            )

        # 기존 임베딩 벡터로 새 FAISS 인덱스를 구성한다.

        embeddings = np.asarray(selected_vectors, dtype=np.float32)
        format_index = build_faiss_index(embeddings)

        output_dir = str(
            get_index_root() / to_chunk_method(chunk_size) / doc_format
        )

        save_index(
            index=format_index,
            chunks=selected_chunks,
            out_dir=output_dir,
        )

        # 분리된 인덱스에도 동일한 모델 정보를 기록한다.
        save_index_metadata(
            output_dir=output_dir,
            model_name=model_name,
            embedding_dim=format_index.d,
            chunk_size=chunk_size,
            dataset_hash=dataset_hash,
        )

        total_count += len(selected_chunks)

        print(
            f"{to_chunk_method(chunk_size)} / {doc_format}: "
            f"{len(selected_chunks)}개 저장 완료"
        )

    # 분리 과정에서 청크가 누락되지 않았는지 확인한다.
    assert total_count == len(chunks)

    print(f"{to_chunk_method(chunk_size)}: 문서 형식별 인덱스 분리 완료")

def check_split_indexes(
    chunk_size: int | str,
    model_name: str,
    dataset_hash: str,
) -> bool:
    """문서 형식별 인덱스가 전체 인덱스와 일치하는지 확인한다."""

    all_dir = get_index_root() / to_chunk_method(chunk_size) / "all"

    with (all_dir / "chunks.json").open("r", encoding="utf-8") as f:
        all_chunks = json.load(f)

    all_index = faiss.read_index(str(all_dir / "index.faiss"))

    if all_index.ntotal != len(all_chunks):
        return False

    for doc_format in ["table", "narrative"]:
        split_dir = get_index_root() / to_chunk_method(chunk_size) / doc_format

        index_path = split_dir / "index.faiss"
        chunks_path = split_dir / "chunks.json"
        metadata_path = split_dir / "metadata.json"

        # 필요한 파일이 모두 존재하는지 확인한다.
        if not all(
            path.exists()
            for path in [index_path, chunks_path, metadata_path]
        ):
            return False

        # 전체 청크에서 해당 문서 형식만 추출한다.
        expected_positions = [
            i
            for i, chunk in enumerate(all_chunks)
            if chunk["document_id"].endswith(f"-{doc_format}")
        ]

        expected_chunks = [
            all_chunks[i]
            for i in expected_positions
        ]

        # 저장된 청크와 메타데이터를 불러온다.
        with chunks_path.open("r", encoding="utf-8") as f:
            saved_chunks = json.load(f)

        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

        if saved_chunks != expected_chunks:
            return False

        if metadata.get("embedding_model") != model_name:
            return False

        if metadata.get("chunk_method") != to_chunk_method(chunk_size):
            return False

        # 분리 인덱스의 원본 데이터셋 일치 여부를 확인한다.
        if metadata.get("dataset_hash") != dataset_hash:
            return False

        # 분리된 FAISS 인덱스를 확인한다.
        split_index = faiss.read_index(str(index_path))

        if split_index.ntotal != len(expected_chunks):
            return False

        if split_index.d != all_index.d:
            return False

        if metadata.get("embedding_dim") != split_index.d:
            return False
        
        # 분리 인덱스의 벡터가 원본 벡터와 일치하는지 확인한다.
        for split_i, original_i in enumerate(expected_positions):
            original_vector = all_index.reconstruct(original_i)
            split_vector = split_index.reconstruct(split_i)

            if not np.allclose(
                original_vector,
                split_vector,
                rtol=1e-5,
                atol=1e-6,
            ):
                return False

    return True

def main(chunk_methods: list[str] | None = None):
    """청킹 방법별 인덱스를 만든다.

    chunk_methods를 생략하면 기존과 같이 설정의 청크 크기 후보(fixed_*) 전체를 처리한다.
    """
    # 프로젝트 설정을 불러온다.
    config = load_config()

    # 설정에 정의된 원본 문서 경로를 사용한다.
    records_path = config["paths"]["records"]
    records = load_records(records_path)

    dataset_hash = compute_dataset_hash(records)

    print("데이터셋 SHA-256:", dataset_hash)

    # 실험에 사용할 청킹 방법을 정한다 (기본: 설정의 청크 크기 후보 = fixed_* 전체).
    if chunk_methods is None:
        chunk_sizes = config["chunking"]["chunk_size_candidates"]
    else:
        unknown = [m for m in chunk_methods if m not in available_chunk_methods(config)]
        if unknown:
            raise ValueError(
                f"설정에 없는 청킹 방법입니다: {unknown} "
                f"(가능: {', '.join(available_chunk_methods(config))})"
            )
        chunk_sizes = list(chunk_methods)

    model_name = config["retrieval"]["embedding_model"]

    # 청크 크기별 결과를 한 번만 생성하고 재사용한다.
    chunks_by_size = {
        chunk_size: build_chunks(records, chunk_size, config)
        for chunk_size in chunk_sizes
    }

    print("전체 문서 개수:", len(records))
    print("청킹 방법:", [to_chunk_method(c) for c in chunk_sizes])

    # 문서 형식별 개수를 확인한다.
    for doc_format in ["table", "narrative"]:
        count = sum(
            record["format"] == doc_format
            for record in records
        )

        print(f"{doc_format} 문서 개수:", count)

    # 설정에 정의된 모든 청크 크기를 확인한다.
    for chunk_size in chunk_sizes:
        chunks = chunks_by_size[chunk_size]

        print(f"{to_chunk_method(chunk_size)} 청크 개수:", len(chunks))

        # 청크 ID 중복 여부를 확인한다.
        chunk_ids = [chunk["chunk_id"] for chunk in chunks]
        assert len(chunk_ids) == len(set(chunk_ids))

        # 청크가 원본 환자 및 문서 정보를 유지하는지 확인한다.
        document_ids = {
            record["document_id"]: record["patient_id"]
            for record in records
        }

        assert all(
            chunk["patient_id"] == document_ids[chunk["document_id"]]
            for chunk in chunks
        )

    print("전체 청크 크기별 검증: 통과")

    # 인덱스 생성이 필요한 청크 크기를 확인한다.
    pending_sizes = []

    for chunk_size in chunk_sizes:
        chunks = chunks_by_size[chunk_size]

        if check_existing_index(chunk_size, chunks, model_name, dataset_hash):
            print(f"{to_chunk_method(chunk_size)}: 기존 인덱스를 재사용합니다.")
        else:
            pending_sizes.append(chunk_size)

    # 새 인덱스가 필요한 경우에만 임베딩 모델을 로드한다.
    if pending_sizes:
        model = load_embedding_model(model_name)

        for chunk_size in pending_sizes:
            print(f"\n{to_chunk_method(chunk_size)}: 인덱스 생성을 시작합니다.")

            chunks = chunks_by_size[chunk_size]

            create_index(
                chunks=chunks,
                chunk_size=chunk_size,
                model=model,
                model_name=model_name,
                dataset_hash=dataset_hash,
            )

            # 생성한 인덱스를 다시 확인한다.
            assert check_existing_index(chunk_size, chunks, model_name, dataset_hash)

            print(f"{to_chunk_method(chunk_size)}: 생성 및 검증 완료")

    print("\n전체 청크 크기별 FAISS 인덱스 생성 완료")

    # 문서 형식별 인덱스를 확인하고 필요한 경우에만 다시 생성한다.
    for chunk_size in chunk_sizes:
        if check_split_indexes(chunk_size, model_name, dataset_hash):
            print(
                f"{to_chunk_method(chunk_size)}: "
                "기존 문서 형식별 인덱스를 재사용합니다."
            )
        else:
            print(
                f"{to_chunk_method(chunk_size)}: "
                "문서 형식별 인덱스를 새로 생성합니다."
            )

            split_index_by_format(
                chunk_size=chunk_size,
                model_name=model_name,
                dataset_hash=dataset_hash,
            )

            # 새로 분리한 인덱스가 정상인지 다시 확인한다.
            assert check_split_indexes(chunk_size, model_name, dataset_hash)

            print(
                f"{to_chunk_method(chunk_size)}: "
                "문서 형식별 인덱스 생성 및 검증 완료"
            )

    print("\n전체 문서 형식별 FAISS 인덱스 준비 완료")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="청킹 방법별 FAISS 인덱스 생성")
    parser.add_argument(
        "--methods", nargs="+", default=None,
        help="만들 청킹 방법 이름 (예: simple_rule fixed_256). 생략하면 fixed_* 전체",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args().methods)