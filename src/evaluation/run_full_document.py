"""
Full-document 비교 실험 모듈.

동일 환자의 지정된 문서 형식 전체를 컨텍스트로 제공한다.
청킹, 임베딩, FAISS 유사도 검색을 수행하지 않는다.

전체 문서는 기존 평가 함수와의 호환성을 위해
공통 청크 스키마를 따르는 가상 청크 하나로 표현한다.
"""

from __future__ import annotations

from typing import Any, Callable

from src.chunking.fixed_chunker import (
    load_tokenizer,
    extract_drug_names,
    extract_dates,
)


FULL_DOCUMENT_METHOD = "full_document"

# 실제 Top-K 검색이 아닌 기존 결과 스키마 호환용 값
FULL_DOCUMENT_K = 1

DOCUMENT_FORMATS = ("narrative", "table")


def build_full_document_chunk(
    record: dict[str, Any],
) -> dict[str, Any]:
    """원본 문서 전체를 하나의 가상 청크로 변환한다."""

    document_id = record["document_id"]
    patient_id = record["patient_id"]
    doc_format = record["format"]
    document_text = record["text"]

    # 지원하는 문서 형식인지 확인한다.
    if doc_format not in DOCUMENT_FORMATS:
        raise ValueError(
            f"지원하지 않는 문서 형식: {doc_format}"
        )

    # 비어 있는 원본 문서는 허용하지 않는다.
    if not isinstance(document_text, str) or not document_text.strip():
        raise ValueError(
            f"원본 문서가 비어 있습니다: {document_id}"
        )

    # 기존 청킹 방식과 동일한 토크나이저를 사용한다.
    tokenizer = load_tokenizer()

    # 전체 문서를 잘라내지 않고 토큰 수를 계산한다.
    encoded = tokenizer(
        document_text,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )

    token_count = len(encoded["input_ids"])

    if token_count == 0:
        raise ValueError(
            f"토큰이 없는 문서입니다: {document_id}"
        )

    # 기존 공통 청크 스키마를 유지한다.
    return {
        "chunk_id": (
            f"{document_id}-{FULL_DOCUMENT_METHOD}-0001"
        ),
        "patient_id": patient_id,
        "document_id": document_id,
        "chunk_method": FULL_DOCUMENT_METHOD,
        "text": document_text,
        "start": 0,
        "end": len(document_text),
        "token_count": token_count,
        "metadata": {
            "dates": extract_dates(document_text),
            "drugs": extract_drug_names(document_text),
        },
        "source_spans": [
            {
                "start": 0,
                "end": len(document_text),
            }
        ],
    }


def build_full_document_chunks(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """여러 원본 문서를 문서별 가상 청크로 변환한다."""

    chunks = []
    document_ids = set()
    patient_format_keys = set()

    for record in records:
        document_id = record["document_id"]

        key = (
            record["patient_id"],
            record["format"],
        )

        # 중복 문서 ID를 허용하지 않는다.
        if document_id in document_ids:
            raise ValueError(
                f"중복 문서 ID: {document_id}"
            )

        # 환자별로 동일 형식의 문서가 하나인지 확인한다.
        if key in patient_format_keys:
            raise ValueError(
                f"환자·문서 형식 중복: {key}"
            )

        chunks.append(
            build_full_document_chunk(record)
        )

        document_ids.add(document_id)
        patient_format_keys.add(key)

    return chunks


def create_full_document_search_fn(
    records: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    doc_format: str,
) -> Callable:
    """기존 평가 인터페이스와 호환되는 전체 문서 선택 함수를 생성한다.

    실제 유사도 검색은 수행하지 않는다.
    환자 ID와 지정된 문서 형식으로 전체 문서를 선택한다.
    """

    if doc_format not in DOCUMENT_FORMATS:
        raise ValueError(
            f"지원하지 않는 문서 형식: {doc_format}"
        )

    records_by_id = {
        record["document_id"]: record
        for record in records
    }

    if len(records_by_id) != len(records):
        raise ValueError("중복 문서 ID가 있습니다.")

    chunks_by_document_id = {
        chunk["document_id"]: chunk
        for chunk in chunks
    }

    if len(chunks_by_document_id) != len(chunks):
        raise ValueError("문서별 가상 청크가 중복되었습니다.")

    if set(records_by_id) != set(chunks_by_document_id):
        raise ValueError(
            "원본 문서와 가상 청크 목록이 일치하지 않습니다."
        )

    chunks_by_patient = {}

    for document_id, chunk in chunks_by_document_id.items():
        record = records_by_id[document_id]

        # 가상 청크와 원본 문서의 일치 여부를 확인한다.
        if (
            chunk["patient_id"] != record["patient_id"]
            or chunk["text"] != record["text"]
            or chunk["chunk_method"] != FULL_DOCUMENT_METHOD
            or chunk["start"] != 0
            or chunk["end"] != len(record["text"])
            or chunk["source_spans"] != [
                {"start": 0, "end": len(record["text"])}
            ]
        ):
            raise ValueError(
                f"원본 문서와 가상 청크 불일치: {document_id}"
            )

        # 지정된 문서 형식만 사용한다.
        if record["format"] != doc_format:
            continue

        patient_id = record["patient_id"]

        if patient_id in chunks_by_patient:
            raise ValueError(
                f"동일 환자의 문서가 중복되었습니다: {patient_id}"
            )

        chunks_by_patient[patient_id] = chunk

    def search_fn(
        question: dict[str, Any],
        top_k: int,
    ) -> list[dict[str, Any]]:
        # K=1은 기존 평가 인터페이스 호환용이다.
        if top_k != FULL_DOCUMENT_K:
            raise ValueError(
                "Full-document는 호환용 K=1만 지원합니다."
            )

        patient_id = question["patient_id"]

        if patient_id not in chunks_by_patient:
            raise ValueError(
                f"해당 환자의 {doc_format} 문서가 없습니다: "
                f"{patient_id}"
            )

        return [chunks_by_patient[patient_id]]

    return search_fn


def run_full_document_evaluation(
    split: str = "val",
) -> dict[str, Any]:
    """선택한 split의 전체 문서 근거 확보 성능을 평가한다."""

    from src.evaluation.run_evaluation import (
        CONFIG,
        PROJECT_ROOT,
        load_evaluation_data,
        find_duplicate_keys,
    )
    from src.evaluation.evaluate_retrieval import (
        evaluate_retrieval,
    )
    from src.retrieval.build_indexes import (
        load_records,
        compute_dataset_hash,
    )
    from src.preprocess.split_dataset import load_splits

    # 지원하는 평가 split인지 확인한다.
    if split not in ("val", "test"):
        raise ValueError(
            f"지원하지 않는 split입니다: {split}"
        )

    split_label = "Validation" if split == "val" else "Test"

    # 공통 설정에 지정된 원본 문서를 불러온다.
    records_path = PROJECT_ROOT / CONFIG["paths"]["records"]
    records = load_records(records_path)

    dataset_hash = compute_dataset_hash(records)

    # 기존 환자 단위 분할 정보를 사용한다.
    splits_dir = PROJECT_ROOT / CONFIG["paths"]["splits_dir"]
    splits = load_splits(splits_dir)

    selected_patient_ids = set(splits[split])

    # 기존 평가 데이터 로딩 및 split 검증 함수를 재사용한다.
    questions, rx_spans = load_evaluation_data(split=split)

    question_patient_ids = {
        q["patient_id"] for q in questions
    }

    if question_patient_ids != selected_patient_ids:
        raise ValueError(
            f"{split_label} 환자와 평가 질문의 환자 목록이 "
            "일치하지 않습니다."
        )

    question_ids = {q["qid"] for q in questions}

    if len(question_ids) != len(questions):
        raise ValueError("중복 평가 질문 ID가 있습니다.")

    # 선택한 split 환자의 원본 문서만 선택한다.
    selected_records = [
        record
        for record in records
        if record["patient_id"] in selected_patient_ids
    ]

    # 모든 평가 환자가 두 문서 형식을 갖는지 확인한다.
    expected_document_keys = {
        (patient_id, fmt)
        for patient_id in selected_patient_ids
        for fmt in DOCUMENT_FORMATS
    }

    actual_document_keys = {
        (record["patient_id"], record["format"])
        for record in selected_records
    }

    if (
        actual_document_keys != expected_document_keys
        or len(selected_records) != len(expected_document_keys)
    ):
        raise ValueError(
            f"{split_label} 환자의 문서 형식이 누락되거나 "
            "중복되었습니다."
        )

    # 가상 청크 생성에는 원본 문서만 사용한다.
    chunks = build_full_document_chunks(selected_records)

    chunks_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    if len(chunks_by_id) != len(chunks):
        raise ValueError("중복 가상 청크 ID가 있습니다.")

    all_rows = []
    summaries = {}

    # 문서 형식별로 기존 평가 함수를 실행한다.
    for fmt in DOCUMENT_FORMATS:
        select_document = create_full_document_search_fn(
            records=selected_records,
            chunks=chunks,
            doc_format=fmt,
        )

        def search_fn(question, top_k):
            # 전체 평가 질문에서 환자 ID만 전달한다.
            # 정답 및 근거 필드는 문서 선택에 사용하지 않는다.
            return select_document(
                {"patient_id": question["patient_id"]},
                top_k,
            )

        results = evaluate_retrieval(
            questions=questions,
            search_fn=search_fn,
            top_k_candidates=[FULL_DOCUMENT_K],
            fmt=fmt,
            rx_spans=rx_spans,
            chunk_method=FULL_DOCUMENT_METHOD,
        )

        all_rows.extend(results["rows"])
        summaries[fmt] = results["summary"][FULL_DOCUMENT_K]

    # 결과 행의 중복 여부를 확인한다.
    duplicates = find_duplicate_keys(all_rows)

    if duplicates:
        raise ValueError(
            f"중복 평가 결과 키: {duplicates[:5]}"
        )

    # 예상한 모든 평가 조건이 존재하는지 확인한다.
    expected_keys = {
        (
            qid,
            FULL_DOCUMENT_METHOD,
            fmt,
            FULL_DOCUMENT_K,
        )
        for qid in question_ids
        for fmt in DOCUMENT_FORMATS
    }

    actual_keys = {
        (
            row["qid"],
            row["chunk_method"],
            row["doc_format"],
            row["k"],
        )
        for row in all_rows
    }

    if (
        actual_keys != expected_keys
        or len(all_rows) != len(expected_keys)
    ):
        raise ValueError(
            "Full-document 평가 결과가 누락되거나 "
            "예상 조건과 일치하지 않습니다."
        )

    # 평가 결과와 가상 청크의 연결을 검증한다.
    records_by_id = {
        record["document_id"]: record
        for record in selected_records
    }

    questions_by_id = {
        q["qid"]: q
        for q in questions
    }

    for row in all_rows:
        ids = row["retrieved_chunk_ids"]

        if len(ids) != 1:
            raise ValueError(
                f"가상 청크 수 오류: {row['qid']}"
            )

        chunk = chunks_by_id[ids[0]]
        record = records_by_id[chunk["document_id"]]
        question = questions_by_id[row["qid"]]

        if (
            chunk["patient_id"] != question["patient_id"]
            or row["patient_id"] != question["patient_id"]
            or record["format"] != row["doc_format"]
            or chunk["token_count"] != row["retrieved_token_count"]
        ):
            raise ValueError(
                f"평가 결과와 가상 청크 불일치: {row['qid']}"
            )

    # 기존 검색 결과와 분리된 실험 경로를 사용한다.
    output_dir = (
        PROJECT_ROOT
        / CONFIG["paths"]["experiment_results_dir"]
        / FULL_DOCUMENT_METHOD
        / split
    )

    metadata = {
        "chunk_method": FULL_DOCUMENT_METHOD,
        "split": split,
        "dataset_hash": dataset_hash,
        "tokenizer": CONFIG["chunking"]["tokenizer"],
        "add_special_tokens": False,
        "truncation": False,
        "retrieval_enabled": False,
        "embedding_enabled": False,
        "k": FULL_DOCUMENT_K,
        "k_is_compatibility_placeholder": True,
        "doc_formats": list(DOCUMENT_FORMATS),
        "patient_ids": sorted(selected_patient_ids),
        "n_patients": len(selected_patient_ids),
        "n_documents": len(selected_records),
        "n_chunks": len(chunks),
        "n_questions": len(questions),
        "n_result_rows": len(all_rows),
    }

    return {
        "chunks": chunks,
        "metadata": metadata,
        "rows": all_rows,
        "summaries": summaries,
        "output_dir": output_dir,
    }



def save_full_document_results(
    results: dict[str, Any],
) -> None:
    """모든 결과 파일의 저장이 완료된 후 최종 경로로 이동한다."""

    import json
    import tempfile

    from pathlib import Path
    from src.evaluation.run_evaluation import (
        save_retrieval_results,
    )

    output_dir = Path(results["output_dir"])

    # 기존 결과 디렉터리를 덮어쓰지 않는다.
    if output_dir.exists():
        raise FileExistsError(
            f"기존 Full-document 결과 경로가 있습니다: "
            f"{output_dir}"
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)

    # 최종 경로와 같은 상위 디렉터리에 임시 폴더를 생성한다.
    # 저장 도중 오류가 발생하면 임시 폴더가 자동으로 삭제된다.
    with tempfile.TemporaryDirectory(
        prefix=".full_document_",
        dir=output_dir.parent,
    ) as tmp:

        staging_dir = Path(tmp) / "results"
        staging_dir.mkdir()

        # 가상 청크와 메타데이터를 임시 경로에 저장한다.
        for filename, data in (
            ("chunks.json", results["chunks"]),
            ("metadata.json", results["metadata"]),
        ):
            path = staging_dir / filename

            with path.open("w", encoding="utf-8") as f:
                json.dump(
                    data,
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
                f.write("\n")

        # 기존 검색 평가 결과 저장 함수를 재사용한다.
        save_retrieval_results(
            results["rows"],
            output_path=staging_dir / "retrieval_results.jsonl",
        )

        # 필요한 결과 파일이 모두 생성되었는지 확인한다.
        expected_files = {
            "chunks.json",
            "metadata.json",
            "retrieval_results.jsonl",
        }

        actual_files = {
            path.name
            for path in staging_dir.iterdir()
            if path.is_file()
        }

        if actual_files != expected_files:
            raise RuntimeError(
                "Full-document 결과 파일 구성이 올바르지 않습니다."
            )

        if any(
            (staging_dir / name).stat().st_size == 0
            for name in expected_files
        ):
            raise RuntimeError(
                "비어 있는 Full-document 결과 파일이 있습니다."
            )

        # 저장 중 최종 경로가 생성되었는지 다시 확인한다.
        if output_dir.exists():
            raise FileExistsError(
                f"기존 Full-document 결과 경로가 있습니다: "
                f"{output_dir}"
            )

        # 모든 파일이 정상 저장된 경우에만 최종 경로로 이동한다.
        staging_dir.rename(output_dir)


def print_full_document_summary(
    results: dict[str, Any],
) -> None:
    """문서 형식별 평가 결과를 출력한다."""

    import json

    print("=== FULL DOCUMENT EVALUATION ===")

    metadata = results["metadata"]

    print("Method:", metadata["chunk_method"])
    print("Split:", metadata["split"])
    print("Dataset SHA256:", metadata["dataset_hash"])
    print("Patients:", metadata["n_patients"])
    print("Documents:", metadata["n_documents"])
    print("Virtual chunks:", metadata["n_chunks"])
    print("Questions:", metadata["n_questions"])
    print("Result rows:", metadata["n_result_rows"])
    print("Retrieval enabled:", metadata["retrieval_enabled"])
    print("Embedding enabled:", metadata["embedding_enabled"])

    for fmt, summary in results["summaries"].items():
        print()
        print(f"=== {fmt.upper()} ===")
        print(
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2,
            )
        )

    print()
    print("Output directory:", results["output_dir"])


def main(split: str = "val"):
    """Full-document 평가를 실행하고 저장한다."""

    if split == "val":
        results = run_full_document_evaluation()
    else:
        results = run_full_document_evaluation(split=split)

    print_full_document_summary(results)

    save_full_document_results(results)

    print()
    print("FULL DOCUMENT EVALUATION SAVED")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Full-document 검색 평가"
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="평가할 데이터 분할 (기본값: val)",
    )

    args = parser.parse_args()
    main(split=args.split)
