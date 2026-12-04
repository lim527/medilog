"""저장된 검색 결과를 재사용하는 RAG 비교 실험 모듈."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from src.evaluation.run_evaluation import (
    PROJECT_ROOT,
    load_config,
    filter_questions_by_split,
)
from src.retrieval.generate_answer import (
    build_evaluation_prompt,
    generate_answer,
)


RESULT_KEY_FIELDS = (
    "qid",
    "condition_id",
    "doc_format",
)

SOURCE_DIRECTORIES = {
    "top_k": "retrieval",
    "full_document": "full_document",
    "token_budget": "token_budget",
}


def get_source_root(
    config: dict[str, Any],
    method: str,
) -> Path:
    """청킹 방법별 검색 결과 루트를 반환한다."""
    settings = config["rag_comparison"]

    if "method_sources" not in settings:
        return PROJECT_ROOT / config["paths"]["experiment_results_dir"]

    source = settings["method_sources"][method]
    return PROJECT_ROOT / settings["source_roots"][source]


def get_chunk_source_root(
    config: dict[str, Any],
    method: str,
) -> Path:
    """청킹 방법별 청크 참조 루트를 반환한다."""
    settings = config["rag_comparison"]

    if "chunk_method_sources" not in settings:
        return get_source_root(config, method)

    source = settings["chunk_method_sources"][method]

    return PROJECT_ROOT / settings["source_roots"][source]


def get_retrieval_path(
    config: dict[str, Any],
    condition: dict[str, Any],
) -> Path:
    """실험 조건에 해당하는 검색 결과 파일 경로."""
    root = get_source_root(config, condition["method"])
    directory = SOURCE_DIRECTORIES[condition["selection"]]
    split = config["rag_comparison"]["split"]

    return root / directory / split / "retrieval_results.jsonl"


def get_chunk_dir(
    config: dict[str, Any],
    method: str,
) -> Path:
    """청킹 방법별 청크 및 메타데이터 디렉터리."""
    root = get_chunk_source_root(config, method)

    if method == "full_document":
        return root / "full_document" / config["rag_comparison"]["split"]

    return root / "indexes" / method / "all"

def read_json(path: Path) -> Any:
    """JSON 파일을 읽는다."""
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """JSONL 파일을 읽는다."""
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def file_hash(path: Path) -> str:
    """입력 파일 변경 여부를 확인하기 위한 SHA256."""
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def result_key(row: dict[str, Any]) -> tuple:
    """비교 실험 결과의 고유 키."""
    return tuple(row[field] for field in RESULT_KEY_FIELDS)


def validate_comparison_config(
    config: dict[str, Any],
) -> None:
    """비교 실험 조건의 유효성을 검사한다."""
    settings = config["rag_comparison"]

    if settings["split"] not in ("val", "test"):
        raise ValueError(
            "RAG 비교 실험은 Validation 또는 Test만 사용합니다."
        )

    formats = settings["doc_formats"]

    if (
        not formats
        or len(formats) != len(set(formats))
        or not set(formats) <= {"narrative", "table"}
    ):
        raise ValueError("문서 형식 설정이 올바르지 않습니다.")

    conditions = settings["conditions"]

    if not conditions:
        raise ValueError("비교 실험 조건이 없습니다.")

    condition_ids = set()
    signatures = set()

    for condition in conditions:
        cid = condition["id"]
        method = condition["method"]
        selection = condition["selection"]

        if not isinstance(cid, str) or not cid.strip():
            raise ValueError("조건 ID가 올바르지 않습니다.")

        if cid in condition_ids:
            raise ValueError(f"중복 조건 ID: {cid}")

        condition_ids.add(cid)

        if selection not in SOURCE_DIRECTORIES:
            raise ValueError(f"지원하지 않는 검색 조건: {selection}")

        k = condition.get("k")
        budget = condition.get("token_budget")

        if selection == "full_document":
            if method != "full_document":
                raise ValueError("전체 문서 조건의 방법이 잘못되었습니다.")

            if k is not None or budget is not None:
                raise ValueError("전체 문서 조건에는 K와 예산을 지정하지 않습니다.")

        elif selection == "top_k":
            if (
                isinstance(k, bool)
                or not isinstance(k, int)
                or k not in config["retrieval"]["top_k_candidates"]
                or budget is not None
                or method == "full_document"
            ):
                raise ValueError(f"잘못된 Top-K 조건: {cid}")

        elif selection == "token_budget":
            if (
                isinstance(budget, bool)
                or not isinstance(budget, int)
                or budget not in config["retrieval"]["token_budget_candidates"]
                or k is not None
                or method == "full_document"
            ):
                raise ValueError(f"잘못된 토큰 예산 조건: {cid}")

        signature = (method, selection, k, budget)

        if signature in signatures:
            raise ValueError(f"중복 실험 조건: {cid}")

        signatures.add(signature)


def select_comparison_conditions(
    config: dict[str, Any],
    condition_ids: list[str],
) -> dict[str, Any]:
    """전체 실험 설정에서 지정한 조건만 선택한다."""
    from copy import deepcopy

    validate_comparison_config(config)

    if not condition_ids:
        raise ValueError("실행할 조건을 지정해야 합니다.")

    if len(condition_ids) != len(set(condition_ids)):
        raise ValueError("선택한 조건 ID가 중복되었습니다.")

    conditions = config["rag_comparison"]["conditions"]
    available_ids = {condition["id"] for condition in conditions}
    requested_ids = set(condition_ids)

    unknown_ids = requested_ids - available_ids

    if unknown_ids:
        raise ValueError(
            f"등록되지 않은 조건 ID: {sorted(unknown_ids)}"
        )

    selected_config = deepcopy(config)

    selected_config["rag_comparison"]["conditions"] = [
        condition
        for condition in selected_config["rag_comparison"]["conditions"]
        if condition["id"] in requested_ids
    ]

    return selected_config


def load_generation_questions(
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """생성 단계에는 질문 ID, 환자 ID, 질문 텍스트만 유지한다."""
    path = PROJECT_ROOT / config["paths"]["questions"]

    questions = [
        {
            "qid": row["qid"],
            "patient_id": row["patient_id"],
            "question": row["question"],
        }
        for row in read_jsonl(path)
    ]

    questions = filter_questions_by_split(
        questions,
        split=config["rag_comparison"]["split"],
    )

    if not questions:
        split = config["rag_comparison"]["split"]
        raise ValueError(f"{split} Split 질문이 없습니다.")

    qids = [q["qid"] for q in questions]

    if len(qids) != len(set(qids)):
        raise ValueError("질문 ID가 중복되었습니다.")

    for question in questions:
        for field in ("qid", "patient_id", "question"):
            value = question[field]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"잘못된 질문 필드: {field}")

    return questions


def load_chunk_map(
    path: Path,
    method: str,
) -> dict[str, dict[str, Any]]:
    """임베딩 모델과 FAISS 없이 저장된 청크만 읽는다."""
    chunks = read_json(path)

    if not isinstance(chunks, list) or not chunks:
        raise ValueError(f"청크 파일이 올바르지 않습니다: {path}")

    by_id = {}

    for chunk in chunks:
        cid = chunk["chunk_id"]

        if cid in by_id:
            raise ValueError(f"중복 청크 ID: {cid}")

        if chunk["chunk_method"] != method:
            raise ValueError(f"청킹 방법 불일치: {cid}")

        count = chunk["token_count"]

        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count <= 0
        ):
            raise ValueError(f"잘못된 청크 토큰 수: {cid}")

        if (
            not isinstance(chunk["text"], str)
            or not chunk["text"].strip()
        ):
            raise ValueError(f"잘못된 청크 텍스트: {cid}")

        by_id[cid] = chunk

    return by_id


def matches_condition(
    row: dict[str, Any],
    condition: dict[str, Any],
    doc_format: str,
) -> bool:
    """저장된 검색 결과가 지정된 비교 조건인지 확인한다."""
    if (
        row["chunk_method"] != condition["method"]
        or row["doc_format"] != doc_format
    ):
        return False

    selection = condition["selection"]

    if selection == "top_k":
        return row.get("k") == condition["k"]

    if selection == "token_budget":
        return row.get("token_budget") == condition["token_budget"]

    return row.get("k") == 1


def restore_chunks(
    row: dict[str, Any],
    question: dict[str, Any],
    chunks_by_id: dict[str, dict[str, Any]],
    condition: dict[str, Any],
    doc_format: str,
) -> list[dict[str, Any]]:
    """저장된 검색 순서대로 청크를 복원하고 유효성을 검사한다."""
    if row["qid"] != question["qid"]:
        raise ValueError("질문 ID 불일치")

    if row["patient_id"] != question["patient_id"]:
        raise ValueError("검색 결과 환자 ID 불일치")

    ids = row["retrieved_chunk_ids"]

    if not isinstance(ids, list):
        raise ValueError("검색 청크 ID는 목록이어야 합니다.")

    if len(ids) != len(set(ids)):
        raise ValueError("검색 결과에 중복 청크가 있습니다.")

    chunks = []

    for cid in ids:
        if cid not in chunks_by_id:
            raise ValueError(f"존재하지 않는 청크: {cid}")

        chunk = chunks_by_id[cid]

        if chunk["patient_id"] != question["patient_id"]:
            raise ValueError(f"다른 환자의 청크: {cid}")

        expected_doc = f"{question['patient_id']}-{doc_format}"

        if chunk["document_id"] != expected_doc:
            raise ValueError(f"문서 ID 또는 형식 불일치: {cid}")

        if chunk["chunk_method"] != condition["method"]:
            raise ValueError(f"청킹 방법 불일치: {cid}")

        chunks.append(chunk)

    tokens = sum(c["token_count"] for c in chunks)

    if tokens != row["retrieved_token_count"]:
        raise ValueError("저장된 검색 토큰 수와 복원 결과가 다릅니다.")

    selection = condition["selection"]

    if selection == "top_k":
        if len(chunks) > condition["k"]:
            raise ValueError("검색 청크 개수가 K를 초과했습니다.")

    elif selection == "token_budget":
        if tokens > condition["token_budget"]:
            raise ValueError("검색 토큰 예산을 초과했습니다.")

        if row["retrieved_chunk_count"] != len(chunks):
            raise ValueError("검색 청크 개수가 일치하지 않습니다.")

    elif len(chunks) != 1:
        raise ValueError("전체 문서 조건에는 문서 청크 하나가 필요합니다.")

    return chunks


def prepare_comparison(
    config: dict[str, Any],
    doc_format: str,
) -> dict[str, Any]:
    """기존 검색 결과를 읽고 실제 생성에 필요한 입력만 준비한다."""
    validate_comparison_config(config)

    settings = config["rag_comparison"]
    split = settings["split"]

    if doc_format not in settings["doc_formats"]:
        raise ValueError("설정에 없는 문서 형식입니다.")

    root = (
        PROJECT_ROOT
        / config["paths"]["experiment_results_dir"]
    )

    questions = load_generation_questions(config)
    qids = {q["qid"] for q in questions}
    patient_ids = sorted({q["patient_id"] for q in questions})

    input_hashes = {}
    dataset_hashes = set()

    def register_input(path: Path) -> None:
        relative_path = os.path.relpath(path, PROJECT_ROOT)

        if split == "test":
            relative_path = Path(relative_path).as_posix()

        input_hashes[relative_path] = file_hash(path)
    register_input(PROJECT_ROOT / config["paths"]["questions"])
    register_input(PROJECT_ROOT / config["paths"]["records"])

    retrieval_sources = {}

    # 검색 평가 지표와 gold 관련 필드는 생성 입력에 유지하지 않는다.
    allowed_fields = {
        "qid",
        "patient_id",
        "chunk_method",
        "doc_format",
        "k",
        "token_budget",
        "retrieved_chunk_ids",
        "retrieved_token_count",
        "retrieved_chunk_count",
    }

    if "method_sources" in settings:
        source_paths = {
            get_retrieval_path(config, condition)
            for condition in settings["conditions"]
        }

        metadata_sources = {
            (condition["selection"], get_source_root(
                config, condition["method"]
            ))
            for condition in settings["conditions"]
            if condition["selection"] in {
                "full_document", "token_budget"
            }
        }
    else:
        source_paths = {
            root / directory / split / "retrieval_results.jsonl"
            for directory in SOURCE_DIRECTORIES.values()
        }

        metadata_sources = {
            ("full_document", root),
            ("token_budget", root),
        }

    for source_path in sorted(source_paths):
        register_input(source_path)

        retrieval_sources[source_path] = [
            {
                key: value
                for key, value in row.items()
                if key in allowed_fields
            }
            for row in read_jsonl(source_path)
        ]

    for selection, source_root in sorted(metadata_sources):
        directory = SOURCE_DIRECTORIES[selection]

        metadata_path = (
            source_root / directory / split / "metadata.json"
        )

        metadata = read_json(metadata_path)
        register_input(metadata_path)

        if metadata["split"] != split:
            raise ValueError("검색 결과 Split 불일치")

        if sorted(metadata["patient_ids"]) != patient_ids:
            raise ValueError("검색 결과 환자 목록 불일치")

        if metadata["tokenizer"] != config["chunking"]["tokenizer"]:
            raise ValueError("검색 결과 토크나이저 불일치")

        dataset_hashes.add(metadata["dataset_hash"])

        if selection == "token_budget":
            if metadata["embedding_model"] != config["retrieval"]["embedding_model"]:
                raise ValueError("토큰 예산 임베딩 모델 불일치")

            if metadata["token_budget_policy"] != config["retrieval"]["token_budget_policy"]:
                raise ValueError("토큰 예산 정책 불일치")

            if metadata["token_budget_candidates"] != config["retrieval"]["token_budget_candidates"]:
                raise ValueError("토큰 예산 후보 불일치")

    chunk_maps = {}
    tasks = []

    for condition in settings["conditions"]:
        method = condition["method"]
        selection = condition["selection"]

        if method not in chunk_maps:
            chunk_dir = get_chunk_dir(config, method)

            if method != "full_document":
                metadata_path = chunk_dir / "metadata.json"
                metadata = read_json(metadata_path)

                register_input(metadata_path)

                if metadata["chunk_method"] != method:
                    raise ValueError("인덱스 청킹 방법 불일치")

                if metadata["embedding_model"] != config["retrieval"]["embedding_model"]:
                    raise ValueError("인덱스 임베딩 모델 불일치")

                dataset_hashes.add(metadata["dataset_hash"])

            chunk_path = chunk_dir / "chunks.json"

            register_input(chunk_path)

            chunk_maps[method] = load_chunk_map(
                chunk_path,
                method,
            )

        rows_by_qid = {}

        source_path = get_retrieval_path(config, condition)

        for row in retrieval_sources[source_path]:
            if not matches_condition(row, condition, doc_format):
                continue

            qid = row["qid"]

            if qid in rows_by_qid:
                raise ValueError(f"중복 검색 결과: {condition['id']}, {qid}")

            rows_by_qid[qid] = row

        if set(rows_by_qid) != qids:
            raise ValueError(f"검색 결과 질문 집합 불일치: {condition['id']}")

        for question in questions:
            row = rows_by_qid[question["qid"]]

            chunks = restore_chunks(
                row=row,
                question=question,
                chunks_by_id=chunk_maps[method],
                condition=condition,
                doc_format=doc_format,
            )

            prompt = build_evaluation_prompt(
                question["question"],
                chunks,
            )

            # 생성 모듈에는 청크 ID와 원문 텍스트만 전달한다.
            generation_chunks = [
                {
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                }
                for chunk in chunks
            ]

            tasks.append({
                "qid": question["qid"],
                "patient_id": question["patient_id"],
                "question": question["question"],
                "condition_id": condition["id"],
                "chunk_method": method,
                "doc_format": doc_format,
                "selection_type": selection,
                "k": condition.get("k"),
                "token_budget": condition.get("token_budget"),
                "retrieved_chunk_ids": row["retrieved_chunk_ids"],
                "retrieved_chunk_count": len(chunks),
                "retrieved_token_count": row["retrieved_token_count"],
                "chunks": generation_chunks,
                "prompt_hash": hashlib.sha256(
                    prompt.encode("utf-8")
                ).hexdigest(),
            })

    if len(dataset_hashes) != 1:
        raise ValueError("검색 결과 데이터셋 해시가 서로 다릅니다.")

    expected_count = len(questions) * len(settings["conditions"])

    if len(tasks) != expected_count:
        raise ValueError("비교 실험 입력 개수가 올바르지 않습니다.")

    keys = [result_key(task) for task in tasks]

    if len(keys) != len(set(keys)):
        raise ValueError("비교 실험 입력 키가 중복되었습니다.")

    metadata = {
        "experiment": "rag_comparison",
        "split": split,
        "doc_format": doc_format,
        "dataset_hash": next(iter(dataset_hashes)),
        "seed": config["seed"],
        "tokenizer": config["chunking"]["tokenizer"],
        "generation": config["generation"],
        "conditions": settings["conditions"],
        "patient_ids": patient_ids,
        "patient_count": len(patient_ids),
        "question_count": len(questions),
        "condition_count": len(settings["conditions"]),
        "expected_row_count": expected_count,
        "result_key_fields": list(RESULT_KEY_FIELDS),
        "input_file_hashes": input_hashes,
        "prompt_hashes": {
            "|".join(result_key(task)): task["prompt_hash"]
            for task in tasks
        },
        "retrieval_reused": True,
        "document_reembedding": False,
        "prompt_mode": "evaluation",
        "answer_reuse": False,
    }

    return {
        "tasks": tasks,
        "metadata": metadata,
    }


def make_comparison_answer(
    task: dict[str, Any],
    llm_client: Any,
) -> dict[str, Any]:
    """준비된 검색 청크로 답변 하나를 생성한다."""
    chunks = task["chunks"]

    result = generate_answer(
        question=task["question"],
        retrieved_chunks=chunks,
        llm_fn=llm_client,
        mode="evaluation",
    )

    if result["used_chunk_ids"] != task["retrieved_chunk_ids"]:
        raise ValueError("답변 생성에 사용된 청크 ID가 다릅니다.")

    api_called = bool(chunks)

    # 빈 검색 결과에서는 이전 API 호출 정보를 재사용하지 않는다.
    usage = llm_client.last_usage if api_called else None
    attempts = llm_client.last_attempt_count if api_called else 0
    elapsed = llm_client.last_elapsed_seconds if api_called else None

    row = {
        key: value
        for key, value in task.items()
        if key not in ("question", "chunks")
    }

    row.update({
        "answer": result["answer"],
        "model": llm_client.model,
        "api_called": api_called,
        "api_attempt_count": attempts,
        "api_elapsed_seconds": elapsed,
        "api_usage": usage,
    })

    return row


def validate_saved_answer(
    row: dict[str, Any],
    task: dict[str, Any],
    model: str,
) -> None:
    """Resume 시 기존 답변이 현재 실험 입력과 일치하는지 검사한다."""
    for key, value in task.items():
        if key in ("question", "chunks"):
            continue

        if key not in row or row[key] != value:
            raise ValueError(f"기존 답변의 입력 정보 불일치: {key}")

    if row["model"] != model:
        raise ValueError("기존 답변의 LLM 모델이 다릅니다.")

    if not isinstance(row["answer"], str) or not row["answer"].strip():
        raise ValueError("기존 답변이 유효하지 않습니다.")

    if row["api_called"] != bool(task["chunks"]):
        raise ValueError("기존 답변의 API 호출 여부가 잘못되었습니다.")

    if not task["chunks"]:
        if (
            row["api_attempt_count"] != 0
            or row["api_usage"] is not None
            or row["api_elapsed_seconds"] is not None
            or row["answer"] != "확인할 수 없습니다"
        ):
            raise ValueError("빈 검색 결과의 답변 정보가 잘못되었습니다.")


def get_output_dir(
    config: dict[str, Any],
    doc_format: str,
) -> Path:
    """모델과 문서 형식별 결과 저장 경로."""
    model = config["generation"]["model"]

    if (
        not model
        or Path(model).name != model
        or model in (".", "..")
        or "/" in model
        or "\\" in model
    ):
        raise ValueError("모델명이 저장 경로에 적합하지 않습니다.")

    return (
        PROJECT_ROOT
        / config["paths"]["experiment_results_dir"]
        / config["rag_comparison"].get("output_subdir", "rag_comparison")
        / config["rag_comparison"]["split"]
        / model
        / doc_format
    )


def get_partition_output_dir(
    config: dict[str, Any],
    doc_format: str,
) -> Path:
    """선택한 조건 조합에 해당하는 분담 결과 저장 경로."""
    selected_ids = [
        condition["id"]
        for condition in config["rag_comparison"]["conditions"]
    ]

    condition_signature = json.dumps(
        selected_ids,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    partition_id = hashlib.sha256(
        condition_signature.encode("utf-8")
    ).hexdigest()

    return (
        get_output_dir(config, doc_format)
        / "parts"
        / partition_id
    )


def discover_comparison_parts(
    config: dict[str, Any],
    doc_format: str,
) -> list[Path]:
    """최종 Test 실험의 분담 결과 디렉터리를 찾는다."""
    validate_comparison_config(config)

    if config["rag_comparison"]["split"] != "test":
        raise ValueError("분담 결과 병합은 Test 실험에서만 지원합니다.")

    if doc_format not in config["rag_comparison"]["doc_formats"]:
        raise ValueError("설정에 없는 문서 형식입니다.")

    parts_dir = get_output_dir(config, doc_format) / "parts"

    if not parts_dir.is_dir():
        raise FileNotFoundError(
            f"분담 결과 디렉터리가 없습니다: {parts_dir}"
        )

    part_dirs = sorted(
        path for path in parts_dir.iterdir()
        if path.is_dir()
    )

    if not part_dirs:
        raise ValueError("병합할 분담 결과가 없습니다.")

    for part_dir in part_dirs:
        for filename in ("metadata.json", "answers.jsonl"):
            path = part_dir / filename

            if not path.is_file():
                raise FileNotFoundError(
                    f"분담 결과 필수 파일이 없습니다: {path}"
                )

            if path.stat().st_size == 0:
                raise ValueError(
                    f"분담 결과 파일이 비어 있습니다: {path}"
                )

    return part_dirs


def validate_comparison_part_metadata(
    config: dict[str, Any],
    doc_format: str,
    part_dir: Path,
) -> dict[str, Any]:
    """분담 결과의 설정과 입력이 현재 실험과 일치하는지 검사한다."""
    metadata = read_json(part_dir / "metadata.json")

    if not isinstance(metadata, dict):
        raise ValueError(
            f"분담 메타데이터 형식이 잘못되었습니다: {part_dir}"
        )

    conditions = metadata.get("conditions")

    if not isinstance(conditions, list) or not conditions:
        raise ValueError(
            f"분담 실험 조건이 없습니다: {part_dir}"
        )

    condition_ids = []

    for condition in conditions:
        if (
            not isinstance(condition, dict)
            or not isinstance(condition.get("id"), str)
            or not condition["id"].strip()
        ):
            raise ValueError(
                f"분담 실험 조건 ID가 잘못되었습니다: {part_dir}"
            )

        condition_ids.append(condition["id"])

    selected_config = select_comparison_conditions(
        config,
        condition_ids,
    )

    expected_dir = get_partition_output_dir(
        selected_config,
        doc_format,
    )

    if part_dir.name != expected_dir.name:
        raise ValueError(
            f"분담 조건과 디렉터리 해시가 일치하지 않습니다: {part_dir}"
        )

    prepared = prepare_comparison(
        selected_config,
        doc_format,
    )

    expected_metadata = prepared["metadata"]

    if metadata != expected_metadata:
        different_fields = sorted(
            key
            for key in metadata.keys() | expected_metadata.keys()
            if (
                key not in metadata
                or key not in expected_metadata
                or metadata[key] != expected_metadata[key]
            )
        )

        raise ValueError(
            f"분담 메타데이터 불일치: {part_dir.name}, "
            f"fields={different_fields}"
        )

    return prepared


def collect_comparison_part_answers(
    config: dict[str, Any],
    doc_format: str,
    prepared: dict[str, Any],
    part_dirs: list[Path],
) -> list[dict[str, Any]]:
    """분담 답변의 완전성과 일치 여부를 검증하고 병합한다."""
    tasks = prepared["tasks"]
    metadata = prepared["metadata"]

    expected = {
        result_key(task): task
        for task in tasks
    }

    if len(expected) != len(tasks):
        raise ValueError("전체 실험 입력 키가 중복되었습니다.")

    model = metadata["generation"]["model"]
    answers_by_key = {}

    for part_dir in part_dirs:
        part_prepared = validate_comparison_part_metadata(
            config,
            doc_format,
            part_dir,
        )

        part_expected = {
            result_key(task): task
            for task in part_prepared["tasks"]
        }

        part_rows = read_jsonl(part_dir / "answers.jsonl")
        part_seen = set()

        for row in part_rows:
            key = result_key(row)

            if key not in part_expected:
                raise ValueError(
                    f"분담 조건에 없는 답변: {key}"
                )

            if key not in expected:
                raise ValueError(
                    f"전체 실험에 없는 답변: {key}"
                )

            if key in part_seen:
                raise ValueError(
                    f"분담 내부 중복 답변: {key}"
                )

            if key in answers_by_key:
                raise ValueError(
                    f"분담 간 중복 답변: {key}"
                )

            validate_saved_answer(
                row,
                part_expected[key],
                model,
            )

            validate_saved_answer(
                row,
                expected[key],
                model,
            )

            part_seen.add(key)
            answers_by_key[key] = row

        if part_seen != set(part_expected):
            missing = set(part_expected) - part_seen

            raise ValueError(
                f"분담 답변 생성 미완료: {part_dir.name}, "
                f"missing={len(missing)}"
            )

    if set(answers_by_key) != set(expected):
        missing = set(expected) - set(answers_by_key)

        raise ValueError(
            f"전체 분담 답변 누락: missing={len(missing)}"
        )

    if len(answers_by_key) != metadata["expected_row_count"]:
        raise ValueError("전체 병합 답변 개수가 일치하지 않습니다.")

    return [
        answers_by_key[result_key(task)]
        for task in tasks
    ]


def merge_comparison_parts(
    config: dict[str, Any],
    doc_format: str,
    prepared: dict[str, Any],
) -> list[dict[str, Any]]:
    """검증된 분담 답변을 전체 실험 결과로 저장한다."""
    import tempfile

    output_dir = get_output_dir(config, doc_format)

    metadata_path = output_dir / "metadata.json"
    answers_path = output_dir / "answers.jsonl"

    for path in (
        metadata_path,
        answers_path,
        output_dir / "evaluation",
    ):
        if path.exists():
            raise FileExistsError(
                f"기존 병합 또는 평가 결과가 있습니다: {path}"
            )

    part_dirs = discover_comparison_parts(
        config,
        doc_format,
    )

    rows = collect_comparison_part_answers(
        config,
        doc_format,
        prepared,
        part_dirs,
    )

    metadata = prepared["metadata"]

    # 병합 도중 공통 입력 파일이 변경되지 않았는지 확인한다.
    for relative_path, expected_hash in metadata[
        "input_file_hashes"
    ].items():
        if file_hash(PROJECT_ROOT / relative_path) != expected_hash:
            raise ValueError(
                f"실험 입력 파일이 변경되었습니다: {relative_path}"
            )

    with tempfile.TemporaryDirectory(
        prefix=".merge_",
        dir=output_dir,
    ) as temp_dir:
        staging = Path(temp_dir)

        staged_metadata = staging / "metadata.json"
        staged_answers = staging / "answers.jsonl"

        with staged_metadata.open("x", encoding="utf-8") as f:
            json.dump(
                metadata,
                f,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

        with staged_answers.open("x", encoding="utf-8") as f:
            for row in rows:
                f.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        allow_nan=False,
                    ) + "\n"
                )

        if read_json(staged_metadata) != metadata:
            raise ValueError("병합 메타데이터 저장 검증 실패")

        if read_jsonl(staged_answers) != rows:
            raise ValueError("병합 답변 저장 검증 실패")

        # 기존 결과를 덮어쓰지 않고 최종 파일을 생성한다.
        created_paths = []

        try:
            for source, target in (
                (staged_metadata, metadata_path),
                (staged_answers, answers_path),
            ):
                os.link(source, target)
                created_paths.append(target)

        except BaseException:
            for path in reversed(created_paths):
                path.unlink()
            raise

    print("Merged partitions:", len(part_dirs))
    print("Merged answers:", len(rows))
    print("Expected answers:", metadata["expected_row_count"])
    print("RAG COMPARISON MERGE COMPLETED")

    return rows


def run_comparison_generation(
    prepared: dict[str, Any],
    llm_client: Any,
    output_dir: Path,
    resume: bool = False,
    request_interval_seconds: float = 0,
    max_new_answers: int | None = None,
) -> list[dict[str, Any]]:
    """질문별 답변을 저장하고 중단 지점부터 재개한다."""
    tasks = prepared["tasks"]
    metadata = prepared["metadata"]

    if request_interval_seconds < 0:
        raise ValueError("요청 간격은 음수일 수 없습니다.")

    if max_new_answers is not None and max_new_answers <= 0:
        raise ValueError("최대 신규 답변 수는 양수여야 합니다.")

    if llm_client.model != metadata["generation"]["model"]:
        raise ValueError("실행 모델과 실험 설정이 다릅니다.")

    expected = {
        result_key(task): task
        for task in tasks
    }

    if len(expected) != len(tasks):
        raise ValueError("실험 입력 키가 중복되었습니다.")

    metadata_path = output_dir / "metadata.json"
    answers_path = output_dir / "answers.jsonl"

    rows = []
    completed = set()

    if resume:
        if not metadata_path.exists():
            raise FileNotFoundError("재개할 실험 메타데이터가 없습니다.")

        if read_json(metadata_path) != metadata:
            raise ValueError("기존 실험과 현재 실험 설정 또는 입력이 다릅니다.")

        if answers_path.exists():
            for row in read_jsonl(answers_path):
                key = result_key(row)

                if key not in expected:
                    raise ValueError(f"예상하지 못한 기존 답변: {key}")

                if key in completed:
                    raise ValueError(f"중복 기존 답변: {key}")

                validate_saved_answer(
                    row,
                    expected[key],
                    llm_client.model,
                )

                rows.append(row)
                completed.add(key)

    else:
        # 새 실험은 기존 결과를 덮어쓰지 않는다.
        output_dir.mkdir(parents=True, exist_ok=False)

        with metadata_path.open("x", encoding="utf-8") as f:
            json.dump(
                metadata,
                f,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

    new_count = 0
    last_api_finished = None

    with answers_path.open("a", encoding="utf-8") as f:
        for task in tasks:
            key = result_key(task)

            if key in completed:
                continue

            if (
                max_new_answers is not None
                and new_count >= max_new_answers
            ):
                break

            if task["chunks"] and last_api_finished is not None:
                elapsed = time.monotonic() - last_api_finished

                remaining = request_interval_seconds - elapsed

                if remaining > 0:
                    time.sleep(remaining)

            # API 오류는 정상 답변으로 저장하지 않고 실행을 중단한다.
            row = make_comparison_answer(task, llm_client)

            if row["api_called"]:
                last_api_finished = time.monotonic()

            line = json.dumps(
                row,
                ensure_ascii=False,
                allow_nan=False,
            )

            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

            rows.append(row)
            completed.add(key)
            new_count += 1

            print(
                f"[{len(completed)}/{len(tasks)}] "
                f"{task['condition_id']} "
                f"{task['qid']} 저장 완료",
                flush=True,
            )

    return rows



def evaluate_comparison(
    prepared: dict[str, Any],
    answer_rows: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    drug_names: list[str],
    patients_by_id: dict[str, dict[str, Any]],
    chunks_by_id: dict[str, dict[str, Any]],
    rx_spans: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """기존 공식 평가 함수를 재사용하여 조건별 답변을 평가한다."""
    from src.evaluation.evaluate_answers import evaluate_answers

    tasks = prepared["tasks"]
    metadata = prepared["metadata"]

    expected = {
        result_key(task): task
        for task in tasks
    }

    answers_by_key = {}

    for row in answer_rows:
        key = result_key(row)

        if key not in expected:
            raise ValueError(f"예상하지 못한 답변: {key}")

        if key in answers_by_key:
            raise ValueError(f"중복 답변: {key}")

        validate_saved_answer(
            row,
            expected[key],
            metadata["generation"]["model"],
        )

        answers_by_key[key] = row

    if set(answers_by_key) != set(expected):
        raise ValueError("전체 답변 생성이 완료되지 않았습니다.")

    expected_qids = {task["qid"] for task in tasks}

    evaluation_questions = [
        q for q in questions
        if q["qid"] in expected_qids
    ]

    if (
        len(evaluation_questions) != len(expected_qids)
        or {q["qid"] for q in evaluation_questions} != expected_qids
    ):
        raise ValueError("공식 평가 질문 집합이 일치하지 않습니다.")

    evaluated_rows = []
    summaries = {}

    for condition in metadata["conditions"]:
        condition_id = condition["id"]

        selected = [
            row for row in answer_rows
            if row["condition_id"] == condition_id
        ]

        if len(selected) != len(evaluation_questions):
            raise ValueError(f"조건별 답변 개수 불일치: {condition_id}")

        # 공식 평가 함수와의 호환을 위한 임시 K.
        # 전체 문서와 토큰 예산 조건의 실제 검색 K를 의미하지 않는다.
        evaluation_k = condition.get("k", 1)

        adapted_answers = [
            {
                "qid": row["qid"],
                "chunk_method": row["chunk_method"],
                "doc_format": row["doc_format"],
                "k": evaluation_k,
                "retrieved_chunk_ids": row["retrieved_chunk_ids"],
                "answer": row["answer"],
            }
            for row in selected
        ]

        result = evaluate_answers(
            questions=evaluation_questions,
            generated_answers=adapted_answers,
            drug_names=drug_names,
            patients_by_id=patients_by_id,
            chunks_by_id=chunks_by_id,
            rx_spans=rx_spans,
        )

        if len(result["summary"]) != 1:
            raise ValueError("공식 평가의 조건별 집계가 올바르지 않습니다.")

        selected_by_qid = {
            row["qid"]: row
            for row in selected
        }

        for row in result["rows"]:
            original = selected_by_qid[row["qid"]]

            # 임시 평가 키를 제거하고 실제 실험 조건을 복원한다.
            evaluated_rows.append({
                **row,
                "patient_id": original["patient_id"],
                "condition_id": condition_id,
                "selection_type": original["selection_type"],
                "k": original["k"],
                "token_budget": original["token_budget"],
            })

        summaries[condition_id] = {
            "chunk_method": condition["method"],
            "doc_format": metadata["doc_format"],
            "selection_type": condition["selection"],
            "k": condition.get("k"),
            "token_budget": condition.get("token_budget"),
            "answer_metrics": next(iter(result["summary"].values())),
        }

    keys = [result_key(row) for row in evaluated_rows]

    if len(keys) != len(set(keys)) or set(keys) != set(expected):
        raise ValueError("공식 답변 평가 결과의 키가 일치하지 않습니다.")

    return {
        "rows": evaluated_rows,
        "summary": summaries,
    }


def combine_comparison_results(
    config: dict[str, Any],
    prepared: dict[str, Any],
    answer_rows: list[dict[str, Any]],
    evaluated_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """기존 검색 지표와 실제 답변 평가 결과를 결합한다."""
    metadata = prepared["metadata"]

    # 생성 이후 검색 결과가 변경되지 않았는지 검사한다.
    for relative_path, expected_hash in metadata[
        "input_file_hashes"
    ].items():
        if file_hash(PROJECT_ROOT / relative_path) != expected_hash:
            raise ValueError(f"실험 입력 파일이 변경되었습니다: {relative_path}")

    source_paths = {
        get_retrieval_path(config, condition)
        for condition in metadata["conditions"]
    }

    sources = {
        path: read_jsonl(path)
        for path in sorted(source_paths)
    }

    retrieval_by_key = {}

    for condition in metadata["conditions"]:
        source_path = get_retrieval_path(config, condition)

        for row in sources[source_path]:
            if not matches_condition(
                row,
                condition,
                metadata["doc_format"],
            ):
                continue

            adapted = {
                **row,
                "condition_id": condition["id"],
                "selection_type": condition["selection"],
                "k": condition.get("k"),
                "token_budget": condition.get("token_budget"),
            }

            key = result_key(adapted)

            if key in retrieval_by_key:
                raise ValueError(f"중복 검색 평가 결과: {key}")

            retrieval_by_key[key] = adapted

    answers_by_key = {
        result_key(row): row
        for row in answer_rows
    }

    evaluated_by_key = {
        result_key(row): row
        for row in evaluated_rows
    }

    expected = {
        result_key(task)
        for task in prepared["tasks"]
    }

    if (
        len(answers_by_key) != len(answer_rows)
        or len(evaluated_by_key) != len(evaluated_rows)
        or set(retrieval_by_key) != expected
        or set(answers_by_key) != expected
        or set(evaluated_by_key) != expected
    ):
        raise ValueError("검색·생성·답변 평가 결과의 키가 일치하지 않습니다.")

    combined = []

    for task in prepared["tasks"]:
        key = result_key(task)

        retrieval = retrieval_by_key[key]
        answer = answers_by_key[key]
        evaluated = evaluated_by_key[key]

        if (
            retrieval["retrieved_chunk_ids"]
            != answer["retrieved_chunk_ids"]
        ):
            raise ValueError(f"검색 청크 순서 불일치: {key}")

        if (
            retrieval["retrieved_token_count"]
            != answer["retrieved_token_count"]
        ):
            raise ValueError(f"검색 토큰 수 불일치: {key}")

        if retrieval["has_distractor"] != evaluated["has_distractor"]:
            raise ValueError(f"Distractor 정보 불일치: {key}")

        if answer["answer"] != evaluated["generated_answer"]:
            raise ValueError(f"생성 답변 불일치: {key}")

        combined.append({
            **retrieval,
            **answer,
            **evaluated,
        })

    return combined


def summarize_comparison(
    combined_rows: list[dict[str, Any]],
    official_summaries: dict[str, Any],
) -> dict[str, Any]:
    """공식 답변 지표와 검색·API 효율 지표를 조건별로 집계한다."""
    from statistics import mean

    def mean_available(values):
        available = [
            value for value in values
            if value is not None
        ]
        return mean(available) if available else None

    summaries = {}

    for condition_id, official in official_summaries.items():
        rows = [
            row for row in combined_rows
            if row["condition_id"] == condition_id
        ]

        if not rows:
            raise ValueError(f"집계할 결과가 없습니다: {condition_id}")

        distractor_rows = [
            row for row in rows
            if row["has_distractor"]
        ]

        api_rows = [
            row for row in rows
            if row["api_called"]
        ]

        usage_summary = {}

        for field in (
            "prompt_token_count",
            "candidates_token_count",
            "thoughts_token_count",
            "cached_content_token_count",
            "total_token_count",
        ):
            values = [
                (row["api_usage"] or {}).get(field)
                for row in api_rows
            ]

            available = [
                value for value in values
                if value is not None
            ]

            usage_summary[field] = {
                "observed_count": len(available),
                "missing_count": len(values) - len(available),
                "mean": mean_available(values),
                "observed_total": (
                    sum(available) if available else None
                ),
            }

        summaries[condition_id] = {
            **official,
            "n": len(rows),
            "retrieval_metrics": {
                "evidence_recall": mean(
                    row["evidence_recall"] for row in rows
                ),
                "relation_complete": mean(
                    row["relation_complete"] for row in rows
                ),
                "relation_complete_no_date": mean(
                    row["relation_complete_no_date"] for row in rows
                ),
                "rx_evidence_complete": mean(
                    row["rx_evidence_complete"] for row in rows
                ),
                "distractor_contamination": mean_available([
                    row["distractor_contamination"]
                    for row in distractor_rows
                ]),
                "mean_retrieved_tokens": mean(
                    row["retrieved_token_count"] for row in rows
                ),
                "mean_retrieved_chunks": mean(
                    row["retrieved_chunk_count"] for row in rows
                ),
            },
            "api_metrics": {
                "called_count": len(api_rows),
                "skipped_count": len(rows) - len(api_rows),
                "recorded_attempt_count": sum(
                    row["api_attempt_count"] for row in rows
                ),
                "mean_elapsed_seconds": mean_available([
                    row["api_elapsed_seconds"]
                    for row in api_rows
                ]),
                "usage": usage_summary,
            },
        }

    return summaries


def save_comparison_evaluation(
    output_dir: Path,
    evaluated_rows: list[dict[str, Any]],
    combined_rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    """공식 답변 평가 및 비교 실험 결과를 저장한다."""
    import tempfile

    if not evaluated_rows or not combined_rows or not summary:
        raise ValueError("저장할 평가 결과가 없습니다.")

    evaluated_keys = [
        result_key(row) for row in evaluated_rows
    ]

    combined_keys = [
        result_key(row) for row in combined_rows
    ]

    if (
        len(evaluated_keys) != len(set(evaluated_keys))
        or len(combined_keys) != len(set(combined_keys))
        or set(evaluated_keys) != set(combined_keys)
    ):
        raise ValueError("평가 결과의 키가 일치하지 않습니다.")

    # 평가 결과는 답변 원본과 분리하여 저장한다.
    evaluation_dir = output_dir / "evaluation"

    if evaluation_dir.exists():
        raise FileExistsError(
            f"기존 평가 결과가 있습니다: {evaluation_dir}"
        )

    # 임시 디렉터리에 모두 저장한 뒤 최종 경로로 이동한다.
    with tempfile.TemporaryDirectory(
        prefix=".evaluation_",
        dir=output_dir,
    ) as temp_dir:
        staging = Path(temp_dir) / "evaluation"
        staging.mkdir()

        for filename, rows in (
            ("answer_eval.jsonl", evaluated_rows),
            ("combined_results.jsonl", combined_rows),
        ):
            with (staging / filename).open(
                "x", encoding="utf-8"
            ) as f:
                for row in rows:
                    f.write(
                        json.dumps(
                            row,
                            ensure_ascii=False,
                            allow_nan=False,
                        ) + "\n"
                    )

        with (staging / "summary.json").open(
            "x", encoding="utf-8"
        ) as f:
            json.dump(
                summary,
                f,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

        staging.rename(evaluation_dir)


def run_comparison_evaluation(config, prepared, output_dir):
    """저장된 답변을 공식 평가 코드로 평가한다."""
    from src.evaluation.evaluate_answers import load_drug_names
    from src.evaluation.evaluate_retrieval import load_rx_spans

    metadata = prepared["metadata"]

    if read_json(output_dir / "metadata.json") != metadata:
        raise ValueError("실험 메타데이터 불일치")

    answer_rows = read_jsonl(output_dir / "answers.jsonl")

    if len(answer_rows) != metadata["expected_row_count"]:
        raise ValueError("전체 답변 생성이 완료되지 않았습니다.")

    paths = config["paths"]

    questions = read_jsonl(
        PROJECT_ROOT / paths["questions"]
    )

    drug_names = load_drug_names(
        str(PROJECT_ROOT / paths["drug_list"])
    )

    patients_by_id = {
        row["patient_id"]: row
        for row in read_jsonl(
            PROJECT_ROOT / paths["patients"]
        )
    }

    rx_spans = load_rx_spans(
        read_jsonl(PROJECT_ROOT / paths["record_spans"])
    )

    chunks_by_id = {}

    for method in {
        condition["method"]
        for condition in metadata["conditions"]
    }:
        path = get_chunk_dir(config, method) / "chunks.json"

        chunk_map = load_chunk_map(path, method)

        if chunks_by_id.keys() & chunk_map.keys():
            raise ValueError("청크 ID 중복")

        chunks_by_id.update(chunk_map)

    evaluated = evaluate_comparison(
        prepared=prepared,
        answer_rows=answer_rows,
        questions=questions,
        drug_names=drug_names,
        patients_by_id=patients_by_id,
        chunks_by_id=chunks_by_id,
        rx_spans=rx_spans,
    )

    combined = combine_comparison_results(
        config,
        prepared,
        answer_rows,
        evaluated["rows"],
    )

    summary = summarize_comparison(
        combined,
        evaluated["summary"],
    )

    save_comparison_evaluation(
        output_dir,
        evaluated["rows"],
        combined,
        summary,
    )

    print("RAG COMPARISON EVALUATION COMPLETED")

    return summary


def main() -> None:
    """RAG 비교 실험의 답변 생성 실행 진입점."""
    import argparse
    import math

    from src.retrieval.gemini_client import GeminiClient

    parser = argparse.ArgumentParser(
        description="저장된 검색 결과 기반 RAG 비교 실험"
    )

    parser.add_argument(
        "--doc-format",
        choices=["narrative", "table"],
        default="narrative",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--max-new-answers",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--request-interval",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--evaluate-only",
        action="store_true",
    )

    parser.add_argument(
        "--merge-parts",
        action="store_true",
        help="최종 Test 분담 답변 검증 및 병합",
    )

    experiment_group = parser.add_mutually_exclusive_group()

    experiment_group.add_argument(
        "--additional",
        action="store_true",
        help="추가 RAG Validation 비교 실험 실행",
    )

    experiment_group.add_argument(
        "--final",
        action="store_true",
        help="최종 RAG Test 비교 실험 실행",
    )

    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="실행할 최종 Test 조건 ID 목록",
    )

    args = parser.parse_args()

    if args.merge_parts:
        if not args.final:
            parser.error(
                "--merge-parts는 --final과 함께 사용해야 합니다."
            )

        if (
            args.conditions is not None
            or args.evaluate_only
            or args.resume
            or args.dry_run
            or args.max_new_answers is not None
            or args.request_interval is not None
        ):
            parser.error(
                "--merge-parts는 답변 생성 및 평가 옵션과 "
                "함께 사용할 수 없습니다."
            )

    if args.conditions is not None and not args.final:
        parser.error("--conditions는 --final과 함께 사용해야 합니다.")

    if args.conditions is not None and args.evaluate_only:
        parser.error(
            "최종 평가는 분담 답변을 병합한 뒤 전체 조건으로 실행합니다."
        )

    if (
        args.max_new_answers is not None
        and args.max_new_answers <= 0
    ):
        parser.error("--max-new-answers는 양수여야 합니다.")

    if args.request_interval is not None:
        if (
            not math.isfinite(args.request_interval)
            or args.request_interval <= 0
        ):
            parser.error("--request-interval은 유한한 양수여야 합니다.")

    config = load_config()

    if args.additional:
        config["rag_comparison"] = config["rag_comparison_additional"]

    elif args.final:
        config["rag_comparison"] = config["rag_comparison_final"]

    if args.conditions is not None:
        config = select_comparison_conditions(
            config,
            args.conditions,
        )

    prepared = prepare_comparison(
        config,
        args.doc_format,
    )

    metadata = prepared["metadata"]
    output_dir = get_output_dir(config, args.doc_format)

    if args.conditions is not None:
        selected_ids = [
            condition["id"]
            for condition in metadata["conditions"]
        ]

        output_dir = get_partition_output_dir(
            config,
            args.doc_format,
        )

        print("Selected conditions:", ", ".join(selected_ids))

    print("Model:", config["generation"]["model"])
    print("Split:", metadata["split"])
    print("Document format:", args.doc_format)
    print("Questions:", metadata["question_count"])
    print("Conditions:", metadata["condition_count"])
    print("Expected rows:", metadata["expected_row_count"])
    print("Output directory:", output_dir)

    # Dry-run에서는 API 객체와 결과 파일을 생성하지 않는다.
    if args.dry_run:
        print("RAG COMPARISON DRY RUN PASSED")
        return

    if args.merge_parts:
        merge_comparison_parts(
            config,
            args.doc_format,
            prepared,
        )
        return

    if args.evaluate_only:
        run_comparison_evaluation(
            config,
            prepared,
            output_dir,
        )
        return

    # 실제 호출 전 사용자가 확인한 요청 간격을 명시해야 한다.
    if args.request_interval is None:
        parser.error(
            "실제 API 호출에는 --request-interval이 필요합니다."
        )

    if not args.resume and output_dir.exists():
        raise FileExistsError(
            f"기존 실험 결과가 있습니다: {output_dir}"
        )

    client = GeminiClient(config["generation"])

    rows = run_comparison_generation(
        prepared=prepared,
        llm_client=client,
        output_dir=output_dir,
        resume=args.resume,
        request_interval_seconds=args.request_interval,
        max_new_answers=args.max_new_answers,
    )

    print("\nSaved answers:", len(rows))
    print("Expected answers:", metadata["expected_row_count"])

    if len(rows) == metadata["expected_row_count"]:
        print("RAG COMPARISON GENERATION COMPLETED")
    else:
        print("RAG COMPARISON PARTIALLY COMPLETED")
        print("--resume 옵션으로 이어서 실행할 수 있습니다.")


if __name__ == "__main__":
    main()
