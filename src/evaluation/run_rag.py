"""
RAG 답변 생성 및 결과 저장 모듈.

검색된 청크를 기반으로 생성한 답변을
팀에서 합의한 JSONL 형식으로 저장한다.
"""

import json
from pathlib import Path
from typing import Any, Callable

from src.retrieval.generate_answer import generate_answer


def make_answer_row(
    qid: str,
    chunk_method: str,
    doc_format: str,
    k: int,
    retrieved_chunks: list[dict[str, Any]],
    answer: str,
) -> dict[str, Any]:
    """RAG 답변을 평가용 결과 형식으로 변환한다."""

    return {
        "qid": qid,
        "chunk_method": chunk_method,
        "doc_format": doc_format,
        "k": k,
        "retrieved_chunk_ids": [
            chunk["chunk_id"] for chunk in retrieved_chunks
        ],
        "answer": answer,
    }


def save_answer_results(
    rows: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    """RAG 답변 결과를 UTF-8 JSONL 파일로 저장한다."""

    output_path = Path(output_path)

    # 결과 저장 폴더가 없으면 생성한다.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 한 줄에 하나의 답변 결과를 저장한다.
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def run_rag_question(
    question: dict[str, Any],
    search_fn: Callable,
    llm_fn: Callable[[str], str],
    chunk_method: str,
    doc_format: str,
    k: int,
) -> dict[str, Any]:
    """질문 하나에 대해 검색부터 평가용 답변 생성까지 수행한다."""

    # 검색에는 질문 텍스트와 환자 ID만 전달한다.
    search_input = {
        "question": question["question"],
        "patient_id": question["patient_id"],
    }

    # 지정한 Top-K로 검색한다.
    retrieved_chunks = search_fn(search_input, k)

    # 평가용 프롬프트로 답변을 생성한다.
    result = generate_answer(
        question=question["question"],
        retrieved_chunks=retrieved_chunks,
        llm_fn=llm_fn,
        mode="evaluation",
    )

    # 팀에서 합의한 JSONL 출력 형식으로 변환한다.
    return make_answer_row(
        qid=question["qid"],
        chunk_method=chunk_method,
        doc_format=doc_format,
        k=k,
        retrieved_chunks=retrieved_chunks,
        answer=result["answer"],
    )


def run_rag_questions(
    questions: list[dict[str, Any]],
    search_fn: Callable,
    llm_fn: Callable[[str], str],
    chunk_method: str,
    doc_format: str,
    k: int,
    output_path: str | Path,
    resume: bool = False,
) -> list[dict[str, Any]]:
    """여러 질문의 답변을 저장하며, 필요하면 중단 지점부터 재개한다."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    completed_qids = set()

    # 현재 실험에서 사용할 질문 ID를 확인한다.
    question_qids = {
        question["qid"] for question in questions
    }

    # 입력 질문에 중복 qid가 있는지 확인한다.
    if len(question_qids) != len(questions):
        raise ValueError("입력 질문에 중복 qid가 있습니다.")

    # 이어서 실행할 때 기존 결과를 불러온다.
    if resume and output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                row = json.loads(line)

                # 다른 실험 조건의 결과가 섞이지 않도록 확인한다.
                if (
                    row["chunk_method"] != chunk_method
                    or row["doc_format"] != doc_format
                    or row["k"] != k
                ):
                    raise ValueError("기존 결과 파일의 실험 조건이 다릅니다.")

                # 기존 결과가 현재 실험의 질문에 해당하는지 확인한다.
                if row["qid"] not in question_qids:
                    raise ValueError(
                        "기존 결과 파일에 현재 실험에 포함되지 않은 qid가 있습니다."
                    )

                if row["qid"] in completed_qids:
                    raise ValueError("기존 결과 파일에 중복 qid가 있습니다.")

                rows.append(row)
                completed_qids.add(row["qid"])

    # 새 실험은 덮어쓰고, 이어서 실행할 때는 기존 파일에 추가한다.
    file_mode = "a" if resume else "w"

    with output_path.open(file_mode, encoding="utf-8") as f:
        for question in questions:
            if question["qid"] in completed_qids:
                continue

            row = run_rag_question(
                question=question,
                search_fn=search_fn,
                llm_fn=llm_fn,
                chunk_method=chunk_method,
                doc_format=doc_format,
                k=k,
            )

            rows.append(row)
            completed_qids.add(row["qid"])

            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    return rows


def run_rag_experiment(
    llm_fn: Callable[[str], str],
    chunk_method: str,
    doc_format: str,
    k: int,
    output_path: str | Path | None = None,
    resume: bool = False,
    split: str = "all",
) -> list[dict[str, Any]]:
    """실제 FAISS 검색과 평가용 RAG 답변 생성을 연결한다."""

    from src.evaluation.run_evaluation import (
        AVAILABLE_SPLITS,
        load_config,
        load_search_index,
        create_search_fn,
        filter_questions_by_split,
    )

    # 프로젝트 공통 설정을 불러온다.
    config = load_config()

    # 설정에 정의된 청킹 방법(src/chunking/registry.py)과 Top-K 후보를 확인한다.
    from src.chunking.registry import available_chunk_methods

    chunk_methods = available_chunk_methods(config)

    if chunk_method not in chunk_methods:
        raise ValueError("설정에 없는 청킹 방법입니다.")

    if doc_format not in ("table", "narrative"):
        raise ValueError("doc_format은 table 또는 narrative여야 합니다.")

    top_k_candidates = config["retrieval"]["top_k_candidates"]

    if k not in top_k_candidates:
        raise ValueError("설정에 없는 Top-K 값입니다.")

    if split not in AVAILABLE_SPLITS:
        raise ValueError(
            "split은 all, train, val, test 중 하나여야 합니다."
        )

    # 검색 평가와 동일한 최대 Top-K를 사용한다.
    max_k = max(top_k_candidates)

    # 출력 경로를 지정하지 않으면 확장 실험 전용 경로를 사용한다.
    project_root = Path(__file__).resolve().parents[2]

    if output_path is None:
        results_dir = (
            project_root / config["paths"]["experiment_results_dir"]
        )

        output_path = (
            results_dir
            / "rag"
            / split
            / f"{chunk_method}_{doc_format}_k{k}.jsonl"
        )

    # 질문 파일 경로는 공통 설정에서 가져온다.
    questions_path = project_root / config["paths"]["questions"]

    # 평가 질문만 불러온다. 정답 파일은 읽지 않는다.
    questions = []

    with questions_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                question = json.loads(line)

                # 검색과 생성에 필요한 정보만 유지한다.
                questions.append({
                    "qid": question["qid"],
                    "patient_id": question["patient_id"],
                    "question": question["question"],
                })

    # 지정한 환자 Split에 해당하는 질문만 선택한다.
    questions = filter_questions_by_split(
        questions,
        split=split,
    )

    # 실제 FAISS 인덱스와 청크를 불러온다.
    index, chunks = load_search_index(chunk_method)

    # KURE-v1 모델을 한 번만 불러온다.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        config["retrieval"]["embedding_model"]
    )

    # 기존 검색 평가 코드의 검색 함수를 재사용한다.
    base_search_fn = create_search_fn(
        model=model,
        index=index,
        chunks=chunks,
        doc_format=doc_format,
    )

    def search_fn(
        question: dict[str, Any],
        top_k: int,
    ) -> list[dict[str, Any]]:
        # 검색 평가와 동일하게 최대 K로 검색한 후 잘라서 사용한다.
        retrieved_chunks = base_search_fn(question, max_k)
        return retrieved_chunks[:top_k]

    # 선택한 Split의 질문에 대해 검색 및 답변을 생성한다.
    return run_rag_questions(
        questions=questions,
        search_fn=search_fn,
        llm_fn=llm_fn,
        chunk_method=chunk_method,
        doc_format=doc_format,
        k=k,
        output_path=output_path,
        resume=resume,
    )

