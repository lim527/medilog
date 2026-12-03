"""
동일 토큰 예산 기반 검색 평가 실행 모듈.

동일 환자·문서 형식의 전체 청크를 유사도 순으로 검색한 후,
토큰 예산별 prefix 정책을 적용하여 검색 성능을 평가한다.

기존 Top-K 검색 평가 및 답변 평가 결과와 별도로 관리한다.
정답 및 근거 정보는 평가 단계에서만 사용한다.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from sentence_transformers import SentenceTransformer

from src.chunking.registry import fixed_chunk_methods

from src.evaluation.run_evaluation import (
    PROJECT_ROOT,
    DOC_FORMATS,
    load_config,
    load_evaluation_data,
    load_search_index,
    create_search_fn,
)

from src.evaluation.evaluate_retrieval import (
    compute_recall_at_k,
    compute_relation_completeness,
    compute_distractor_contamination,
    compute_retrieved_context_token_count,
    is_hard_question,
)

from src.retrieval.build_indexes import (
    load_records,
    compute_dataset_hash,
)

from src.preprocess.split_dataset import (
    load_splits,
    check_splits,
)

from src.retrieval.token_budget import (
    select_chunks_within_budget,
)


# 기본 평가 split은 Validation으로 유지한다.
EVALUATION_SPLIT = "val"
AVAILABLE_SPLITS = ("val", "test")

# 기존 Top-K 결과와 구분되는 고유 키를 사용한다.
RESULT_KEY_FIELDS = (
    "qid",
    "chunk_method",
    "doc_format",
    "token_budget",
)


def validate_token_budget_config(
    config: dict[str, Any],
) -> tuple[list[int], str]:
    """토큰 예산 후보와 선택 정책을 검증한다."""

    retrieval_config = config["retrieval"]

    budgets = retrieval_config["token_budget_candidates"]
    policy = retrieval_config["token_budget_policy"]

    if not isinstance(budgets, list) or not budgets:
        raise ValueError(
            "토큰 예산 후보는 비어 있지 않은 리스트여야 합니다."
        )

    for budget in budgets:
        if (
            not isinstance(budget, int)
            or isinstance(budget, bool)
            or budget <= 0
        ):
            raise ValueError(
                f"유효하지 않은 토큰 예산: {budget!r}"
            )

    if len(budgets) != len(set(budgets)):
        raise ValueError(
            "중복된 토큰 예산 후보가 있습니다."
        )

    if budgets != sorted(budgets):
        raise ValueError(
            "토큰 예산 후보는 오름차순이어야 합니다."
        )

    if policy != "prefix":
        raise ValueError(
            f"지원하지 않는 토큰 예산 정책: {policy}"
        )

    return list(budgets), policy


def get_token_budget_output_dir(
    config: dict[str, Any],
    split: str = EVALUATION_SPLIT,
) -> Path:
    """선택한 split의 토큰 예산 실험 저장 경로를 반환한다."""

    if split not in AVAILABLE_SPLITS:
        raise ValueError(
            f"지원하지 않는 split입니다: {split}"
        )

    return (
        PROJECT_ROOT
        / config["paths"]["experiment_results_dir"]
        / "token_budget"
        / split
    )


def build_candidate_groups(
    chunks: list[dict[str, Any]],
    chunk_method: str,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """청크를 환자와 문서 형식별로 분류한다."""

    groups = defaultdict(list)
    seen_ids = set()

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]
        patient_id = chunk["patient_id"]
        document_id = chunk["document_id"]

        if chunk_id in seen_ids:
            raise ValueError(
                f"중복된 청크 ID: {chunk_id}"
            )

        seen_ids.add(chunk_id)

        if chunk["chunk_method"] != chunk_method:
            raise ValueError(
                f"청킹 방법 불일치: {chunk_id}"
            )

        doc_format = document_id.rsplit("-", 1)[-1]

        if doc_format not in DOC_FORMATS:
            raise ValueError(
                f"지원하지 않는 문서 형식: {document_id}"
            )

        if document_id != f"{patient_id}-{doc_format}":
            raise ValueError(
                f"환자 ID와 문서 ID 불일치: {chunk_id}"
            )

        groups[(patient_id, doc_format)].append(chunk)

    return dict(groups)


def validate_ranked_candidates(
    ranked_chunks: list[dict[str, Any]],
    expected_chunks: list[dict[str, Any]],
) -> None:
    """검색 결과가 전체 후보를 정확히 포함하는지 검증한다."""

    expected_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in expected_chunks
    }

    ranked_ids = [
        chunk["chunk_id"]
        for chunk in ranked_chunks
    ]

    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError(
            "검색 결과에 중복 청크가 있습니다."
        )

    if set(ranked_ids) != set(expected_by_id):
        raise ValueError(
            "전체 검색 후보와 반환된 청크가 일치하지 않습니다."
        )

    # 검색 과정에서 score가 추가될 수 있으므로
    # 기존 청크의 필드와 값이 유지되는지 확인한다.
    for chunk in ranked_chunks:

        original = expected_by_id[chunk["chunk_id"]]

        for key, value in original.items():

            if key not in chunk or chunk[key] != value:
                raise ValueError(
                    f"검색 과정에서 청크가 변경되었습니다: "
                    f"{chunk['chunk_id']}, {key}"
                )


def evaluate_budget_question(
    question: dict[str, Any],
    ranked_chunks: list[dict[str, Any]],
    token_budgets: list[int],
    policy: str,
    chunk_method: str,
    doc_format: str,
    rx_spans: dict[str, Any],
) -> list[dict[str, Any]]:
    """한 질문의 전체 검색 순위를 토큰 예산별로 평가한다."""

    if doc_format not in DOC_FORMATS:
        raise ValueError(
            f"지원하지 않는 문서 형식: {doc_format}"
        )

    patient_id = question["patient_id"]

    expected_document_id = (
        f"{patient_id}-{doc_format}"
    )

    # 검색 결과가 동일 환자·문서 형식·청킹 방법인지 확인한다.
    for chunk in ranked_chunks:

        if chunk["patient_id"] != patient_id:
            raise ValueError(
                f"다른 환자의 청크가 검색되었습니다: "
                f"{chunk['chunk_id']}"
            )

        if chunk["document_id"] != expected_document_id:
            raise ValueError(
                f"다른 문서의 청크가 검색되었습니다: "
                f"{chunk['chunk_id']}"
            )

        if chunk["chunk_method"] != chunk_method:
            raise ValueError(
                f"다른 청킹 방법의 청크가 검색되었습니다: "
                f"{chunk['chunk_id']}"
            )

    rows = []
    previous_ids = []

    # 어려운 질문 여부와 distractor 여부는 평가에서만 사용한다.
    hard = int(
        is_hard_question(question, doc_format)
    )

    has_distractor = int(
        bool(question["distractor_rx_ids"])
    )

    for budget in token_budgets:

        selected = select_chunks_within_budget(
            ranked_chunks,
            token_budget=budget,
            policy=policy,
        )

        selected_ids = [
            chunk["chunk_id"]
            for chunk in selected
        ]

        retrieved_count = len(selected)

        retrieved_tokens = (
            compute_retrieved_context_token_count(
                selected
            )
        )

        # 토큰 예산 초과 여부를 검증한다.
        if retrieved_tokens > budget:
            raise ValueError(
                f"토큰 예산 초과: {question['qid']}"
            )

        # 선택 결과가 전체 검색 순위의 prefix인지 확인한다.
        expected_prefix = [
            chunk["chunk_id"]
            for chunk in ranked_chunks[:retrieved_count]
        ]

        if selected_ids != expected_prefix:
            raise ValueError(
                f"검색 순위가 보존되지 않았습니다: "
                f"{question['qid']}"
            )

        # 예산이 증가하면 이전 예산의 선택 결과가 유지되어야 한다.
        if selected_ids[:len(previous_ids)] != previous_ids:
            raise ValueError(
                f"예산 증가에 따른 prefix 유지 실패: "
                f"{question['qid']}"
            )

        previous_ids = selected_ids

        # 기존 공식 평가 함수를 재사용한다.
        # k에는 선택된 청크 수를 전달한다.
        # 빈 검색 결과도 fmt를 명시하여 평가한다.
        evidence_recall = int(
            compute_recall_at_k(
                selected,
                question,
                retrieved_count,
                fmt=doc_format,
            )
        )

        relation_complete = int(
            compute_relation_completeness(
                selected,
                question,
                fmt=doc_format,
            )
        )

        relation_complete_no_date = int(
            compute_relation_completeness(
                selected,
                question,
                fmt=doc_format,
                exclude_date=True,
            )
        )

        rx_evidence_complete = int(
            compute_relation_completeness(
                selected,
                question,
                fmt=doc_format,
                which="rx",
            )
        )

        distractor_contamination = int(
            compute_distractor_contamination(
                selected,
                question,
                rx_spans,
            )
        )

        rows.append({
            "qid": question["qid"],
            "patient_id": patient_id,
            "question_type": question["question_type"],
            "chunk_method": chunk_method,
            "doc_format": doc_format,
            "token_budget": budget,
            "hard": hard,
            "has_distractor": has_distractor,
            "retrieved_chunk_ids": selected_ids,
            "retrieved_token_count": retrieved_tokens,
            "retrieved_chunk_count": retrieved_count,
            "budget_utilization": retrieved_tokens / budget,
            "evidence_recall": evidence_recall,
            "relation_complete": relation_complete,
            "relation_complete_no_date": relation_complete_no_date,
            "rx_evidence_complete": rx_evidence_complete,
            "distractor_contamination": distractor_contamination,
        })

    return rows


def compute_budget_metric_means(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """토큰 예산 조건의 검색 성능과 효율성 지표를 집계한다."""

    if not rows:
        raise ValueError(
            "집계할 평가 결과가 없습니다."
        )

    # 혼입률은 distractor가 있는 질문만 분모로 사용한다.
    with_distractor = [
        row for row in rows
        if row["has_distractor"]
    ]

    # 빈 검색 결과도 전체 질문의 분모에 포함한다.
    empty_count = sum(
        row["retrieved_chunk_count"] == 0
        for row in rows
    )

    return {
        "evidence_recall": round(
            mean(
                row["evidence_recall"]
                for row in rows
            ),
            4,
        ),
        "relation_complete": round(
            mean(
                row["relation_complete"]
                for row in rows
            ),
            4,
        ),
        "relation_complete_no_date": round(
            mean(
                row["relation_complete_no_date"]
                for row in rows
            ),
            4,
        ),
        "rx_evidence_complete": round(
            mean(
                row["rx_evidence_complete"]
                for row in rows
            ),
            4,
        ),
        "distractor_contamination": (
            round(
                mean(
                    row["distractor_contamination"]
                    for row in with_distractor
                ),
                4,
            )
            if with_distractor
            else None
        ),
        "retrieved_token_count": round(
            mean(
                row["retrieved_token_count"]
                for row in rows
            ),
            1,
        ),
        "retrieved_chunk_count": round(
            mean(
                row["retrieved_chunk_count"]
                for row in rows
            ),
            2,
        ),
        "budget_utilization": round(
            mean(
                row["budget_utilization"]
                for row in rows
            ),
            4,
        ),
        "empty_retrieval_count": empty_count,
        "empty_retrieval_rate": round(
            empty_count / len(rows),
            4,
        ),
    }


def summarize_budget_rows(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """청킹 방법·문서 형식·토큰 예산별 결과를 집계한다."""

    grouped = defaultdict(list)

    for row in rows:

        key = (
            row["chunk_method"],
            row["doc_format"],
            row["token_budget"],
        )

        grouped[key].append(row)

    summary = {}

    for key, group_rows in sorted(grouped.items()):

        hard_rows = [
            row for row in group_rows
            if row["hard"]
        ]

        summary[key] = {
            "n": len(group_rows),
            "n_hard": len(hard_rows),
            "n_with_distractor": sum(
                row["has_distractor"]
                for row in group_rows
            ),
            "all": compute_budget_metric_means(
                group_rows
            ),
            "hard": (
                compute_budget_metric_means(
                    hard_rows
                )
                if hard_rows
                else None
            ),
        }

    return summary


def validate_budget_results(
    rows: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    chunk_methods: list[str],
    doc_formats: list[str],
    token_budgets: list[int],
) -> None:
    """전체 토큰 예산 실험 결과의 무결성을 검증한다."""

    questions_by_id = {
        question["qid"]: question
        for question in questions
    }

    if not questions:
        raise ValueError(
            "평가 질문이 없습니다."
        )

    if len(questions_by_id) != len(questions):
        raise ValueError(
            "평가 질문에 중복 qid가 있습니다."
        )

    # 모든 질문·방법·형식·예산 조합이 존재해야 한다.
    expected_keys = {
        (
            question["qid"],
            method,
            doc_format,
            budget,
        )
        for question in questions
        for method in chunk_methods
        for doc_format in doc_formats
        for budget in token_budgets
    }

    expected_count = (
        len(questions)
        * len(chunk_methods)
        * len(doc_formats)
        * len(token_budgets)
    )

    if len(expected_keys) != expected_count:
        raise ValueError(
            "실험 조건에 중복된 값이 있습니다."
        )

    actual_keys = [
        tuple(
            row[field]
            for field in RESULT_KEY_FIELDS
        )
        for row in rows
    ]

    key_counts = Counter(actual_keys)

    duplicates = [
        key
        for key, count in key_counts.items()
        if count > 1
    ]

    if duplicates:
        raise ValueError(
            f"중복된 평가 결과 키: {duplicates[:5]}"
        )

    actual_key_set = set(actual_keys)

    missing = expected_keys - actual_key_set
    unexpected = actual_key_set - expected_keys

    if missing or unexpected:
        raise ValueError(
            f"평가 결과 조합 불일치: "
            f"누락={len(missing)}, "
            f"예상 외={len(unexpected)}"
        )

    if len(rows) != expected_count:
        raise ValueError(
            f"평가 결과 행 수 불일치: "
            f"{len(rows)} != {expected_count}"
        )

    binary_fields = (
        "hard",
        "has_distractor",
        "evidence_recall",
        "relation_complete",
        "relation_complete_no_date",
        "rx_evidence_complete",
        "distractor_contamination",
    )

    metric_fields = (
        "evidence_recall",
        "relation_complete",
        "relation_complete_no_date",
        "rx_evidence_complete",
        "distractor_contamination",
    )

    ranking_groups = defaultdict(list)

    for row in rows:

        qid = row["qid"]
        question = questions_by_id[qid]

        # 기존 Top-K 결과와 혼동되지 않도록 한다.
        if "k" in row:
            raise ValueError(
                f"토큰 예산 결과에 k 필드가 있습니다: {qid}"
            )

        # 질문 정보가 원본 평가 질문과 일치해야 한다.
        if row["patient_id"] != question["patient_id"]:
            raise ValueError(
                f"환자 ID 불일치: {qid}"
            )

        if row["question_type"] != question["question_type"]:
            raise ValueError(
                f"질문 유형 불일치: {qid}"
            )

        expected_hard = int(
            is_hard_question(
                question,
                row["doc_format"],
            )
        )

        if row["hard"] != expected_hard:
            raise ValueError(
                f"Hard 여부 불일치: {qid}"
            )

        expected_distractor = int(
            bool(question["distractor_rx_ids"])
        )

        if row["has_distractor"] != expected_distractor:
            raise ValueError(
                f"Distractor 여부 불일치: {qid}"
            )

        # 공식 이진 평가 지표의 값 범위를 확인한다.
        for field in binary_fields:

            value = row[field]

            if type(value) is not int or value not in (0, 1):
                raise ValueError(
                    f"잘못된 이진 지표: {qid}, {field}"
                )

        ids = row["retrieved_chunk_ids"]
        count = row["retrieved_chunk_count"]
        tokens = row["retrieved_token_count"]
        budget = row["token_budget"]
        utilization = row["budget_utilization"]

        if not isinstance(ids, list):
            raise ValueError(
                f"청크 ID 목록 형식 오류: {qid}"
            )

        if any(
            not isinstance(chunk_id, str)
            or not chunk_id.strip()
            for chunk_id in ids
        ):
            raise ValueError(
                f"잘못된 청크 ID: {qid}"
            )

        if len(ids) != len(set(ids)):
            raise ValueError(
                f"중복 검색 청크: {qid}"
            )

        if type(count) is not int or count != len(ids):
            raise ValueError(
                f"검색 청크 수 불일치: {qid}"
            )

        if type(tokens) is not int or not 0 <= tokens <= budget:
            raise ValueError(
                f"검색 토큰 수 오류: {qid}"
            )

        if not 0 <= utilization <= 1:
            raise ValueError(
                f"토큰 예산 사용률 범위 오류: {qid}"
            )

        if abs(utilization - tokens / budget) > 1e-12:
            raise ValueError(
                f"토큰 예산 사용률 불일치: {qid}"
            )

        # 선택된 청크는 각각 양의 토큰 수를 가진다.
        if count > 0 and tokens < count:
            raise ValueError(
                f"검색 청크 수와 토큰 수 불일치: {qid}"
            )

        # 빈 검색 결과는 모든 검색 지표가 0이어야 한다.
        if count == 0:

            if tokens != 0 or utilization != 0:
                raise ValueError(
                    f"빈 검색의 토큰 수 오류: {qid}"
                )

            if any(
                row[field] != 0
                for field in metric_fields
            ):
                raise ValueError(
                    f"빈 검색의 평가 지표 오류: {qid}"
                )

        # 관계 완전성이 충족되면 정답 값도 검색되어야 한다.
        if (
            row["relation_complete"]
            > row["evidence_recall"]
        ):
            raise ValueError(
                f"관계 완전성과 Recall 불일치: {qid}"
            )

        # 날짜 제외 관계 완전성은 공식 관계 완전성 이상이다.
        if (
            row["relation_complete"]
            > row["relation_complete_no_date"]
        ):
            raise ValueError(
                f"날짜 제외 관계 완전성 불일치: {qid}"
            )

        # Distractor가 없는 질문에서는 혼입이 발생할 수 없다.
        if (
            not row["has_distractor"]
            and row["distractor_contamination"]
        ):
            raise ValueError(
                f"Distractor가 없는 질문에서 혼입 발생: {qid}"
            )

        ranking_key = (
            qid,
            row["chunk_method"],
            row["doc_format"],
        )

        ranking_groups[ranking_key].append(row)

    # 예산 증가에 따른 검색 결과와 지표의 일관성을 확인한다.
    for key, group_rows in ranking_groups.items():

        ordered = sorted(
            group_rows,
            key=lambda row: row["token_budget"],
        )

        for previous, current in zip(
            ordered,
            ordered[1:],
        ):

            previous_ids = previous["retrieved_chunk_ids"]
            current_ids = current["retrieved_chunk_ids"]

            if current_ids[:len(previous_ids)] != previous_ids:
                raise ValueError(
                    f"예산별 Prefix 불일치: {key}"
                )

            if (
                current["retrieved_token_count"]
                < previous["retrieved_token_count"]
            ):
                raise ValueError(
                    f"예산 증가 시 검색 토큰 수 감소: {key}"
                )

            # 검색 청크가 누적되므로 근거 포함 및 혼입 지표는
            # 이전 예산보다 감소할 수 없다.
            for field in metric_fields:

                if current[field] < previous[field]:
                    raise ValueError(
                        f"예산 증가 시 지표 감소: "
                        f"{key}, {field}"
                    )


def run_token_budget_evaluation(
    methods: list[str] | None = None,
    split: str = EVALUATION_SPLIT,
) -> dict[str, Any]:
    """선택한 split의 동일 토큰 예산 검색 평가를 실행한다."""

    if split not in AVAILABLE_SPLITS:
        raise ValueError(
            f"지원하지 않는 split입니다: {split}"
        )

    split_label = "Validation" if split == "val" else "Test"

    config = load_config()

    token_budgets, policy = (
        validate_token_budget_config(config)
    )

    # 현재 인덱스 구축 및 검색 평가가 완료된 방법만 사용한다.
    # Fixed 크기 후보는 공통 설정에서 가져온다.
    default_methods = [
        *fixed_chunk_methods(config),
        "simple_rule",
    ]

    supported_methods = [
        *default_methods,
        "simple_rule_date",
        "learned_a0",
    ]

    chunk_methods = (
        default_methods if methods is None else list(methods)
    )

    if not chunk_methods:
        raise ValueError("평가할 청킹 방법이 없습니다.")

    if len(chunk_methods) != len(set(chunk_methods)):
        raise ValueError("중복된 청킹 방법이 있습니다.")

    for method in chunk_methods:
        if method not in supported_methods:
            raise ValueError(f"지원하지 않는 청킹 방법: {method}")

    doc_formats = list(DOC_FORMATS)

    output_dir = get_token_budget_output_dir(config, split)

    # 기존 결과를 덮어쓰지 않는다.
    if output_dir.exists():
        raise FileExistsError(
            f"토큰 예산 실험 결과 경로가 이미 존재합니다: "
            f"{output_dir}"
        )

    # 원본 데이터셋 및 환자 분할 정보를 확인한다.
    records_path = (
        PROJECT_ROOT
        / config["paths"]["records"]
    )

    splits_dir = (
        PROJECT_ROOT
        / config["paths"]["splits_dir"]
    )

    records = load_records(records_path)

    dataset_hash = compute_dataset_hash(records)

    splits = load_splits(splits_dir)

    all_patient_ids = {
        record["patient_id"]
        for record in records
    }

    check_splits(
        splits,
        sorted(all_patient_ids),
    )

    selected_patient_ids = set(
        splits[split]
    )

    if not selected_patient_ids:
        raise ValueError(
            f"{split_label} 환자가 없습니다."
        )

    # 선택한 split의 원본 문서 구성과 중복 여부를 확인한다.
    selected_records = [
        record for record in records
        if record["patient_id"] in selected_patient_ids
    ]

    expected_document_ids = {
        f"{patient_id}-{doc_format}"
        for patient_id in selected_patient_ids
        for doc_format in doc_formats
    }

    actual_document_ids = [
        record["document_id"]
        for record in selected_records
    ]

    if (
        len(actual_document_ids)
        != len(set(actual_document_ids))
    ):
        raise ValueError(
            f"{split_label} 문서 ID가 중복되었습니다."
        )

    if set(actual_document_ids) != expected_document_ids:
        raise ValueError(
            f"{split_label} 환자별 문서 구성이 일치하지 않습니다."
        )

    for record in selected_records:

        expected_id = (
            f"{record['patient_id']}-{record['format']}"
        )

        if record["document_id"] != expected_id:
            raise ValueError(
                f"원본 문서 정보 불일치: "
                f"{record['document_id']}"
            )

    # 정답 및 근거 데이터는 평가 목적으로만 불러온다.
    questions, rx_spans = load_evaluation_data(
        split=split
    )

    if not questions:
        raise ValueError(
            f"{split_label} 평가 질문이 없습니다."
        )

    question_patient_ids = {
        question["patient_id"]
        for question in questions
    }

    if question_patient_ids != selected_patient_ids:
        raise ValueError(
            f"평가 질문의 환자 목록이 {split_label} 분할과 다릅니다."
        )

    question_ids = [
        question["qid"]
        for question in questions
    ]

    if len(question_ids) != len(set(question_ids)):
        raise ValueError(
            "평가 질문 ID가 중복되었습니다."
        )

    expected_row_count = (
        len(questions)
        * len(chunk_methods)
        * len(doc_formats)
        * len(token_budgets)
    )

    expected_search_count = (
        len(questions)
        * len(chunk_methods)
        * len(doc_formats)
    )

    print("=== TOKEN BUDGET EVALUATION ===")
    print(f"Split: {split}")
    print(f"Patients: {len(selected_patient_ids)}")
    print(f"Documents: {len(selected_records)}")
    print(f"Questions: {len(questions)}")
    print(f"Methods: {chunk_methods}")
    print(f"Formats: {doc_formats}")
    print(f"Budgets: {token_budgets}")
    print(f"Policy: {policy}")
    print(f"Expected searches: {expected_search_count}")
    print(f"Expected rows: {expected_row_count}")

    # 질문 임베딩에 사용할 모델은 한 번만 불러온다.
    embedding_model = config["retrieval"]["embedding_model"]

    model = SentenceTransformer(embedding_model)

    all_rows = []
    search_count = 0
    index_load_count = 0

    for chunk_method in chunk_methods:

        print()
        print(f"=== Method: {chunk_method} ===")

        # 기존 확장 실험 인덱스를 재사용한다.
        index, chunks = load_search_index(
            chunk_method
        )

        index_load_count += 1

        candidate_groups = build_candidate_groups(
            chunks,
            chunk_method,
        )

        # 선택한 split의 모든 환자와 문서 형식에
        # 검색 가능한 청크가 존재하는지 확인한다.
        for patient_id in selected_patient_ids:

            for doc_format in doc_formats:

                if not candidate_groups.get(
                    (patient_id, doc_format)
                ):
                    raise ValueError(
                        f"검색 후보가 없습니다: "
                        f"{chunk_method}, "
                        f"{patient_id}, "
                        f"{doc_format}"
                    )

        for doc_format in doc_formats:

            print(f"Format: {doc_format}")

            search_fn = create_search_fn(
                model,
                index,
                chunks,
                doc_format=doc_format,
            )

            condition_rows = []

            for question in questions:

                patient_id = question["patient_id"]

                expected_chunks = candidate_groups[
                    (patient_id, doc_format)
                ]

                # 검색에는 질문 텍스트와 환자 ID만 전달한다.
                # 정답, 필수 근거, distractor 정보는 전달하지 않는다.
                search_question = {
                    "question": question["question"],
                    "patient_id": patient_id,
                }

                # 해당 환자·문서 형식의 전체 후보를 검색한다.
                ranked_chunks = search_fn(
                    search_question,
                    len(expected_chunks),
                )

                search_count += 1

                validate_ranked_candidates(
                    ranked_chunks,
                    expected_chunks,
                )

                # 동일 검색 순위를 모든 예산 조건에서 재사용한다.
                question_rows = evaluate_budget_question(
                    question=question,
                    ranked_chunks=ranked_chunks,
                    token_budgets=token_budgets,
                    policy=policy,
                    chunk_method=chunk_method,
                    doc_format=doc_format,
                    rx_spans=rx_spans,
                )

                condition_rows.extend(question_rows)

            expected_condition_count = (
                len(questions) * len(token_budgets)
            )

            if len(condition_rows) != expected_condition_count:
                raise ValueError(
                    f"조건별 결과 행 수 불일치: "
                    f"{chunk_method}, {doc_format}"
                )

            all_rows.extend(condition_rows)

            print(
                f"Completed rows: "
                f"{len(condition_rows)}"
            )

        # 다음 방법을 로드하기 전에 참조를 정리한다.
        del search_fn
        del ranked_chunks
        del expected_chunks
        del candidate_groups
        del chunks
        del index

    if search_count != expected_search_count:
        raise ValueError(
            "전체 검색 횟수가 예상값과 다릅니다."
        )

    if index_load_count != len(chunk_methods):
        raise ValueError(
            "인덱스 로드 횟수가 예상값과 다릅니다."
        )

    # 모든 평가 조합과 결과 무결성을 검증한다.
    validate_budget_results(
        rows=all_rows,
        questions=questions,
        chunk_methods=chunk_methods,
        doc_formats=doc_formats,
        token_budgets=token_budgets,
    )

    summary = summarize_budget_rows(all_rows)

    expected_summary_count = (
        len(chunk_methods)
        * len(doc_formats)
        * len(token_budgets)
    )

    if len(summary) != expected_summary_count:
        raise ValueError(
            "전체 집계 조건 수가 예상값과 다릅니다."
        )

    # 결과 재현 및 실험 조건 확인을 위한 메타데이터.
    metadata = {
        "experiment": "token_budget",
        "split": split,
        "dataset_hash": dataset_hash,
        "seed": config["seed"],
        "embedding_model": embedding_model,
        "tokenizer": config["chunking"]["tokenizer"],
        "token_budget_candidates": token_budgets,
        "token_budget_policy": policy,
        "chunk_methods": chunk_methods,
        "doc_formats": doc_formats,
        "patient_ids": sorted(selected_patient_ids),
        "patient_count": len(selected_patient_ids),
        "document_count": len(selected_records),
        "question_count": len(questions),
        "condition_count": len(summary),
        "row_count": len(all_rows),
        "search_count": search_count,
        "index_load_count": index_load_count,
        "result_key_fields": list(RESULT_KEY_FIELDS),
        "search_scope": "same_patient_same_format",
        "search_all_candidates": True,
        "reuse_ranking_across_budgets": True,
        "allow_chunk_truncation": False,
        "allow_chunk_skipping": False,
        "include_empty_retrieval": True,
        "token_count_basis": "sum_of_chunk_token_counts",
        "budget_is_upper_limit": True,
        "document_reembedding": False,
    }

    print()
    print("TOKEN BUDGET RESULT VALIDATION PASSED")
    print(f"Searches: {search_count}")
    print(f"Index loads: {index_load_count}")
    print(f"Conditions: {len(summary)}")
    print(f"Rows: {len(all_rows)}")

    return {
        "rows": all_rows,
        "summary": summary,
        "metadata": metadata,
        "output_dir": output_dir,
    }


def save_token_budget_results(
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    output_dir: Path,
) -> None:
    """검증된 토큰 예산 평가 결과를 별도 경로에 저장한다."""

    output_dir = Path(output_dir)

    if not rows:
        raise ValueError(
            "저장할 평가 결과가 없습니다."
        )

    if metadata["row_count"] != len(rows):
        raise ValueError(
            "메타데이터와 결과 행 수가 일치하지 않습니다."
        )

    keys = [
        tuple(
            row[field]
            for field in RESULT_KEY_FIELDS
        )
        for row in rows
    ]

    if len(keys) != len(set(keys)):
        raise ValueError(
            "저장할 평가 결과에 중복 키가 있습니다."
        )

    if output_dir.exists():
        raise FileExistsError(
            f"기존 결과를 덮어쓸 수 없습니다: "
            f"{output_dir}"
        )

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 두 결과 파일을 임시 디렉터리에 먼저 작성한다.
    # 저장 도중 오류가 발생하면 완성되지 않은 결과를 남기지 않는다.
    with tempfile.TemporaryDirectory(
        prefix=".token_budget_",
        dir=output_dir.parent,
    ) as temp_dir:

        staging_dir = (
            Path(temp_dir) / "staging"
        )

        staging_dir.mkdir()

        results_path = (
            staging_dir / "retrieval_results.jsonl"
        )

        metadata_path = (
            staging_dir / "metadata.json"
        )

        with results_path.open(
            "w",
            encoding="utf-8",
        ) as f:

            for row in rows:

                f.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )

        with metadata_path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                metadata,
                f,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

        # 최종 저장 전에 생성된 파일 구성을 확인한다.
        expected_files = {
            "retrieval_results.jsonl",
            "metadata.json",
        }

        actual_files = {
            path.name
            for path in staging_dir.iterdir()
        }

        if actual_files != expected_files:
            raise ValueError(
                "저장할 결과 파일 구성이 일치하지 않습니다."
            )

        # 기존 결과 경로가 생겼는지 다시 확인한다.
        if output_dir.exists():
            raise FileExistsError(
                f"결과 경로가 이미 존재합니다: "
                f"{output_dir}"
            )

        # 두 파일의 작성이 끝난 후 최종 경로로 이동한다.
        staging_dir.rename(output_dir)


def main(
    methods: list[str] | None = None,
    split: str = EVALUATION_SPLIT,
) -> None:
    """동일 토큰 예산 검색 평가를 실행하고 결과를 저장한다."""

    if split == EVALUATION_SPLIT:
        if methods is None:
            result = run_token_budget_evaluation()
        else:
            result = run_token_budget_evaluation(methods)
    else:
        result = run_token_budget_evaluation(
            methods=methods,
            split=split,
        )

    rows = result["rows"]
    summary = result["summary"]
    metadata = result["metadata"]
    output_dir = result["output_dir"]

    # 청킹 방법·문서 형식·토큰 예산별 결과를 출력한다.
    print()
    print("=== TOKEN BUDGET EVALUATION SUMMARY ===")

    for key, condition in sorted(summary.items()):

        chunk_method, doc_format, budget = key

        print()
        print(
            f"[{chunk_method} / "
            f"{doc_format} / "
            f"budget={budget}]"
        )

        print(
            json.dumps(
                condition,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )

    # 전체 검증이 완료된 결과만 저장한다.
    save_token_budget_results(
        rows=rows,
        metadata=metadata,
        output_dir=output_dir,
    )

    print()
    print("=== TOKEN BUDGET EVALUATION SAVED ===")
    print(f"Split: {metadata['split']}")
    print(f"Patients: {metadata['patient_count']}")
    print(f"Documents: {metadata['document_count']}")
    print(f"Questions: {metadata['question_count']}")
    print(f"Searches: {metadata['search_count']}")
    print(f"Index loads: {metadata['index_load_count']}")
    print(f"Conditions: {metadata['condition_count']}")
    print(f"Rows: {metadata['row_count']}")
    print(f"Output directory: {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="동일 토큰 예산 기반 검색 평가"
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="평가할 청킹 방법 목록",
    )
    parser.add_argument(
        "--split",
        choices=AVAILABLE_SPLITS,
        default=EVALUATION_SPLIT,
        help="평가할 환자 데이터 분할 (기본값: val)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        methods=args.methods,
        split=args.split,
    )