"""
검색 성능 평가 실행 모듈.

역할 3의 FAISS 검색 모듈(search.py)과
역할 2의 검색 평가 모듈(evaluate_retrieval.py)을 연결한다.

평가 조건:
- 청킹 방법: 기본은 configs/default.yaml의 청크 크기 후보에 따른 fixed-size 청킹 (기존과 같음)
  --methods로 src/chunking/registry.py에 등록된 다른 방법(simple_rule, learned_a0 등)을 지정할 수 있다
- 문서 형식: table, narrative
- Top-K: configs/default.yaml의 retrieval.top_k_candidates
- 데이터 분할: all(기본), train, val, test
  --split으로 평가할 환자 분할을 지정한다.

결과 저장 (results/retrieval-200/retrieval/{split}/retrieval_results.jsonl):
- 이번에 실행한 청킹 방법의 행만 새 결과로 바꾸고, 다른 방법의 행은 그대로 둔다.
- 저장 전에 (qid, chunk_method, doc_format, k) 4개 키가 겹치는지 검사하고, 겹치면 저장하지 않고 에러를 낸다
  (역할 2 평가 코드 evaluate_answers.join_with_retrieval()과 같은 키 규칙).

실행 (저장소 최상위 폴더에서):
    python -m src.evaluation.run_evaluation                         # 기존과 같음: fixed_* 전체
    python -m src.evaluation.run_evaluation --methods simple_rule   # simple_rule 행만 추가·교체
    python -m src.evaluation.run_evaluation --methods fixed_256 --split val
    python -m src.evaluation.run_evaluation --methods simple_rule --split test

검색에는 질문 텍스트와 환자 ID만 사용하며,
정답 및 근거 정보는 평가 단계에서만 사용한다.
"""

import argparse
import json
import os
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from src.chunking.registry import available_chunk_methods, fixed_chunk_methods
from src.retrieval.search import search
from src.evaluation.evaluate_retrieval import (
    evaluate_retrieval,
    load_rx_spans,
    read_jsonl,
)
from src.preprocess.split_dataset import load_splits, check_splits
from src.retrieval.build_indexes import (
    get_index_root,
    load_records,
    compute_dataset_hash,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config():
    """프로젝트 공통 YAML 설정을 불러온다."""
    import yaml

    config_path = PROJECT_ROOT / "configs" / "default.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CONFIG = load_config()

# 공통 설정에서 실험 조건을 불러온다.
# CHUNK_METHODS: --methods 없이 실행할 때의 기본 방법 (기존과 같은 fixed_* 전체)
CHUNK_METHODS = fixed_chunk_methods(CONFIG)

# 지정할 수 있는 모든 청킹 방법 (fixed_* + simple_rule + learned_a0~a3)
AVAILABLE_CHUNK_METHODS = available_chunk_methods(CONFIG)

# 결과 행을 구분하는 키 (역할 2·3 합의)
RESULT_KEY_FIELDS = ("qid", "chunk_method", "doc_format", "k")

DOC_FORMATS = ["table", "narrative"]

TOP_K_CANDIDATES = CONFIG["retrieval"]["top_k_candidates"]
EMBEDDING_MODEL = CONFIG["retrieval"]["embedding_model"]

# 공통 설정에서 파일 경로를 불러온다.
QUESTIONS_PATH = PROJECT_ROOT / CONFIG["paths"]["questions"]
RECORD_SPANS_PATH = PROJECT_ROOT / CONFIG["paths"]["record_spans"]

AVAILABLE_SPLITS = ("all", "train", "val", "test")


def get_retrieval_results_path(split="all"):
    """선택한 split의 검색 평가 결과 저장 경로를 반환한다."""

    if split not in AVAILABLE_SPLITS:
        raise ValueError(f"지원하지 않는 split입니다: {split}")

    return (
        PROJECT_ROOT
        / CONFIG["paths"]["experiment_results_dir"]
        / "retrieval"
        / split
        / "retrieval_results.jsonl"
    )


RETRIEVAL_RESULTS_PATH = get_retrieval_results_path()

CHUNK_METHOD = CHUNK_METHODS[0]
DOC_FORMAT = DOC_FORMATS[0]


def filter_questions_by_split(questions, split="all"):
    """환자 단위 분할 정보를 기준으로 평가 질문을 선택한다."""

    if split not in AVAILABLE_SPLITS:
        raise ValueError(f"지원하지 않는 split입니다: {split}")

    if not questions:
        raise ValueError("평가 질문이 없습니다.")

    # all은 기존과 같이 전체 질문을 사용한다.
    if split == "all":
        return questions

    # 기존 환자 분할 파일을 불러온다.
    splits_dir = PROJECT_ROOT / CONFIG["paths"]["splits_dir"]
    splits = load_splits(splits_dir)

    # 원본 문서의 전체 환자 목록을 확인한다.
    records_path = PROJECT_ROOT / CONFIG["paths"]["records"]
    records = load_records(records_path)

    patient_ids = {record["patient_id"] for record in records}

    # 분할 간 환자 중복 및 전체 환자 목록 일치 여부를 검증한다.
    check_splits(splits, sorted(patient_ids))

    # 질문에 분할되지 않은 환자가 포함되어 있는지 확인한다.
    question_patient_ids = {
        question["patient_id"] for question in questions
    }

    unknown_patient_ids = question_patient_ids - patient_ids

    if unknown_patient_ids:
        raise ValueError(
            f"원본 문서에 없는 환자의 질문이 있습니다: "
            f"{sorted(unknown_patient_ids)}"
        )

    # 선택한 split에 속한 환자의 질문만 남긴다.
    selected_patient_ids = set(splits[split])

    selected_questions = [
        question
        for question in questions
        if question["patient_id"] in selected_patient_ids
    ]

    if not selected_questions:
        raise ValueError(f"{split} split에 평가 질문이 없습니다.")

    return selected_questions


def load_evaluation_data(split="all"):
    """선택한 split의 평가 질문과 처방 근거 데이터를 불러온다."""

    # 평가 질문 JSONL 파일 읽기
    questions = read_jsonl(str(QUESTIONS_PATH))

    # 선택한 split에 해당하는 질문만 남긴다.
    questions = filter_questions_by_split(questions, split)

    # 처방 근거 JSONL 파일 읽기
    record_spans = read_jsonl(str(RECORD_SPANS_PATH))

    # 처방별 근거 위치를 평가에 필요한 형태로 변환
    rx_spans = load_rx_spans(record_spans)

    return questions, rx_spans


def load_search_index(
    chunk_method: str = CHUNK_METHOD,
):
    """현재 데이터셋과 일치하는 확장 실험 인덱스를 불러온다."""

    # 청킹 방법별 인덱스 참조 경로를 확인한다.
    index_sources = CONFIG["retrieval"].get("index_sources", {})
    method_sources = index_sources.get("method_sources", {})
    source_roots = index_sources.get("source_roots", {})

    if chunk_method in method_sources:
        source_name = method_sources[chunk_method]

        if source_name not in source_roots:
            raise ValueError(
                f"등록되지 않은 인덱스 참조 경로입니다: "
                f"{source_name}"
            )

        index_root = (
            PROJECT_ROOT
            / source_roots[source_name]
            / "indexes"
        )
    else:
        # 별도 참조 경로가 없으면 기존 경로를 사용한다.
        index_root = get_index_root(CONFIG)

    index_dir = index_root / chunk_method / "all"

    index_path = index_dir / "index.faiss"
    chunks_path = index_dir / "chunks.json"
    metadata_path = index_dir / "metadata.json"

    # 인덱스에 필요한 파일이 모두 존재하는지 확인한다.
    for path in (index_path, chunks_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"인덱스 파일이 없습니다: {path}\n"
                "확장 실험 인덱스를 먼저 생성해 주세요."
            )

    # 인덱스 생성 당시의 메타데이터를 불러온다.
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    # 현재 원본 문서의 데이터셋 해시를 계산한다.
    records_path = PROJECT_ROOT / CONFIG["paths"]["records"]
    records = load_records(records_path)
    dataset_hash = compute_dataset_hash(records)

    # 현재 데이터셋과 인덱스 생성 당시 데이터셋을 비교한다.
    if metadata.get("dataset_hash") != dataset_hash:
        raise ValueError(
            "현재 데이터셋과 인덱스의 데이터셋이 일치하지 않습니다. "
            "인덱스를 다시 생성해 주세요."
        )

    # 임베딩 모델 및 청킹 방법을 확인한다.
    if metadata.get("embedding_model") != EMBEDDING_MODEL:
        raise ValueError("인덱스의 임베딩 모델이 현재 설정과 다릅니다.")

    if metadata.get("chunk_method") != chunk_method:
        raise ValueError("인덱스의 청킹 방법이 현재 설정과 다릅니다.")

    # FAISS 인덱스와 청크를 불러온다.
    index = faiss.read_index(str(index_path))

    with chunks_path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    # 벡터 개수와 청크 개수를 확인한다.
    if index.ntotal != len(chunks):
        raise ValueError(
            "인덱스의 벡터 수와 청크 수가 일치하지 않습니다."
        )

    # 임베딩 벡터 차원을 확인한다.
    if index.d != metadata.get("embedding_dim"):
        raise ValueError(
            "인덱스의 벡터 차원과 메타데이터가 일치하지 않습니다."
        )

    return index, chunks


def create_search_fn(model, index, chunks, doc_format=DOC_FORMAT):
    """지정한 문서 형식에 대한 평가용 검색 함수를 생성한다."""

    def search_fn(question, k):
        """질문과 Top-K를 받아 해당 환자의 청크를 검색한다."""

        return search(
            query=question["question"],
            model=model,
            index=index,
            chunks=chunks,
            top_k=k,
            patient_id=question["patient_id"],
            doc_format=doc_format,
        )

    return search_fn


def find_duplicate_keys(rows):
    """(qid, chunk_method, doc_format, k) 키가 두 번 이상 나온 키 목록."""
    seen = set()
    duplicates = []

    for row in rows:
        key = tuple(row[field] for field in RESULT_KEY_FIELDS)

        if key in seen and key not in duplicates:
            duplicates.append(key)

        seen.add(key)

    return duplicates


def merge_retrieval_results(existing_rows, new_rows):
    """기존 결과에서 이번에 실행한 청킹 방법의 행만 새 행으로 바꾼다.

    - 새 행에 들어 있는 chunk_method의 기존 행은 모두 지운다 (다시 실행한 방법은 통째로 교체).
    - 다른 chunk_method의 기존 행은 순서 그대로 남기고, 새 행을 뒤에 붙인다.
    - 합친 결과에 같은 4개 키가 두 번 나오면 ValueError (저장하지 않음).
    """
    # 새 결과 안에서 먼저 키 중복을 확인한다.
    duplicates = find_duplicate_keys(new_rows)
    if duplicates:
        raise ValueError(f"새 평가 결과에 같은 키가 두 번 이상 있습니다: {duplicates[:5]}")

    replaced_methods = {row["chunk_method"] for row in new_rows}

    merged = [
        row for row in existing_rows
        if row["chunk_method"] not in replaced_methods
    ] + list(new_rows)

    duplicates = find_duplicate_keys(merged)
    if duplicates:
        raise ValueError(f"합친 평가 결과에 같은 키가 두 번 이상 있습니다: {duplicates[:5]}")

    return merged


def save_retrieval_results(rows, output_path=RETRIEVAL_RESULTS_PATH):
    """검색 평가 결과를 JSONL 파일로 저장한다.

    파일이 이미 있으면 이번 rows에 있는 청킹 방법의 행만 바꾸고 다른 방법의 행은 남긴다
    (merge_retrieval_results). 키가 겹치면 파일을 건드리지 않고 에러를 낸다.
    """

    # 저장 경로를 Path 객체로 변환
    output_path = Path(output_path)

    # 결과 저장 폴더가 없으면 생성
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 기존 결과가 있으면 불러와서 합친다.
    existing_rows = []
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            existing_rows = [json.loads(line) for line in f if line.strip()]

    merged_rows = merge_retrieval_results(existing_rows, rows)

    # 임시 파일에 먼저 쓰고 바꿔치기한다 (쓰는 도중 실패해도 기존 결과가 남도록).
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for row in merged_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    os.replace(tmp_path, output_path)


def main(chunk_methods=None, split="all"):
    """청킹 방법과 문서 형식별로 검색 성능을 평가한다.

    chunk_methods를 생략하면 기존과 같이 CHUNK_METHODS(fixed_* 전체)를 평가한다.
    """

    # 평가할 청킹 방법을 정한다.
    if chunk_methods is None:
        chunk_methods = CHUNK_METHODS
    else:
        unknown = [m for m in chunk_methods if m not in AVAILABLE_CHUNK_METHODS]
        if unknown:
            raise ValueError(
                f"설정에 없는 청킹 방법입니다: {unknown} "
                f"(가능: {', '.join(AVAILABLE_CHUNK_METHODS)})"
            )

    # 1. 선택한 split의 평가 질문과 처방 근거 불러오기
    output_path = get_retrieval_results_path(split)
    questions, rx_spans = load_evaluation_data(split)

    print(f"평가 split: {split}")
    print(f"평가 환자 수: {len({q['patient_id'] for q in questions})}")
    print(f"평가 질문 수: {len(questions)}")

    # 2. 설정 파일에 지정된 임베딩 모델을 한 번만 불러오기
    model = SentenceTransformer(EMBEDDING_MODEL)

    # 전체 평가 조건의 결과를 누적할 리스트
    all_rows = []

    # 3. 청킹 방법별 평가
    for chunk_method in chunk_methods:

        # 해당 청킹 크기의 FAISS 인덱스와 청크 불러오기
        index, chunks = load_search_index(chunk_method)

        # 4. 문서 형식별 평가
        for doc_format in DOC_FORMATS:

            # 해당 문서 형식의 검색 함수 생성
            search_fn = create_search_fn(
                model, index, chunks, doc_format=doc_format
            )

            # 5. Top-K별 검색 성능 평가
            results = evaluate_retrieval(
                questions=questions,
                search_fn=search_fn,
                top_k_candidates=TOP_K_CANDIDATES,
                fmt=doc_format,
                rx_spans=rx_spans,
                chunk_method=chunk_method,
            )

            # 현재 청킹 크기와 문서 형식의 평가 결과 누적
            all_rows.extend(results["rows"])

            # 6. 평가 결과 요약 출력
            print(f"\n청킹 방법: {chunk_method}")
            print(f"문서 형식: {doc_format}")
            print(f"평가 질문 수: {len(questions)}")

            for k, summary in results["summary"].items():
                print(f"\n[Top-{k}]")
                print(f"Recall@{k}: {summary['all']['evidence_recall']:.4f}")
                print(f"관계 완전성: {summary['all']['relation_complete']:.4f}")
                no_date = summary["all"].get("relation_complete_no_date")
                if no_date is not None:
                    # 보조 지표: 날짜 문장을 뺀 관계 완전성 (evaluate_retrieval.py 모듈 설명 참고)
                    print(f"관계 완전성(날짜 제외, 보조): {no_date:.4f}")
                contamination = summary["all"]["distractor_contamination"]

                if contamination is None:
                    print("Distractor Contamination: 미산출")
                else:
                    print(f"Distractor Contamination: {contamination:.4f}")
                print(
                    f"평균 검색 토큰 수: "
                    f"{summary['all']['retrieved_token_count']:.1f}"
                )

    # 7. 선택한 split의 평가 결과를 JSONL 파일로 저장
    save_retrieval_results(all_rows, output_path)

    print(f"\n전체 평가 결과 저장 완료: {output_path}")
    print(f"저장된 평가 결과 수: {len(all_rows)}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="청킹 방법별 검색 성능 평가"
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help=(
            "평가할 청킹 방법 이름 (예: simple_rule). "
            "생략하면 fixed_* 전체. "
            "결과 파일에서 이 방법 행만 바뀐다"
        ),
    )

    parser.add_argument(
        "--split",
        choices=AVAILABLE_SPLITS,
        default="all",
        help="평가할 환자 데이터 분할 (기본값: all)",
    )

    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    main(chunk_methods=args.methods, split=args.split)
