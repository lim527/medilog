"""
검색 성능 평가 실행 모듈.

역할 3의 FAISS 검색 모듈(search.py)과
역할 2의 검색 평가 모듈(evaluate_retrieval.py)을 연결한다.

평가 조건:
- 청킹 방법: configs/default.yaml의 청크 크기 후보에 따른 fixed-size 청킹
- 문서 형식: table, narrative
- Top-K: configs/default.yaml의 retrieval.top_k_candidates

검색에는 질문 텍스트와 환자 ID만 사용하며,
정답 및 근거 정보는 평가 단계에서만 사용한다.
"""

import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from src.retrieval.search import search
from src.evaluation.evaluate_retrieval import (
    evaluate_retrieval,
    load_rx_spans,
    read_jsonl,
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
CHUNK_METHODS = [
    f"fixed_{size}"
    for size in CONFIG["chunking"]["chunk_size_candidates"]
]

DOC_FORMATS = ["table", "narrative"]

TOP_K_CANDIDATES = CONFIG["retrieval"]["top_k_candidates"]
EMBEDDING_MODEL = CONFIG["retrieval"]["embedding_model"]

# 공통 설정에서 파일 경로를 불러온다.
QUESTIONS_PATH = PROJECT_ROOT / CONFIG["paths"]["questions"]
RECORD_SPANS_PATH = PROJECT_ROOT / CONFIG["paths"]["record_spans"]

RETRIEVAL_RESULTS_PATH = (
    PROJECT_ROOT
    / CONFIG["paths"]["results_dir"]
    / "retrieval"
    / "retrieval_results.jsonl"
)

CHUNK_METHOD = CHUNK_METHODS[0]
DOC_FORMAT = DOC_FORMATS[0]


def load_evaluation_data():
    """평가 질문과 처방 근거 데이터를 불러온다."""

    # 평가 질문 JSONL 파일 읽기
    questions = read_jsonl(str(QUESTIONS_PATH))

    # 처방 근거 JSONL 파일 읽기
    record_spans = read_jsonl(str(RECORD_SPANS_PATH))

    # 처방별 근거 위치를 평가에 필요한 형태로 변환
    rx_spans = load_rx_spans(record_spans)

    return questions, rx_spans


def load_search_index(chunk_method=CHUNK_METHOD):
    """지정한 청킹 방법의 FAISS 인덱스와 청크 데이터를 불러온다."""

    # 청킹 방법에 해당하는 인덱스 폴더
    index_dir = (
        PROJECT_ROOT
        / CONFIG["paths"]["results_dir"]
        / "indexes"
        / chunk_method
        / "all"
    )

    # FAISS 인덱스 파일 경로
    index_path = index_dir / "index.faiss"

    # 인덱스에 대응하는 청크 목록 경로
    chunks_path = index_dir / "chunks.json"

    # FAISS 인덱스 불러오기
    index = faiss.read_index(str(index_path))

    # 청크 데이터 불러오기
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # 인덱스 벡터 수와 청크 수가 일치하는지 확인
    if index.ntotal != len(chunks):
        raise ValueError("FAISS 인덱스와 청크 개수가 일치하지 않습니다.")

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


def save_retrieval_results(rows, output_path=RETRIEVAL_RESULTS_PATH):
    """검색 평가 결과를 JSONL 파일로 저장한다."""

    # 저장 경로를 Path 객체로 변환
    output_path = Path(output_path)

    # 결과 저장 폴더가 없으면 생성
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 평가 결과를 JSONL 형식으로 저장
    with open(output_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    """모든 청킹 크기와 문서 형식에 대해 검색 성능을 평가한다."""

    # 1. 평가 질문과 처방 근거 불러오기
    questions, rx_spans = load_evaluation_data()

    # 2. 설정 파일에 지정된 임베딩 모델을 한 번만 불러오기
    model = SentenceTransformer(EMBEDDING_MODEL)

    # 전체 평가 조건의 결과를 누적할 리스트
    all_rows = []

    # 3. 청킹 크기별 평가
    for chunk_method in CHUNK_METHODS:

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
                print(
                    f"Distractor Contamination: "
                    f"{summary['all']['distractor_contamination']:.4f}"
                )
                print(
                    f"평균 검색 토큰 수: "
                    f"{summary['all']['retrieved_token_count']:.1f}"
                )

    # 7. 전체 평가 결과를 JSONL 파일로 저장
    save_retrieval_results(all_rows)

    print(f"\n전체 평가 결과 저장 완료: {RETRIEVAL_RESULTS_PATH}")
    print(f"저장된 평가 결과 수: {len(all_rows)}")

if __name__ == "__main__":
    main()