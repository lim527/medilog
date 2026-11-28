"""실제 FAISS 검색과 기본 RAG 답변 생성의 통합 테스트."""

import json
from copy import deepcopy

import pytest

# 선택적 의존성이 설치되지 않았다면 테스트를 건너뛴다.
faiss = pytest.importorskip("faiss")
sentence_transformers = pytest.importorskip("sentence_transformers")
yaml = pytest.importorskip("yaml")

SentenceTransformer = sentence_transformers.SentenceTransformer

from src.retrieval.build_indexes import load_config, get_index_root
from src.evaluation.run_evaluation import load_search_index
from src.retrieval.search import search
from src.retrieval.generate_answer import generate_answer


# 프로젝트 공통 설정을 불러온다.
CONFIG = load_config()

# 테스트에 사용할 청킹 방법
CHUNK_METHOD = "fixed_256"

# 확장 실험 인덱스가 저장된 경로
INDEX_DIR = get_index_root(CONFIG) / CHUNK_METHOD / "all"

# 필요한 인덱스 파일이 없으면 통합 테스트를 건너뛴다.
pytestmark = pytest.mark.skipif(
    not (
        (INDEX_DIR / "index.faiss").is_file()
        and (INDEX_DIR / "chunks.json").is_file()
        and (INDEX_DIR / "metadata.json").is_file()
    ),
    reason="확장 실험 FAISS 인덱스 파일이 없어 테스트를 건너뜁니다.",
)


def test_rag_with_real_faiss():
    """실제 KURE-v1 검색 결과를 RAG 답변 생성에 전달한다."""

    # 프로젝트 설정에서 임베딩 모델과 Top-K를 불러온다.
    model_name = CONFIG["retrieval"]["embedding_model"]
    top_k = CONFIG["retrieval"]["top_k_candidates"][1]

    # 확장 실험 인덱스와 청크 정보를 불러온다.
    # 현재 데이터셋과 인덱스의 일치 여부도 검증한다.
    index, chunks = load_search_index(CHUNK_METHOD)

    assert index.ntotal == len(chunks)

    # 실제 KURE-v1 임베딩 모델을 사용한다.
    model = SentenceTransformer(model_name)

    assert index.d == model.get_embedding_dimension()

    question = "처방받은 약은 어떻게 복용해야 하나요?"
    patient_id = "P001"

    # 실제 FAISS 검색을 수행한다.
    retrieved_chunks = search(
        query=question,
        model=model,
        index=index,
        chunks=chunks,
        top_k=top_k,
        patient_id=patient_id,
        doc_format="table",
    )

    # 검색 결과가 지정한 환자에 속하는지 확인한다.
    assert retrieved_chunks
    assert len(retrieved_chunks) <= top_k
    assert all(
        chunk["patient_id"] == patient_id
        for chunk in retrieved_chunks
    )

    # 검색 결과가 table 형식의 문서에 속하는지 확인한다.
    assert all(
        chunk["document_id"].endswith("-table")
        for chunk in retrieved_chunks
    )

    # 실제 LLM 대신 프롬프트를 확인하는 가짜 함수를 사용한다.
    def fake_llm(prompt):
        assert question in prompt

        for chunk in retrieved_chunks:
            assert chunk["chunk_id"] in prompt
            assert chunk["text"] in prompt

        return "검색된 진료 기록을 확인했습니다."

    # 검색 결과를 RAG 답변 생성 함수에 전달한다.
    result = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
        llm_fn=fake_llm,
    )

    assert result["question"] == question
    assert result["answer"] == "검색된 진료 기록을 확인했습니다."
    assert result["used_chunk_ids"] == [
        chunk["chunk_id"] for chunk in retrieved_chunks
    ]

    print("\n검색된 청크 수:", len(retrieved_chunks))
    print("검색된 청크 ID:", result["used_chunk_ids"])
    print("생성된 테스트 답변:", result["answer"])

    # 동일한 검색 결과로 평가용 프롬프트도 확인한다.
    def fake_evaluation_llm(prompt):
        assert question in prompt
        assert "가장 최근 방문 날짜" in prompt
        assert "부연 설명은 추가하지 마세요" in prompt

        for chunk in retrieved_chunks:
            assert chunk["chunk_id"] in prompt
            assert chunk["text"] in prompt

        return "확인할 수 없습니다"

    evaluation_result = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
        llm_fn=fake_evaluation_llm,
        mode="evaluation",
    )

    assert evaluation_result["answer"] == "확인할 수 없습니다"
    assert evaluation_result["used_chunk_ids"] == [
        chunk["chunk_id"] for chunk in retrieved_chunks
    ]

    print("평가용 테스트 답변:", evaluation_result["answer"])


def test_run_rag_experiment_with_real_search(tmp_path, monkeypatch):
    """실제 FAISS 검색부터 평가용 답변 저장까지 확인한다."""

    from src.evaluation import run_rag
    from src.evaluation import run_evaluation

    # 실제 평가 질문과 동일한 입력 형식으로 테스트 질문을 준비한다.
    questions_path = tmp_path / "questions.jsonl"

    question = {
        "qid": "P001-Q2",
        "patient_id": "P001",
        "question": "실로스타졸 지금 먹고 있는 거 맞아요?",
    }

    questions_path.write_text(
        json.dumps(question, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 실제 설정을 복사하되 질문 파일 경로만 임시 파일로 변경한다.
    config = deepcopy(run_evaluation.load_config())
    config["paths"]["questions"] = str(questions_path)

    monkeypatch.setattr(
        run_evaluation,
        "load_config",
        lambda: config,
    )

    # 실제 LLM 대신 프롬프트를 확인하는 가짜 함수를 사용한다.
    def fake_llm(prompt):
        assert "실로스타졸 지금 먹고 있는 거 맞아요?" in prompt
        assert "'복용 중' 또는 '중단'으로 답하세요." in prompt

        return "중단"

    output_path = tmp_path / "rag_results.jsonl"

    rows = run_rag.run_rag_experiment(
        llm_fn=fake_llm,
        chunk_method=CHUNK_METHOD,
        doc_format="table",
        k=3,
        output_path=output_path,
    )

    # 결과가 지정한 형식으로 저장되었는지 확인한다.
    assert len(rows) == 1
    assert rows[0]["qid"] == "P001-Q2"
    assert rows[0]["chunk_method"] == CHUNK_METHOD
    assert rows[0]["doc_format"] == "table"
    assert rows[0]["k"] == 3
    assert rows[0]["answer"] == "중단"
    assert isinstance(rows[0]["retrieved_chunk_ids"], list)
    assert rows[0]["retrieved_chunk_ids"]

    saved_rows = [
        json.loads(line)
        for line in output_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert saved_rows == rows
