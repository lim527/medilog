"""RAG 평가 결과 생성 및 JSONL 저장 기능 테스트."""

import json
import pytest

from src.evaluation.run_rag import (
    make_answer_row,
    save_answer_results,
)


def test_make_answer_row():
    """RAG 답변이 합의된 평가 결과 형식으로 변환되는지 확인한다."""

    chunks = [
        {"chunk_id": "P001-table-fixed_256-0002"},
        {"chunk_id": "P001-table-fixed_256-0001"},
    ]

    row = make_answer_row(
        qid="Q001",
        chunk_method="fixed_256",
        doc_format="table",
        k=3,
        retrieved_chunks=chunks,
        answer="80mg",
    )

    assert row == {
        "qid": "Q001",
        "chunk_method": "fixed_256",
        "doc_format": "table",
        "k": 3,
        "retrieved_chunk_ids": [
            "P001-table-fixed_256-0002",
            "P001-table-fixed_256-0001",
        ],
        "answer": "80mg",
    }


def test_save_answer_results(tmp_path):
    """여러 답변이 UTF-8 JSONL 형식으로 저장되는지 확인한다."""

    rows = [
        {
            "qid": "Q001",
            "chunk_method": "fixed_256",
            "doc_format": "table",
            "k": 3,
            "retrieved_chunk_ids": ["C001", "C002"],
            "answer": "80mg",
        },
        {
            "qid": "Q002",
            "chunk_method": "fixed_256",
            "doc_format": "table",
            "k": 3,
            "retrieved_chunk_ids": [],
            "answer": "확인할 수 없습니다",
        },
    ]

    output_path = tmp_path / "rag" / "answers.jsonl"

    save_answer_results(rows, output_path)

    assert output_path.exists()

    with output_path.open("r", encoding="utf-8") as f:
        saved_rows = [json.loads(line) for line in f]

    assert saved_rows == rows

    # 한국어가 유니코드 이스케이프 없이 저장되는지 확인한다.
    saved_text = output_path.read_text(encoding="utf-8")
    assert "확인할 수 없습니다" in saved_text


def test_run_rag_question():
    """검색 결과가 평가용 답변으로 변환되는지 확인한다."""
    from src.evaluation.run_rag import run_rag_question

    question = {
        "qid": "Q001",
        "patient_id": "P001",
        "question": "현재 복용량은 얼마인가요?",
        "answer": "80mg",
    }

    chunks = [
        {
            "chunk_id": "P001-table-fixed_256-0001",
            "text": "2026-01-10: 현재 복용량은 80mg입니다.",
        }
    ]

    def fake_search(search_input, k):
        # 정답이 검색 함수에 전달되지 않는지 확인한다.
        assert search_input == {
            "question": "현재 복용량은 얼마인가요?",
            "patient_id": "P001",
        }
        assert k == 3
        return chunks

    def fake_llm(prompt):
        assert "가장 최근 방문 날짜" in prompt
        assert chunks[0]["text"] in prompt
        return "80mg"

    row = run_rag_question(
        question=question,
        search_fn=fake_search,
        llm_fn=fake_llm,
        chunk_method="fixed_256",
        doc_format="table",
        k=3,
    )

    assert row == {
        "qid": "Q001",
        "chunk_method": "fixed_256",
        "doc_format": "table",
        "k": 3,
        "retrieved_chunk_ids": [
            "P001-table-fixed_256-0001"
        ],
        "answer": "80mg",
    }


def test_run_rag_question_without_chunks():
    """검색 결과가 없으면 평가용 보류 답변을 반환한다."""
    from src.evaluation.run_rag import run_rag_question

    question = {
        "qid": "Q002",
        "patient_id": "P001",
        "question": "현재 복용량은 얼마인가요?",
    }

    def fake_search(search_input, k):
        return []

    def fake_llm(prompt):
        raise AssertionError("검색 결과가 없으면 LLM을 호출하면 안 됩니다.")

    row = run_rag_question(
        question=question,
        search_fn=fake_search,
        llm_fn=fake_llm,
        chunk_method="fixed_256",
        doc_format="table",
        k=3,
    )

    assert row["qid"] == "Q002"
    assert row["answer"] == "확인할 수 없습니다"
    assert row["retrieved_chunk_ids"] == []


def test_run_rag_questions(tmp_path):
    """여러 질문의 RAG 답변이 JSONL 파일에 저장되는지 확인한다."""
    from src.evaluation.run_rag import run_rag_questions

    questions = [
        {
            "qid": "Q001",
            "patient_id": "P001",
            "question": "현재 복용량은 얼마인가요?",
        },
        {
            "qid": "Q002",
            "patient_id": "P001",
            "question": "현재 복용 중인가요?",
        },
    ]

    chunks = [
        {
            "chunk_id": "P001-table-fixed_256-0001",
            "text": "2026-01-10: 현재 80mg을 복용 중입니다.",
        }
    ]

    def fake_search(search_input, k):
        assert k == 3
        assert set(search_input) == {"question", "patient_id"}
        assert search_input["patient_id"] == "P001"
        return chunks

    def fake_llm(prompt):
        if "현재 복용량은 얼마인가요?" in prompt:
            return "80mg"
        if "현재 복용 중인가요?" in prompt:
            return "복용 중"
        raise AssertionError("예상하지 못한 질문입니다.")

    output_path = tmp_path / "rag" / "answers.jsonl"

    rows = run_rag_questions(
        questions=questions,
        search_fn=fake_search,
        llm_fn=fake_llm,
        chunk_method="fixed_256",
        doc_format="table",
        k=3,
        output_path=output_path,
    )

    assert len(rows) == 2
    assert rows[0]["qid"] == "Q001"
    assert rows[0]["answer"] == "80mg"
    assert rows[1]["qid"] == "Q002"
    assert rows[1]["answer"] == "복용 중"

    # 저장된 JSONL 파일의 내용도 확인한다.
    with output_path.open("r", encoding="utf-8") as f:
        saved_rows = [json.loads(line) for line in f]

    assert saved_rows == rows
    assert len(saved_rows) == 2


@pytest.mark.parametrize("split", ["all", "train", "val", "test"])
@pytest.mark.parametrize("use_default_path", [True, False])
@pytest.mark.parametrize("k", [1, 3, 5])
def test_run_rag_experiment(
    tmp_path, monkeypatch, split, use_default_path, k
):
    """Split별 질문 선택, 검색, 답변 생성 및 저장을 검증한다."""

    import sys
    import types
    import src.evaluation.run_rag as rag
    import src.evaluation.run_evaluation as evaluation

    # 테스트용 환자 Split을 구성한다.
    splits = {
        "train": ["P001"],
        "val": ["P002"],
        "test": ["P003"],
    }

    # 테스트용 질문 파일을 생성한다.
    questions_path = tmp_path / "questions.jsonl"

    questions = [
        {
            "qid": f"Q{i:03d}",
            "patient_id": f"P{i:03d}",
            "question": f"환자 {i}의 현재 복용량은 얼마인가요?",
            "answer": "GOLD_ANSWER_SENTINEL",
            "gold_evidence_spans": ["GOLD_EVIDENCE_SENTINEL"],
            "distractor_spans": ["DISTRACTOR_SENTINEL"],
        }
        for i in range(1, 4)
    ]

    with questions_path.open("w", encoding="utf-8") as f:
        for question in questions:
            f.write(json.dumps(question, ensure_ascii=False) + "\n")

    # 테스트용 원본 문서를 생성한다.
    records_path = tmp_path / "records.jsonl"

    records = [
        {
            "document_id": f"P{i:03d}-{fmt}",
            "patient_id": f"P{i:03d}",
            "format": fmt,
            "text": "현재 복용량은 80mg입니다.",
        }
        for i in range(1, 4)
        for fmt in ("table", "narrative")
    ]

    with records_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 테스트용 Split 파일을 생성한다.
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()

    split_data = {
        "seed": 42,
        "ratios": {
            "train": 0.7,
            "val": 0.15,
            "test": 0.15,
        },
        **splits,
    }

    (splits_dir / "patient_split.json").write_text(
        json.dumps(split_data, ensure_ascii=False),
        encoding="utf-8",
    )

    # 실제 프로젝트 경로 대신 임시 경로를 사용한다.
    monkeypatch.setattr(
        rag,
        "__file__",
        str(tmp_path / "src" / "evaluation" / "run_rag.py"),
    )

    monkeypatch.setattr(
        evaluation,
        "PROJECT_ROOT",
        tmp_path,
    )

    config = {
        "chunking": {"chunk_size_candidates": [256]},
        "retrieval": {
            "top_k_candidates": [1, 3, 5],
            "embedding_model": "fake-model",
        },
        "paths": {
            "questions": "questions.jsonl",
            "records": "records.jsonl",
            "splits_dir": "splits",
            "results_dir": "results",
            "experiment_results_dir": "results/retrieval-200",
        },
    }

    monkeypatch.setattr(
        evaluation, "load_config", lambda: config
    )

    monkeypatch.setattr(
        evaluation, "CONFIG", config
    )

    # 실제 FAISS 인덱스 대신 가짜 객체를 사용한다.
    monkeypatch.setattr(
        evaluation,
        "load_search_index",
        lambda method: ("fake-index", ["fake-chunk"]),
    )

    class FakeModel:
        def __init__(self, model_name):
            assert model_name == "fake-model"

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeModel

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        fake_module,
    )

    searched_patients = []
    searched_ks = []
    llm_prompts = []

    def fake_create_search_fn(model, index, chunks, doc_format):
        assert isinstance(model, FakeModel)
        assert index == "fake-index"
        assert chunks == ["fake-chunk"]
        assert doc_format == "table"

        def fake_search(search_input, search_k):
            # 정답 관련 필드가 검색 함수에 전달되지 않아야 한다.
            assert set(search_input) == {"question", "patient_id"}

            # 지정한 K와 관계없이 최대 K로 검색해야 한다.
            assert search_k == 5

            patient_id = search_input["patient_id"]

            searched_patients.append(patient_id)
            searched_ks.append(search_k)

            return [
                {
                    "chunk_id": (
                        f"{patient_id}-table-fixed_256-{i:04d}"
                    ),
                    "text": f"CONTEXT_{i:02d}: 현재 복용량은 80mg입니다.",
                }
                for i in range(1, 6)
            ]

        return fake_search

    monkeypatch.setattr(
        evaluation,
        "create_search_fn",
        fake_create_search_fn,
    )

    def fake_llm(prompt):
        llm_prompts.append(prompt)

        # 정답 관련 정보가 프롬프트에 포함되지 않아야 한다.
        assert "GOLD_ANSWER_SENTINEL" not in prompt
        assert "GOLD_EVIDENCE_SENTINEL" not in prompt
        assert "DISTRACTOR_SENTINEL" not in prompt

        # 선택한 K만큼의 청크만 전달되는지 확인한다.
        for i in range(1, 6):
            marker = f"CONTEXT_{i:02d}"

            if i <= k:
                assert marker in prompt
            else:
                assert marker not in prompt

        return "80mg"

    # 기존 파일럿 결과가 보존되는지 확인한다.
    pilot_path = (
        tmp_path
        / "results"
        / "rag"
        / f"fixed_256_table_k{k}.jsonl"
    )

    pilot_path.parent.mkdir(parents=True, exist_ok=True)
    pilot_path.write_text("기존 파일럿 결과\n", encoding="utf-8")
    original_pilot = pilot_path.read_bytes()

    if use_default_path:
        output_path = (
            tmp_path
            / "results"
            / "retrieval-200"
            / "rag"
            / split
            / f"fixed_256_table_k{k}.jsonl"
        )
    else:
        output_path = tmp_path / "results" / "rag_answers.jsonl"

    rows = rag.run_rag_experiment(
        llm_fn=fake_llm,
        chunk_method="fixed_256",
        doc_format="table",
        k=k,
        output_path=None if use_default_path else output_path,
        split=split,
    )

    # Split별로 선택되어야 하는 환자를 확인한다.
    expected_patients = (
        ["P001", "P002", "P003"]
        if split == "all"
        else splits[split]
    )

    expected_questions = [
        question
        for question in questions
        if question["patient_id"] in expected_patients
    ]

    # 선택된 질문만 검색 및 생성에 사용되어야 한다.
    assert searched_patients == expected_patients
    assert searched_ks == [5] * len(expected_questions)
    assert len(llm_prompts) == len(expected_questions)
    assert len(rows) == len(expected_questions)

    for row, question in zip(rows, expected_questions):
        patient_id = question["patient_id"]

        assert row == {
            "qid": question["qid"],
            "chunk_method": "fixed_256",
            "doc_format": "table",
            "k": k,
            "retrieved_chunk_ids": [
                f"{patient_id}-table-fixed_256-{i:04d}"
                for i in range(1, k + 1)
            ],
            "answer": "80mg",
        }

    # 기존 파일럿 결과가 변경되지 않아야 한다.
    assert pilot_path.read_bytes() == original_pilot

    # 결과 저장 경로와 JSONL 내용을 확인한다.
    assert output_path.exists()

    with output_path.open("r", encoding="utf-8") as f:
        saved_rows = [json.loads(line) for line in f]

    assert saved_rows == rows


def test_run_rag_questions_preserves_partial_results(tmp_path):
    """중간에 LLM 오류가 발생해도 완료된 답변은 저장되는지 확인한다."""

    from src.evaluation.run_rag import run_rag_questions

    questions = [
        {
            "qid": f"q{i}",
            "patient_id": "p1",
            "question": f"질문 {i}",
        }
        for i in range(1, 4)
    ]

    def fake_search(search_input, k):
        return [
            {
                "chunk_id": "chunk_1",
                "text": "검사 결과는 정상입니다.",
            }
        ]

    call_count = 0

    def fake_llm(prompt):
        nonlocal call_count
        call_count += 1

        if call_count == 3:
            raise RuntimeError("LLM 호출 실패")

        return "정상"

    output_path = tmp_path / "rag_results.jsonl"

    with pytest.raises(RuntimeError, match="LLM 호출 실패"):
        run_rag_questions(
            questions=questions,
            search_fn=fake_search,
            llm_fn=fake_llm,
            chunk_method="fixed_128",
            doc_format="narrative",
            k=1,
            output_path=output_path,
        )

    # 오류 발생 전 완료된 두 질문의 결과가 저장되어 있어야 한다.
    with output_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    assert len(rows) == 2
    assert [row["qid"] for row in rows] == ["q1", "q2"]
    assert all(row["answer"] == "정상" for row in rows)


def test_run_rag_questions_resume(tmp_path):
    """기존 답변을 유지하고 완료되지 않은 질문만 실행한다."""
    from src.evaluation.run_rag import run_rag_questions

    questions = [
        {
            "qid": f"q{i}",
            "patient_id": "P001",
            "question": f"질문 {i}",
        }
        for i in range(1, 4)
    ]

    output_path = tmp_path / "answers.jsonl"

    # 첫 번째 질문은 이미 처리된 상태로 준비한다.
    existing_row = {
        "qid": "q1",
        "chunk_method": "fixed_256",
        "doc_format": "table",
        "k": 3,
        "retrieved_chunk_ids": ["old_chunk"],
        "answer": "기존 답변",
    }

    output_path.write_text(
        json.dumps(existing_row, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    searched_questions = []

    def fake_search(search_input, k):
        searched_questions.append(search_input["question"])
        return [{"chunk_id": "new_chunk", "text": "새로운 진료 기록"}]

    def fake_llm(prompt):
        return "새 답변"

    rows = run_rag_questions(
        questions=questions,
        search_fn=fake_search,
        llm_fn=fake_llm,
        chunk_method="fixed_256",
        doc_format="table",
        k=3,
        output_path=output_path,
        resume=True,
    )

    assert searched_questions == ["질문 2", "질문 3"]
    assert len(rows) == 3
    assert rows[0] == existing_row
    assert [row["qid"] for row in rows] == ["q1", "q2", "q3"]

    saved_rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert saved_rows == rows


def test_run_rag_questions_without_resume_overwrites(tmp_path):
    """resume=False이면 기존 결과를 덮어쓴다."""
    from src.evaluation.run_rag import run_rag_questions

    output_path = tmp_path / "answers.jsonl"
    output_path.write_text("기존 결과\n", encoding="utf-8")

    questions = [
        {
            "qid": "q1",
            "patient_id": "P001",
            "question": "현재 복용량은?",
        }
    ]

    def fake_search(search_input, k):
        return [{"chunk_id": "chunk_1", "text": "복용량 80mg"}]

    def fake_llm(prompt):
        return "80mg"

    rows = run_rag_questions(
        questions=questions,
        search_fn=fake_search,
        llm_fn=fake_llm,
        chunk_method="fixed_256",
        doc_format="table",
        k=3,
        output_path=output_path,
        resume=False,
    )

    assert len(rows) == 1

    saved_rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert saved_rows == rows


def test_run_rag_questions_resume_rejects_different_conditions(tmp_path):
    """기존 결과의 실험 조건이 다르면 재개하지 않는다."""
    from src.evaluation.run_rag import run_rag_questions

    output_path = tmp_path / "answers.jsonl"

    existing_row = {
        "qid": "q1",
        "chunk_method": "fixed_128",
        "doc_format": "table",
        "k": 3,
        "retrieved_chunk_ids": [],
        "answer": "기존 답변",
    }

    original_text = json.dumps(existing_row, ensure_ascii=False) + "\n"
    output_path.write_text(original_text, encoding="utf-8")

    def fake_search(search_input, k):
        raise AssertionError("조건이 다르면 검색하면 안 됩니다.")

    def fake_llm(prompt):
        raise AssertionError("조건이 다르면 LLM을 호출하면 안 됩니다.")

    with pytest.raises(ValueError, match="실험 조건이 다릅니다"):
        run_rag_questions(
            questions=[{
                "qid": "q2",
                "patient_id": "P001",
                "question": "질문 2",
            }],
            search_fn=fake_search,
            llm_fn=fake_llm,
            chunk_method="fixed_256",
            doc_format="table",
            k=3,
            output_path=output_path,
            resume=True,
        )

    assert output_path.read_text(encoding="utf-8") == original_text


def test_run_rag_questions_resume_rejects_duplicate_qids(tmp_path):
    """기존 결과에 중복 qid가 있으면 재개하지 않는다."""
    from src.evaluation.run_rag import run_rag_questions

    output_path = tmp_path / "answers.jsonl"

    existing_row = {
        "qid": "q1",
        "chunk_method": "fixed_256",
        "doc_format": "table",
        "k": 3,
        "retrieved_chunk_ids": [],
        "answer": "기존 답변",
    }

    line = json.dumps(existing_row, ensure_ascii=False) + "\n"
    original_text = line * 2
    output_path.write_text(original_text, encoding="utf-8")

    def fake_search(search_input, k):
        raise AssertionError("중복 qid가 있으면 검색하면 안 됩니다.")

    def fake_llm(prompt):
        raise AssertionError("중복 qid가 있으면 LLM을 호출하면 안 됩니다.")

    with pytest.raises(ValueError, match="중복 qid"):
        run_rag_questions(
            questions=[{
                "qid": "q1",
                "patient_id": "P001",
                "question": "질문 1",
            }],
            search_fn=fake_search,
            llm_fn=fake_llm,
            chunk_method="fixed_256",
            doc_format="table",
            k=3,
            output_path=output_path,
            resume=True,
        )

    assert output_path.read_text(encoding="utf-8") == original_text


@pytest.mark.parametrize("resume", [True, False])
def test_run_rag_questions_rejects_duplicate_input_qids(
    tmp_path, resume
):
    """입력 질문에 중복 qid가 있으면 실행하지 않는다."""

    from src.evaluation.run_rag import run_rag_questions

    output_path = tmp_path / "answers.jsonl"
    output_path.write_text("기존 결과\n", encoding="utf-8")
    original_bytes = output_path.read_bytes()

    questions = [
        {
            "qid": "q1",
            "patient_id": "P001",
            "question": "질문 1",
        },
        {
            "qid": "q1",
            "patient_id": "P001",
            "question": "질문 2",
        },
    ]

    def fake_search(search_input, k):
        raise AssertionError("중복 질문을 검색하면 안 됩니다.")

    def fake_llm(prompt):
        raise AssertionError("LLM을 호출하면 안 됩니다.")

    with pytest.raises(ValueError, match="입력 질문에 중복 qid"):
        run_rag_questions(
            questions=questions,
            search_fn=fake_search,
            llm_fn=fake_llm,
            chunk_method="fixed_256",
            doc_format="table",
            k=3,
            output_path=output_path,
            resume=resume,
        )

    # 검증 실패 시 기존 파일을 변경하지 않아야 한다.
    assert output_path.read_bytes() == original_bytes


def test_run_rag_questions_resume_rejects_unknown_qid(tmp_path):
    """현재 실행 대상에 없는 qid가 저장되어 있으면 재개하지 않는다."""

    from src.evaluation.run_rag import run_rag_questions

    output_path = tmp_path / "answers.jsonl"

    existing_row = {
        "qid": "train_q1",
        "chunk_method": "fixed_256",
        "doc_format": "table",
        "k": 3,
        "retrieved_chunk_ids": ["old_chunk"],
        "answer": "기존 답변",
    }

    output_path.write_text(
        json.dumps(existing_row, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    original_bytes = output_path.read_bytes()

    questions = [
        {
            "qid": "val_q1",
            "patient_id": "P002",
            "question": "Validation 질문",
        },
    ]

    def fake_search(search_input, k):
        raise AssertionError("다른 Split의 결과가 있으면 검색하면 안 됩니다.")

    def fake_llm(prompt):
        raise AssertionError("LLM을 호출하면 안 됩니다.")

    with pytest.raises(
        ValueError,
        match="현재 실험에 포함되지 않은 qid",
    ):
        run_rag_questions(
            questions=questions,
            search_fn=fake_search,
            llm_fn=fake_llm,
            chunk_method="fixed_256",
            doc_format="table",
            k=3,
            output_path=output_path,
            resume=True,
        )

    assert output_path.read_bytes() == original_bytes


def test_run_rag_experiment_rejects_invalid_split(
    tmp_path, monkeypatch
):
    """잘못된 Split은 검색 및 모델 로딩 전에 차단한다."""

    import src.evaluation.run_rag as rag
    import src.evaluation.run_evaluation as evaluation

    config = {
        "chunking": {"chunk_size_candidates": [256]},
        "retrieval": {
            "top_k_candidates": [1, 3, 5],
            "embedding_model": "fake-model",
        },
        "paths": {
            "questions": "questions.jsonl",
            "experiment_results_dir": "results/retrieval-200",
        },
    }

    monkeypatch.setattr(
        evaluation, "load_config", lambda: config
    )

    def fail_load_index(*args, **kwargs):
        raise AssertionError("잘못된 Split에서는 인덱스를 읽으면 안 됩니다.")

    monkeypatch.setattr(
        evaluation,
        "load_search_index",
        fail_load_index,
    )

    def fake_llm(prompt):
        raise AssertionError("LLM을 호출하면 안 됩니다.")

    output_path = tmp_path / "answers.jsonl"

    with pytest.raises(ValueError, match="split은"):
        rag.run_rag_experiment(
            llm_fn=fake_llm,
            chunk_method="fixed_256",
            doc_format="table",
            k=3,
            output_path=output_path,
            split="invalid",
        )

    assert not output_path.exists()


def test_run_rag_experiment_default_split():
    """기존 호출 방식의 기본 Split이 all인지 확인한다."""

    import inspect
    from src.evaluation.run_rag import run_rag_experiment

    signature = inspect.signature(run_rag_experiment)

    assert signature.parameters["split"].default == "all"