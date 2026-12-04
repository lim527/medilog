"""Full-document 비교 모듈의 생성, 평가 및 저장 테스트."""

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from src.evaluation import run_full_document as full
from src.evaluation import run_evaluation as evaluation
from src.evaluation.evaluate_retrieval import (
    evaluate_retrieval,
    read_jsonl,
)
from src.evaluation.run_rag import run_rag_question


@pytest.fixture
def fake_tokenizer(monkeypatch):
    """실제 모델 없이 토큰 계산과 호출 인자를 검증한다."""

    tokenizer = Mock(
        side_effect=lambda text, **kwargs: {
            "input_ids": list(range(len(text.split())))
        }
    )

    monkeypatch.setattr(
        full,
        "load_tokenizer",
        Mock(return_value=tokenizer),
    )

    monkeypatch.setattr(
        full,
        "extract_dates",
        Mock(return_value=["2026-10-01"]),
    )

    monkeypatch.setattr(
        full,
        "extract_drug_names",
        Mock(return_value=["암로디핀"]),
    )

    return tokenizer


@pytest.fixture
def records():
    """두 환자의 서술형·표형 원본 문서를 준비한다."""

    return [
        {
            "document_id": f"{patient_id}-{fmt}",
            "patient_id": patient_id,
            "format": fmt,
            "text": (
                f"{patient_id} {fmt}\n"
                "2026-10-01 암로디핀 5mg\n"
                "2026-10-10 암로디핀 10mg"
            ),
        }
        for patient_id in ("P001", "P002")
        for fmt in ("narrative", "table")
    ]


@pytest.fixture
def chunks(records, fake_tokenizer):
    """테스트용 가상 청크를 생성한다."""

    return full.build_full_document_chunks(records)


def test_build_full_document_chunk(records, fake_tokenizer):
    """전체 원문, 식별자, 오프셋 및 메타데이터를 보존한다."""

    record = records[0]

    chunk = full.build_full_document_chunk(record)

    assert chunk == {
        "chunk_id": "P001-narrative-full_document-0001",
        "patient_id": "P001",
        "document_id": "P001-narrative",
        "chunk_method": "full_document",
        "text": record["text"],
        "start": 0,
        "end": len(record["text"]),
        "token_count": len(record["text"].split()),
        "metadata": {
            "dates": ["2026-10-01"],
            "drugs": ["암로디핀"],
        },
        "source_spans": [
            {
                "start": 0,
                "end": len(record["text"]),
            }
        ],
    }

    fake_tokenizer.assert_called_once_with(
        record["text"],
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )


def test_long_document_is_not_truncated(
    records, fake_tokenizer
):
    """긴 문서도 전체 원문과 토큰 수를 유지한다."""

    record = {
        **records[0],
        "text": "암로디핀 " * 1500,
    }

    chunk = full.build_full_document_chunk(record)

    assert chunk["text"] == record["text"]
    assert chunk["token_count"] == 1500
    assert chunk["end"] == len(record["text"])

    fake_tokenizer.assert_called_once_with(
        record["text"],
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )


@pytest.mark.parametrize("text", ["", "   \n", None])
def test_rejects_empty_document(
    records, fake_tokenizer, text
):
    """비어 있거나 유효하지 않은 원본 문서를 거부한다."""

    record = {**records[0], "text": text}

    with pytest.raises(ValueError):
        full.build_full_document_chunk(record)

    fake_tokenizer.assert_not_called()


def test_rejects_invalid_format(records, fake_tokenizer):
    """지원하지 않는 문서 형식을 거부한다."""

    record = {**records[0], "format": "invalid"}

    with pytest.raises(ValueError):
        full.build_full_document_chunk(record)

    fake_tokenizer.assert_not_called()


def test_rejects_zero_tokens(records, fake_tokenizer):
    """토큰이 생성되지 않는 문서를 거부한다."""

    fake_tokenizer.side_effect = None
    fake_tokenizer.return_value = {"input_ids": []}

    with pytest.raises(ValueError):
        full.build_full_document_chunk(records[0])


def test_build_multiple_documents(records, chunks):
    """문서별로 가상 청크 하나를 생성한다."""

    assert len(chunks) == len(records)

    assert len({
        c["chunk_id"] for c in chunks
    }) == len(records)

    for record, chunk in zip(records, chunks):
        assert chunk["document_id"] == record["document_id"]
        assert chunk["patient_id"] == record["patient_id"]
        assert chunk["text"] == record["text"]


def test_rejects_duplicate_document_id(
    records, fake_tokenizer
):
    """중복 문서 ID를 거부한다."""

    duplicate = deepcopy(records[0])

    with pytest.raises(ValueError, match="중복 문서 ID"):
        full.build_full_document_chunks(
            [records[0], duplicate]
        )


def test_rejects_duplicate_patient_format(
    records, fake_tokenizer
):
    """문서 ID가 달라도 환자와 형식이 중복되면 거부한다."""

    duplicate = {
        **records[0],
        "document_id": "another-narrative",
    }

    with pytest.raises(ValueError, match="환자·문서 형식 중복"):
        full.build_full_document_chunks(
            [records[0], duplicate]
        )


@pytest.mark.parametrize("fmt", ["narrative", "table"])
@pytest.mark.parametrize("patient_id", ["P001", "P002"])
def test_selects_correct_document(
    records, chunks, fmt, patient_id
):
    """지정된 환자와 문서 형식의 전체 원문만 선택한다."""

    search_fn = full.create_full_document_search_fn(
        records,
        chunks,
        doc_format=fmt,
    )

    result = search_fn(
        {"patient_id": patient_id},
        1,
    )

    assert len(result) == 1
    assert result[0]["patient_id"] == patient_id

    assert result[0]["document_id"] == (
        f"{patient_id}-{fmt}"
    )

    expected = next(
        r for r in records
        if r["patient_id"] == patient_id
        and r["format"] == fmt
    )

    assert result[0]["text"] == expected["text"]


def test_selection_does_not_depend_on_gold(
    records, chunks
):
    """정답 및 질문 내용 변경이 문서 선택에 영향을 주지 않는다."""

    search_fn = full.create_full_document_search_fn(
        records,
        chunks,
        doc_format="narrative",
    )

    expected = search_fn(
        {"patient_id": "P001"},
        1,
    )

    result = search_fn(
        {
            "patient_id": "P001",
            "question": "다른 질문",
            "answer": "GOLD_ANSWER_SENTINEL",
            "gold_evidence_spans": ["GOLD_SENTINEL"],
            "distractor_rx_ids": ["DISTRACTOR_SENTINEL"],
        },
        1,
    )

    assert result == expected


@pytest.mark.parametrize("k", [0, 2, 3, 5, -1])
def test_selection_rejects_invalid_k(
    records, chunks, k
):
    """호환용 K=1 이외의 값을 거부한다."""

    search_fn = full.create_full_document_search_fn(
        records,
        chunks,
        doc_format="table",
    )

    with pytest.raises(ValueError):
        search_fn({"patient_id": "P001"}, k)


def test_selection_rejects_unknown_patient(
    records, chunks
):
    """없는 환자의 문서를 다른 환자로 대체하지 않는다."""

    search_fn = full.create_full_document_search_fn(
        records,
        chunks,
        doc_format="narrative",
    )

    with pytest.raises(ValueError):
        search_fn({"patient_id": "P999"}, 1)


def test_selection_rejects_invalid_format(
    records, chunks
):
    """지원하지 않는 문서 선택 형식을 거부한다."""

    with pytest.raises(ValueError):
        full.create_full_document_search_fn(
            records,
            chunks,
            doc_format="invalid",
        )


@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("patient_id", "P999"),
        ("text", "변경된 원문"),
        ("chunk_method", "fixed_256"),
        ("start", 1),
        ("end", 1),
        ("source_spans", [{"start": 1, "end": 2}]),
    ],
)
def test_selection_rejects_modified_chunk(
    records, chunks, field, invalid_value
):
    """원본과 불일치하는 가상 청크를 거부한다."""

    modified = deepcopy(chunks)
    modified[0][field] = invalid_value

    with pytest.raises(ValueError):
        full.create_full_document_search_fn(
            records,
            modified,
            doc_format="narrative",
        )


def test_selection_rejects_missing_chunk(
    records, chunks
):
    """원본 문서에 대응하는 가상 청크가 없으면 거부한다."""

    with pytest.raises(ValueError):
        full.create_full_document_search_fn(
            records,
            chunks[:-1],
            doc_format="narrative",
        )


def test_selection_rejects_duplicate_chunk(
    records, chunks
):
    """문서별 가상 청크가 중복되면 거부한다."""

    with pytest.raises(ValueError):
        full.create_full_document_search_fn(
            records,
            chunks + [deepcopy(chunks[0])],
            doc_format="narrative",
        )


@pytest.fixture
def evaluation_data(records):
    """정답 근거와 이전 처방 혼입 근거를 준비한다."""

    required_spans = []
    distractor_spans = []

    for record in records:
        if record["patient_id"] != "P001":
            continue

        text = record["text"]
        document_id = record["document_id"]

        value_start = text.index("10mg")
        date_start = text.index("2026-10-10")
        drug_start = text.rindex("암로디핀")
        distractor_start = text.index("5mg")

        required_spans.extend([
            {
                "document_id": document_id,
                "start": value_start,
                "end": value_start + len("10mg"),
                "roles": ["value"],
                "hard": record["format"] == "narrative",
            },
            {
                "document_id": document_id,
                "start": date_start,
                "end": date_start + len("2026-10-10"),
                "roles": ["date"],
                "hard": False,
            },
            {
                "document_id": document_id,
                "start": drug_start,
                "end": drug_start + len("암로디핀"),
                "roles": ["drug"],
                "hard": False,
            },
        ])

        distractor_spans.append({
            "document_id": document_id,
            "start": distractor_start,
            "end": distractor_start + len("5mg"),
        })

    questions = [
        {
            "qid": "P001-Q1",
            "patient_id": "P001",
            "question": "현재 복용량은 얼마인가요?",
            "question_type": "current_dose",
            "answer": "10mg",
            "gold_rx_ids": ["RX002"],
            "gold_evidence_spans": required_spans,
            "required_evidence_spans": required_spans,
            "distractor_rx_ids": ["RX001"],
        }
    ]

    rx_spans = {
        "RX001": distractor_spans,
    }

    return questions, rx_spans


@pytest.mark.parametrize("fmt", ["narrative", "table"])
def test_retrieval_evaluation_compatibility(
    records, chunks, evaluation_data, fmt
):
    """기존 근거 확보 평가 함수를 그대로 사용할 수 있다."""

    questions, rx_spans = evaluation_data

    search_fn = full.create_full_document_search_fn(
        records,
        chunks,
        doc_format=fmt,
    )

    result = evaluate_retrieval(
        questions=questions,
        search_fn=search_fn,
        top_k_candidates=[1],
        fmt=fmt,
        rx_spans=rx_spans,
        chunk_method="full_document",
    )

    assert len(result["rows"]) == 1

    row = result["rows"][0]

    assert row["qid"] == "P001-Q1"
    assert row["chunk_method"] == "full_document"
    assert row["doc_format"] == fmt
    assert row["k"] == 1
    assert row["evidence_recall"] == 1
    assert row["relation_complete"] == 1
    assert row["relation_complete_no_date"] == 1
    assert row["rx_evidence_complete"] == 1
    assert row["distractor_contamination"] == 1
    assert row["hard"] == int(fmt == "narrative")

    selected = search_fn(questions[0], 1)[0]

    assert row["retrieved_chunk_ids"] == [
        selected["chunk_id"]
    ]

    assert row["retrieved_token_count"] == (
        selected["token_count"]
    )


def test_contamination_without_distractor(
    records, chunks, evaluation_data
):
    """Distractor가 없는 질문은 혼입률 분모에서 제외한다."""

    questions, rx_spans = evaluation_data

    question = {
        **questions[0],
        "distractor_rx_ids": [],
    }

    search_fn = full.create_full_document_search_fn(
        records,
        chunks,
        doc_format="narrative",
    )

    result = evaluate_retrieval(
        questions=[question],
        search_fn=search_fn,
        top_k_candidates=[1],
        fmt="narrative",
        rx_spans=rx_spans,
        chunk_method="full_document",
    )

    assert result["rows"][0]["has_distractor"] == 0
    assert result["rows"][0]["distractor_contamination"] == 0

    assert (
        result["summary"][1]["all"]["distractor_contamination"]
        is None
    )


def test_full_document_rag_compatibility(
    records, chunks, evaluation_data
):
    """기존 RAG 답변 생성 함수에 전체 문서를 전달한다."""

    questions, _ = evaluation_data

    question = {
        **questions[0],
        "answer": "GOLD_ANSWER_SENTINEL",
    }

    select_document = full.create_full_document_search_fn(
        records,
        chunks,
        doc_format="narrative",
    )

    selected = select_document(
        {"patient_id": "P001"},
        1,
    )[0]

    def search_fn(search_input, k):
        assert set(search_input) == {
            "question", "patient_id"
        }

        return select_document(search_input, k)

    def fake_llm(prompt):
        # 전체 원문이 프롬프트에 포함되어야 한다.
        assert selected["text"] in prompt

        # 다른 환자의 원문은 포함하지 않는다.
        assert "P002 narrative" not in prompt

        # 정답 필드가 프롬프트에 전달되지 않아야 한다.
        assert "GOLD_ANSWER_SENTINEL" not in prompt

        return "10mg"

    row = run_rag_question(
        question=question,
        search_fn=search_fn,
        llm_fn=fake_llm,
        chunk_method="full_document",
        doc_format="narrative",
        k=1,
    )

    assert row == {
        "qid": question["qid"],
        "chunk_method": "full_document",
        "doc_format": "narrative",
        "k": 1,
        "retrieved_chunk_ids": [
            selected["chunk_id"]
        ],
        "answer": "10mg",
    }


@pytest.fixture
def save_results(tmp_path, records, chunks, evaluation_data):
    """저장 검증에 사용할 평가 결과를 준비한다."""

    questions, rx_spans = evaluation_data

    rows = []

    for fmt in ("narrative", "table"):
        search_fn = full.create_full_document_search_fn(
            records,
            chunks,
            doc_format=fmt,
        )

        result = evaluate_retrieval(
            questions=questions,
            search_fn=search_fn,
            top_k_candidates=[1],
            fmt=fmt,
            rx_spans=rx_spans,
            chunk_method="full_document",
        )

        rows.extend(result["rows"])

    return {
        "chunks": chunks,
        "metadata": {
            "chunk_method": "full_document",
            "split": "val",
            "n_chunks": len(chunks),
            "n_result_rows": len(rows),
        },
        "rows": rows,
        "output_dir": (
            tmp_path / "full_document" / "val"
        ),
    }


def test_save_and_reload_results(save_results):
    """세 결과 파일의 저장 및 복원 결과가 일치한다."""

    full.save_full_document_results(save_results)

    output_dir = save_results["output_dir"]

    assert {
        p.name for p in output_dir.iterdir()
    } == {
        "chunks.json",
        "metadata.json",
        "retrieval_results.jsonl",
    }

    saved_chunks = json.loads(
        (output_dir / "chunks.json").read_text(
            encoding="utf-8"
        )
    )

    saved_metadata = json.loads(
        (output_dir / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    saved_rows = read_jsonl(
        str(output_dir / "retrieval_results.jsonl")
    )

    assert saved_chunks == save_results["chunks"]
    assert saved_metadata == save_results["metadata"]
    assert saved_rows == save_results["rows"]

    chunks_by_id = {
        c["chunk_id"]: c for c in saved_chunks
    }

    for row in saved_rows:
        chunk = chunks_by_id[
            row["retrieved_chunk_ids"][0]
        ]

        assert chunk["patient_id"] == row["patient_id"]
        assert chunk["token_count"] == (
            row["retrieved_token_count"]
        )


def test_save_rejects_overwrite(save_results):
    """기존 결과 파일을 변경하지 않는다."""

    full.save_full_document_results(save_results)

    output_dir = save_results["output_dir"]

    before = {
        p.name: p.read_bytes()
        for p in output_dir.iterdir()
    }

    with pytest.raises(FileExistsError):
        full.save_full_document_results(save_results)

    after = {
        p.name: p.read_bytes()
        for p in output_dir.iterdir()
    }

    assert before == after


def test_save_rejects_existing_empty_directory(
    save_results
):
    """기존 결과 디렉터리가 비어 있어도 덮어쓰지 않는다."""

    output_dir = save_results["output_dir"]
    output_dir.mkdir(parents=True)

    with pytest.raises(FileExistsError):
        full.save_full_document_results(save_results)

    assert list(output_dir.iterdir()) == []


def test_save_failure_leaves_no_partial_results(
    monkeypatch, save_results
):
    """저장 중 오류가 발생해도 불완전한 결과를 남기지 않는다."""

    output_dir = save_results["output_dir"]

    original_save = evaluation.save_retrieval_results

    def fail_save(rows, output_path):
        # 일부 파일이 작성된 뒤 오류가 발생하는 상황을 재현한다.
        output_path.write_text(
            "불완전한 결과",
            encoding="utf-8",
        )

        raise OSError("저장 실패")

    monkeypatch.setattr(
        evaluation,
        "save_retrieval_results",
        fail_save,
    )

    with pytest.raises(OSError, match="저장 실패"):
        full.save_full_document_results(save_results)

    # 최종 결과와 임시 디렉터리가 남지 않아야 한다.
    assert not output_dir.exists()
    assert list(output_dir.parent.iterdir()) == []

    # 오류를 제거한 뒤 정상적으로 다시 저장할 수 있어야 한다.
    monkeypatch.setattr(
        evaluation,
        "save_retrieval_results",
        original_save,
    )

    full.save_full_document_results(save_results)

    assert output_dir.exists()
    assert (output_dir / "chunks.json").is_file()
    assert (output_dir / "metadata.json").is_file()
    assert (output_dir / "retrieval_results.jsonl").is_file()


@pytest.mark.parametrize("fmt", ["narrative", "table"])
@pytest.mark.parametrize(
    "predicted, expected_match, expected_correct, expected_mislink",
    [
        ("10mg", "exact", 1, 0),
        ("5mg", "wrong", 0, 1),
        ("15mg", "wrong", 0, 0),
        ("5mg에서 10mg으로 변경되었습니다.", "contains", 0, 0),
    ],
)
def test_full_document_answer_evaluation(
    records,
    chunks,
    evaluation_data,
    fmt,
    predicted,
    expected_match,
    expected_correct,
    expected_mislink,
):
    """전체 문서의 답변 생성·채점·오연결 평가 연동을 검증한다."""

    from src.evaluation.evaluate_answers import (
        evaluate_answers,
        join_with_retrieval,
    )

    questions, rx_spans = evaluation_data

    # 답변 평가에서만 사용하는 가상 환자 정답 데이터
    patient = {
        "patient_id": "P001",
        "visits": [
            {
                "visit_id": "P001-V1",
                "date": "2026-10-01",
                "prescriptions": [
                    {
                        "rx_id": "RX001",
                        "drug_id": "D1",
                        "drug": "암로디핀",
                        "dose": "5mg",
                        "freq": "1일 1회",
                        "status": "new",
                    }
                ],
            },
            {
                "visit_id": "P001-V2",
                "date": "2026-10-10",
                "prescriptions": [
                    {
                        "rx_id": "RX002",
                        "drug_id": "D1",
                        "drug": "암로디핀",
                        "dose": "10mg",
                        "freq": "1일 1회",
                        "status": "dose_change",
                    }
                ],
            },
        ],
    }

    search_fn = full.create_full_document_search_fn(
        records,
        chunks,
        doc_format=fmt,
    )

    # 기존 근거 확보 평가 함수를 사용한다.
    retrieval_result = evaluate_retrieval(
        questions=questions,
        search_fn=search_fn,
        top_k_candidates=[1],
        fmt=fmt,
        rx_spans=rx_spans,
        chunk_method="full_document",
    )

    # 실제 LLM 대신 지정된 답변을 반환한다.
    fake_llm = Mock(return_value=predicted)

    answer = run_rag_question(
        question=questions[0],
        search_fn=search_fn,
        llm_fn=fake_llm,
        chunk_method="full_document",
        doc_format=fmt,
        k=1,
    )

    fake_llm.assert_called_once()

    # 검색 평가와 답변 생성에서 사용한 청크가 같아야 한다.
    assert answer["retrieved_chunk_ids"] == (
        retrieval_result["rows"][0]["retrieved_chunk_ids"]
    )

    chunks_by_id = {
        c["chunk_id"]: c for c in chunks
    }

    # 기존 답변 평가 함수를 그대로 사용한다.
    result = evaluate_answers(
        questions=questions,
        generated_answers=[answer],
        drug_names=["암로디핀"],
        patients_by_id={"P001": patient},
        chunks_by_id=chunks_by_id,
        rx_spans=rx_spans,
    )

    assert len(result["rows"]) == 1

    row = result["rows"][0]

    assert row["answer_match"] == expected_match
    assert row["answer_correct"] == expected_correct
    assert row["mislink_error"] == expected_mislink
    assert row["mislink_confirmed"] == expected_mislink
    assert row["has_distractor"] == 1

    # 조건별 답변 평가 집계를 확인한다.
    summary = result["summary"][
        f"full_document|{fmt}|1"
    ]

    assert summary["n"] == 1
    assert summary["n_with_distractor"] == 1
    assert summary["accuracy"] == expected_correct

    assert summary["lenient_accuracy"] == int(
        expected_match != "wrong"
    )

    assert summary["mislink_rate"] == expected_mislink

    assert (
        summary["mislink_confirmed_rate"]
        == expected_mislink
    )

    # 검색 평가와 답변 평가를 공통 키로 결합한다.
    joined = join_with_retrieval(
        retrieval_result["rows"],
        result["rows"],
    )

    assert len(joined) == 1

    combined = joined[0]

    assert combined["qid"] == questions[0]["qid"]
    assert combined["chunk_method"] == "full_document"
    assert combined["doc_format"] == fmt
    assert combined["k"] == 1

    assert combined["evidence_recall"] == 1
    assert combined["relation_complete"] == 1
    assert combined["distractor_contamination"] == 1

    assert combined["answer_correct"] == expected_correct
    assert combined["mislink_error"] == expected_mislink
    assert combined["mislink_confirmed"] == expected_mislink


@pytest.fixture
def full_document_run_data(
    monkeypatch,
    tmp_path,
    records,
    evaluation_data,
    fake_tokenizer,
):
    """전체 실행 함수의 split 검증용 데이터를 준비한다."""

    from src.retrieval import build_indexes
    from src.preprocess import split_dataset

    all_records = deepcopy(records)

    # P003 환자의 서술형·표형 문서를 추가한다.
    for record in records:
        if record["patient_id"] == "P002":
            all_records.append({
                **record,
                "patient_id": "P003",
                "document_id": (
                    f"P003-{record['format']}"
                ),
                "text": record["text"].replace(
                    "P002", "P003"
                ),
            })

    splits = {
        "train": ["P002"],
        "val": ["P001"],
        "test": ["P003"],
    }

    questions, rx_spans = deepcopy(evaluation_data)

    # 실제 프로젝트 설정과 결과 경로를 변경하지 않는다.
    config = deepcopy(evaluation.CONFIG)

    config["paths"]["records"] = (
        "data/synthetic/records.jsonl"
    )

    config["paths"]["splits_dir"] = "data/splits"

    config["paths"]["experiment_results_dir"] = (
        "results/test-experiment"
    )

    monkeypatch.setattr(
        evaluation, "CONFIG", config
    )

    monkeypatch.setattr(
        evaluation, "PROJECT_ROOT", tmp_path
    )

    load_records_mock = Mock(
        return_value=all_records
    )

    load_splits_mock = Mock(
        return_value=splits
    )

    load_evaluation_data_mock = Mock(
        return_value=(questions, rx_spans)
    )

    monkeypatch.setattr(
        build_indexes,
        "load_records",
        load_records_mock,
    )

    monkeypatch.setattr(
        split_dataset,
        "load_splits",
        load_splits_mock,
    )

    monkeypatch.setattr(
        evaluation,
        "load_evaluation_data",
        load_evaluation_data_mock,
    )

    return {
        "records": all_records,
        "splits": splits,
        "questions": questions,
        "rx_spans": rx_spans,
        "config": config,
        "project_root": tmp_path,
        "load_records_mock": load_records_mock,
        "load_splits_mock": load_splits_mock,
        "load_evaluation_data_mock": (
            load_evaluation_data_mock
        ),
    }


def test_run_full_document_validation_only(
    full_document_run_data,
    fake_tokenizer,
):
    """Validation 문서와 질문만 평가하고 저장하지 않는다."""

    from src.retrieval.build_indexes import (
        compute_dataset_hash,
    )

    data = full_document_run_data

    results = full.run_full_document_evaluation()

    metadata = results["metadata"]
    chunks = results["chunks"]
    rows = results["rows"]

    # 공통 설정에 정의된 경로를 사용하는지 확인한다.
    data["load_records_mock"].assert_called_once_with(
        data["project_root"]
        / data["config"]["paths"]["records"]
    )

    data["load_splits_mock"].assert_called_once_with(
        data["project_root"]
        / data["config"]["paths"]["splits_dir"]
    )

    data[
        "load_evaluation_data_mock"
    ].assert_called_once_with(split="val")

    # Validation 환자의 문서만 선택해야 한다.
    assert metadata["split"] == "val"
    assert metadata["patient_ids"] == ["P001"]
    assert metadata["n_patients"] == 1
    assert metadata["n_documents"] == 2
    assert metadata["n_chunks"] == 2
    assert metadata["n_questions"] == 1
    assert metadata["n_result_rows"] == 2

    # 데이터셋 해시는 전체 원본 문서를 기준으로 한다.
    assert metadata["dataset_hash"] == (
        compute_dataset_hash(data["records"])
    )

    assert metadata["retrieval_enabled"] is False
    assert metadata["embedding_enabled"] is False
    assert metadata["truncation"] is False
    assert metadata["add_special_tokens"] is False
    assert metadata["k"] == 1

    assert (
        metadata["k_is_compatibility_placeholder"]
        is True
    )

    assert len(chunks) == 2
    assert len(rows) == 2

    assert {
        c["patient_id"] for c in chunks
    } == {"P001"}

    assert {
        r["patient_id"] for r in rows
    } == {"P001"}

    # Train·Test 문서는 토큰 계산에도 사용하지 않는다.
    assert fake_tokenizer.call_count == 2

    expected_records = [
        record
        for record in data["records"]
        if record["patient_id"] == "P001"
    ]

    assert {
        call.args[0]
        for call in fake_tokenizer.call_args_list
    } == {
        record["text"]
        for record in expected_records
    }

    # 모든 질문·문서 형식의 평가 결과가 존재해야 한다.
    expected_keys = {
        ("P001-Q1", "full_document", "narrative", 1),
        ("P001-Q1", "full_document", "table", 1),
    }

    actual_keys = {
        (
            row["qid"],
            row["chunk_method"],
            row["doc_format"],
            row["k"],
        )
        for row in rows
    }

    assert actual_keys == expected_keys

    chunks_by_id = {
        c["chunk_id"]: c for c in chunks
    }

    for row in rows:
        assert len(row["retrieved_chunk_ids"]) == 1

        chunk = chunks_by_id[
            row["retrieved_chunk_ids"][0]
        ]

        assert chunk["patient_id"] == row["patient_id"]

        assert chunk["document_id"] == (
            f"P001-{row['doc_format']}"
        )

        assert chunk["token_count"] == (
            row["retrieved_token_count"]
        )

        assert row["evidence_recall"] == 1
        assert row["relation_complete"] == 1
        assert row["relation_complete_no_date"] == 1
        assert row["rx_evidence_complete"] == 1
        assert row["distractor_contamination"] == 1

    # 문서 형식별 평가 집계를 확인한다.
    assert set(results["summaries"]) == {
        "narrative", "table"
    }

    for summary in results["summaries"].values():
        assert summary["n"] == 1
        assert summary["all"]["relation_complete"] == 1

    # 기존 검색 결과와 분리된 경로를 사용한다.
    expected_output_dir = (
        data["project_root"]
        / data["config"]["paths"]["experiment_results_dir"]
        / "full_document"
        / "val"
    )

    assert results["output_dir"] == expected_output_dir

    # 평가 함수만 호출하면 결과를 저장하지 않는다.
    assert not expected_output_dir.exists()
    assert not expected_output_dir.parent.exists()


@pytest.mark.parametrize(
    "invalid_patient_id",
    ["P002", "P003", "P999"],
)
def test_run_rejects_non_validation_question(
    full_document_run_data,
    invalid_patient_id,
):
    """Train·Test·미등록 환자의 평가 질문을 거부한다."""

    data = full_document_run_data

    data["questions"][0]["patient_id"] = (
        invalid_patient_id
    )

    with pytest.raises(
        ValueError,
        match="Validation 환자와 평가 질문",
    ):
        full.run_full_document_evaluation()


def test_run_rejects_missing_validation_question(
    full_document_run_data,
):
    """평가 질문이 없는 Validation 환자를 감지한다."""

    data = full_document_run_data

    data["questions"].clear()

    with pytest.raises(
        ValueError,
        match="Validation 환자와 평가 질문",
    ):
        full.run_full_document_evaluation()


def test_run_rejects_duplicate_question_id(
    full_document_run_data,
):
    """중복 평가 질문 ID를 거부한다."""

    data = full_document_run_data

    data["questions"].append(
        deepcopy(data["questions"][0])
    )

    with pytest.raises(
        ValueError,
        match="중복 평가 질문 ID",
    ):
        full.run_full_document_evaluation()


@pytest.mark.parametrize(
    "fmt", ["narrative", "table"]
)
def test_run_rejects_missing_document(
    full_document_run_data,
    fmt,
):
    """Validation 환자의 문서 형식 누락을 감지한다."""

    data = full_document_run_data

    data["records"][:] = [
        record
        for record in data["records"]
        if not (
            record["patient_id"] == "P001"
            and record["format"] == fmt
        )
    ]

    with pytest.raises(
        ValueError,
        match="Validation 환자의 문서 형식",
    ):
        full.run_full_document_evaluation()


def test_run_rejects_duplicate_document(
    full_document_run_data,
):
    """Validation 환자의 동일 형식 문서 중복을 감지한다."""

    data = full_document_run_data

    duplicate = {
        **data["records"][0],
        "document_id": "P001-duplicate-narrative",
    }

    data["records"].append(duplicate)

    with pytest.raises(
        ValueError,
        match="Validation 환자의 문서 형식",
    ):
        full.run_full_document_evaluation()


def test_run_full_document_test_split(
    full_document_run_data,
    fake_tokenizer,
):
    """Test 문서와 질문만 평가하고 Validation 결과를 보존한다."""

    data = full_document_run_data

    # 기존 가상 평가 질문을 Test 환자 기준으로 변환한다.
    questions = deepcopy(data["questions"])
    rx_spans = deepcopy(data["rx_spans"])

    for question in questions:
        question["qid"] = "P003-Q1"
        question["patient_id"] = "P003"

        for field in (
            "gold_evidence_spans",
            "required_evidence_spans",
        ):
            for span in question[field]:
                span["document_id"] = (
                    span["document_id"].replace("P001", "P003")
                )

    for spans in rx_spans.values():
        for span in spans:
            span["document_id"] = (
                span["document_id"].replace("P001", "P003")
            )

    data["load_evaluation_data_mock"].return_value = (
        questions,
        rx_spans,
    )

    # 기존 Validation 결과를 모사하는 파일을 생성한다.
    output_root = (
        data["project_root"]
        / data["config"]["paths"]["experiment_results_dir"]
        / "full_document"
    )

    val_dir = output_root / "val"
    val_dir.mkdir(parents=True)

    sentinel = val_dir / "existing_result.json"
    sentinel.write_bytes(b"validation-result")

    # Test 평가를 실행한다.
    results = full.run_full_document_evaluation(
        split="test"
    )

    data["load_evaluation_data_mock"].assert_called_once_with(
        split="test"
    )

    metadata = results["metadata"]

    assert metadata["split"] == "test"
    assert metadata["patient_ids"] == ["P003"]
    assert metadata["n_patients"] == 1
    assert metadata["n_documents"] == 2
    assert metadata["n_chunks"] == 2
    assert metadata["n_questions"] == 1
    assert metadata["n_result_rows"] == 2

    assert metadata["retrieval_enabled"] is False
    assert metadata["embedding_enabled"] is False

    assert {
        c["patient_id"] for c in results["chunks"]
    } == {"P003"}

    assert {
        r["patient_id"] for r in results["rows"]
    } == {"P003"}

    assert fake_tokenizer.call_count == 2

    assert {
        call.args[0]
        for call in fake_tokenizer.call_args_list
    } == {
        record["text"]
        for record in data["records"]
        if record["patient_id"] == "P003"
    }

    assert {
        (
            row["qid"],
            row["chunk_method"],
            row["doc_format"],
            row["k"],
        )
        for row in results["rows"]
    } == {
        ("P003-Q1", "full_document", "narrative", 1),
        ("P003-Q1", "full_document", "table", 1),
    }

    for row in results["rows"]:
        assert row["evidence_recall"] == 1
        assert row["relation_complete"] == 1
        assert row["distractor_contamination"] == 1

    # Test 전용 경로에 저장한다.
    test_dir = output_root / "test"

    assert results["output_dir"] == test_dir
    assert not test_dir.exists()

    full.save_full_document_results(results)

    assert {
        p.name for p in test_dir.iterdir()
    } == {
        "chunks.json",
        "metadata.json",
        "retrieval_results.jsonl",
    }

    saved_metadata = json.loads(
        (test_dir / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert saved_metadata == metadata

    saved_rows = read_jsonl(
        str(test_dir / "retrieval_results.jsonl")
    )

    assert saved_rows == results["rows"]

    # 기존 Validation 결과가 변경되지 않아야 한다.
    assert sentinel.read_bytes() == b"validation-result"
    assert list(val_dir.iterdir()) == [sentinel]


@pytest.mark.parametrize(
    "split",
    ["all", "train", "invalid"],
)
def test_run_full_document_rejects_invalid_split(
    full_document_run_data,
    split,
):
    """지원하지 않는 split을 거부한다."""

    with pytest.raises(
        ValueError,
        match="지원하지 않는 split",
    ):
        full.run_full_document_evaluation(split=split)

    full_document_run_data[
        "load_records_mock"
    ].assert_not_called()

    full_document_run_data[
        "load_evaluation_data_mock"
    ].assert_not_called()


def test_run_full_document_rejects_validation_question_in_test(
    full_document_run_data,
):
    """Test 실행에서 Validation 질문을 거부한다."""

    with pytest.raises(
        ValueError,
        match="Test 환자와 평가 질문",
    ):
        full.run_full_document_evaluation(split="test")