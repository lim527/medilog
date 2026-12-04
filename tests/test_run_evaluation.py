"""검색 평가 실행 모듈의 테스트."""

from unittest.mock import Mock, call

import pytest
from src.evaluation import run_evaluation


def test_create_search_fn_passes_correct_arguments(monkeypatch):
    """평가용 검색 함수가 질문과 환자 정보를 올바르게 전달하는지 확인한다."""

    # 실제 검색 대신 사용할 가짜 검색 함수
    mock_search = Mock(return_value=[{"chunk_id": "C001"}])
    monkeypatch.setattr(run_evaluation, "search", mock_search)

    # 모델, 인덱스, 청크는 실제로 불러오지 않는다.
    model = object()
    index = object()
    chunks = []

    # 평가용 검색 함수 생성
    search_fn = run_evaluation.create_search_fn(model, index, chunks)

    # 평가 질문 (정답 필드는 검색에 사용하지 않아야 한다.)
    question = {
        "qid": "P001-Q1",
        "question": "이 약은 하루에 몇 번 복용해야 하나요?",
        "patient_id": "P001",
        "answer": "하루 2번",
    }

    # 검색 실행
    results = search_fn(question, 3)

    # 검색 함수에 전달된 인자 검증
    mock_search.assert_called_once_with(
        query=question["question"],
        model=model,
        index=index,
        chunks=chunks,
        top_k=3,
        patient_id="P001",
        doc_format="table",
    )

    # 검색 결과가 그대로 반환되는지 확인
    assert results == [{"chunk_id": "C001"}]


def test_create_search_fn_with_narrative(monkeypatch):
    """narrative 문서 형식이 검색 함수에 올바르게 전달되는지 확인한다."""

    # 실제 검색 대신 사용할 가짜 검색 함수
    mock_search = Mock(return_value=[{"chunk_id": "C002"}])
    monkeypatch.setattr(run_evaluation, "search", mock_search)

    # 테스트용 모델, 인덱스, 청크
    model = object()
    index = object()
    chunks = []

    # narrative 문서 형식으로 검색 함수 생성
    search_fn = run_evaluation.create_search_fn(
        model, index, chunks, doc_format="narrative"
    )

    # 테스트용 질문
    question = {
        "qid": "P001-Q2",
        "question": "현재 복용 중인 약은 무엇인가요?",
        "patient_id": "P001",
    }

    # 검색 실행
    results = search_fn(question, 3)

    # narrative 형식으로 검색했는지 확인
    mock_search.assert_called_once_with(
        query=question["question"],
        model=model,
        index=index,
        chunks=chunks,
        top_k=3,
        patient_id="P001",
        doc_format="narrative",
    )

    # 검색 결과 확인
    assert results == [{"chunk_id": "C002"}]


def _prepare_test_index(
    monkeypatch,
    tmp_path,
    chunk_method,
    chunks,
    vector_count,
):
    """인덱스 로딩 테스트에 필요한 임시 파일을 준비한다."""

    import json
    from copy import deepcopy

    # 실제 실험 설정과 테스트 설정을 분리한다.
    config = deepcopy(run_evaluation.CONFIG)
    config["retrieval"].pop("index_sources", None)

    monkeypatch.setattr(
        run_evaluation, "CONFIG", config
    )

    monkeypatch.setattr(
        run_evaluation, "PROJECT_ROOT", tmp_path
    )

    # 실제 실험 결과와 분리된 임시 인덱스 경로
    index_root = (
        tmp_path / "results" / "retrieval-200" / "indexes"
    )

    monkeypatch.setattr(
        run_evaluation,
        "get_index_root",
        lambda config=None: index_root,
    )

    index_dir = index_root / chunk_method / "all"
    index_dir.mkdir(parents=True)

    # 테스트용 원본 문서
    records = [
        {
            "document_id": "P001-table",
            "patient_id": "P001",
            "format": "table",
            "text": "첫 번째 청크 두 번째 청크",
        }
    ]

    # 테스트용 원본 문서 파일 생성
    records_path = (
        tmp_path / run_evaluation.CONFIG["paths"]["records"]
    )
    records_path.parent.mkdir(parents=True, exist_ok=True)

    with records_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # 원본 문서의 데이터셋 해시 계산
    dataset_hash = run_evaluation.compute_dataset_hash(records)

    # 청크 파일 생성
    with (index_dir / "chunks.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(chunks, f, ensure_ascii=False)

    # 메타데이터 파일 생성
    metadata = {
        "embedding_model": run_evaluation.EMBEDDING_MODEL,
        "embedding_dim": 4,
        "chunk_method": chunk_method,
        "dataset_hash": dataset_hash,
    }

    with (index_dir / "metadata.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(metadata, f, ensure_ascii=False)

    # 파일 존재 여부 검사를 위한 임시 FAISS 파일
    (index_dir / "index.faiss").touch()

    # 실제 FAISS 파일 대신 가짜 인덱스를 반환한다.
    mock_index = Mock()
    mock_index.ntotal = vector_count
    mock_index.d = 4

    mock_read_index = Mock(return_value=mock_index)

    monkeypatch.setattr(
        run_evaluation.faiss,
        "read_index",
        mock_read_index,
    )

    return index_dir, records_path, mock_index, mock_read_index


def test_load_search_index(monkeypatch, tmp_path):
    """FAISS 인덱스와 청크 데이터를 정상적으로 불러오는지 확인한다."""

    chunk_method = "fixed_128"

    chunks = [
        {"chunk_id": "C001", "text": "첫 번째 청크"},
        {"chunk_id": "C002", "text": "두 번째 청크"},
    ]

    index_dir, _, mock_index, mock_read_index = (
        _prepare_test_index(
            monkeypatch,
            tmp_path,
            chunk_method,
            chunks,
            vector_count=2,
        )
    )

    index, loaded_chunks = run_evaluation.load_search_index(
        chunk_method
    )

    # 올바른 경로에서 인덱스를 읽었는지 확인
    mock_read_index.assert_called_once_with(
        str(index_dir / "index.faiss")
    )

    # 반환된 데이터 확인
    assert index is mock_index
    assert loaded_chunks == chunks


def test_load_search_index_rejects_count_mismatch(
    monkeypatch, tmp_path
):
    """FAISS 벡터 수와 청크 수가 다르면 오류가 발생하는지 확인한다."""

    chunks = [
        {"chunk_id": "C001", "text": "첫 번째 청크"},
    ]

    _prepare_test_index(
        monkeypatch,
        tmp_path,
        "fixed_256",
        chunks,
        vector_count=2,
    )

    # 벡터 2개 != 청크 1개
    with pytest.raises(
        ValueError,
        match="인덱스의 벡터 수와 청크 수가 일치하지 않습니다.",
    ):
        run_evaluation.load_search_index("fixed_256")


def test_load_search_index_rejects_dataset_mismatch(
    monkeypatch, tmp_path
):
    """원본 문서가 변경되면 기존 인덱스 로딩을 차단하는지 확인한다."""

    import json

    chunks = [
        {"chunk_id": "C001", "text": "첫 번째 청크"},
    ]

    _, records_path, _, mock_read_index = (
        _prepare_test_index(
            monkeypatch,
            tmp_path,
            "fixed_256",
            chunks,
            vector_count=1,
        )
    )

    # 인덱스 생성 이후 원본 문서가 변경된 상황을 재현한다.
    records = [
        json.loads(line)
        for line in records_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    records[0]["text"] = "변경된 원본 의료 문서"

    with records_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # 데이터셋이 일치하지 않으므로 인덱스 로딩을 차단한다.
    with pytest.raises(
        ValueError,
        match="현재 데이터셋과 인덱스의 데이터셋이 일치하지 않습니다.",
    ):
        run_evaluation.load_search_index("fixed_256")

    # 데이터셋 검증에 실패하면 FAISS 파일도 읽지 않아야 한다.
    mock_read_index.assert_not_called()


def test_load_evaluation_data(monkeypatch):
    """평가 질문과 처방 근거 데이터를 올바르게 불러오는지 확인한다."""

    # 테스트용 평가 질문
    questions = [
        {
            "qid": "P001-Q1",
            "patient_id": "P001",
            "question": "이 약은 언제 복용하나요?",
        }
    ]

    # 테스트용 처방 근거
    record_spans = [
        {
            "document_id": "P001-table",
            "start": 0,
            "end": 20,
        }
    ]

    # 변환된 처방 근거 데이터
    rx_spans = {
        "RX001": [
            {
                "document_id": "P001-table",
                "start": 0,
                "end": 20,
            }
        ]
    }

    # 파일 읽기 함수 대체
    mock_read_jsonl = Mock(side_effect=[questions, record_spans])
    monkeypatch.setattr(run_evaluation, "read_jsonl", mock_read_jsonl)

    # 처방 근거 변환 함수 대체
    mock_load_rx_spans = Mock(return_value=rx_spans)
    monkeypatch.setattr(run_evaluation, "load_rx_spans", mock_load_rx_spans)

    # 평가 데이터 불러오기
    loaded_questions, loaded_rx_spans = run_evaluation.load_evaluation_data()

    # 평가 질문과 처방 근거 파일을 올바른 순서로 읽었는지 확인
    assert mock_read_jsonl.call_args_list == [
        call(str(run_evaluation.QUESTIONS_PATH)),
        call(str(run_evaluation.RECORD_SPANS_PATH)),
    ]

    # 처방 근거 변환 함수에 올바른 데이터를 전달했는지 확인
    mock_load_rx_spans.assert_called_once_with(record_spans)

    # 반환값 확인
    assert loaded_questions == questions
    assert loaded_rx_spans == rx_spans


def test_save_retrieval_results(tmp_path):
    """검색 평가 결과가 JSONL 형식으로 정상 저장되는지 확인한다."""

    import json

    # 테스트용 평가 결과
    rows = [
        {
            "qid": "P001-Q1",
            "chunk_method": "fixed_256",
            "doc_format": "table",
            "k": 1,
            "retrieved_chunk_ids": ["C001"],
        },
        {
            "qid": "P001-Q2",
            "chunk_method": "fixed_256",
            "doc_format": "narrative",
            "k": 3,
            "retrieved_chunk_ids": ["C002", "C003"],
        },
    ]

    # 임시 폴더 안에 저장 경로 설정
    output_path = tmp_path / "retrieval" / "retrieval_results.jsonl"

    # 평가 결과 저장
    run_evaluation.save_retrieval_results(rows, output_path)

    # 저장 파일이 생성되었는지 확인
    assert output_path.exists()

    # JSONL 파일을 다시 읽어서 내용 확인
    with open(output_path, "r", encoding="utf-8") as f:
        saved_rows = [json.loads(line) for line in f]

    # 저장한 데이터와 읽어온 데이터가 일치하는지 확인
    assert saved_rows == rows


@pytest.mark.parametrize(
    "split, contamination",
    [
        ("all", 0.2),
        ("val", None),
    ],
)
def test_main_runs_evaluation(monkeypatch, capsys, split, contamination):
    """main 함수가 모든 청킹 크기와 문서 형식을 평가하는지 확인한다."""

    # 테스트용 데이터
    questions = [{"qid": "P001-Q1", "patient_id": "P001"}]
    rx_spans = {"RX001": []}

    model = object()
    index = object()
    chunks = [{"chunk_id": "C001"}]

    # 실제 데이터 로딩을 가짜 함수로 대체
    mock_load_data = Mock(return_value=(questions, rx_spans))
    monkeypatch.setattr(
        run_evaluation, "load_evaluation_data", mock_load_data
    )

    # 실제 FAISS 인덱스 로딩을 가짜 함수로 대체
    mock_load_index = Mock(return_value=(index, chunks))
    monkeypatch.setattr(
        run_evaluation, "load_search_index", mock_load_index
    )

    # 실제 모델 로딩을 가짜 함수로 대체
    mock_model = Mock(return_value=model)
    monkeypatch.setattr(
        run_evaluation, "SentenceTransformer", mock_model
    )

    # 검색 함수 생성을 가짜 함수로 대체
    mock_create_search_fn = Mock(side_effect=lambda *args, **kwargs: Mock())
    monkeypatch.setattr(
        run_evaluation, "create_search_fn", mock_create_search_fn
    )

    # 평가 결과를 가짜 데이터로 설정
    summary = {
        k: {
            "all": {
                "evidence_recall": 0.8,
                "relation_complete": 0.7,
                "distractor_contamination": contamination,
                "retrieved_token_count": 100.0,
            }
        }
        for k in run_evaluation.TOP_K_CANDIDATES
    }

    # 평가 결과에 포함될 테스트용 행
    evaluation_rows = [
        {
            "qid": "P001-Q1",
            "chunk_method": "fixed_256",
            "doc_format": "table",
            "k": 1,
            "retrieved_chunk_ids": ["C001"],
        }
    ]

    mock_evaluate = Mock(
        return_value={"rows": evaluation_rows, "summary": summary}
    )
    monkeypatch.setattr(
        run_evaluation, "evaluate_retrieval", mock_evaluate
    )

    # 실제 파일 저장 대신 가짜 저장 함수 사용
    mock_save = Mock()
    monkeypatch.setattr(
        run_evaluation, "save_retrieval_results", mock_save
    )

    # 전체 평가 실행
    run_evaluation.main(split=split)

    # 평가 데이터와 모델은 각각 한 번만 불러오는지 확인
    mock_load_data.assert_called_once_with(split)
    mock_model.assert_called_once_with(run_evaluation.EMBEDDING_MODEL)

    # 청킹 크기별로 인덱스를 한 번씩 불러오는지 확인
    expected_index_calls = [
        call(chunk_method)
        for chunk_method in run_evaluation.CHUNK_METHODS
    ]
    assert mock_load_index.call_args_list == expected_index_calls

    # 청킹 크기와 문서 형식의 모든 조합 확인
    expected_search_calls = [
        call(model, index, chunks, doc_format=doc_format)
        for chunk_method in run_evaluation.CHUNK_METHODS
        for doc_format in run_evaluation.DOC_FORMATS
    ]
    assert mock_create_search_fn.call_args_list == expected_search_calls

    # 모든 조합에 대해 평가 함수가 실행되었는지 확인
    assert mock_evaluate.call_count == 10

    for actual_call, chunk_method, doc_format in zip(
        mock_evaluate.call_args_list,
        [
            method
            for method in run_evaluation.CHUNK_METHODS
            for _ in run_evaluation.DOC_FORMATS
        ],
        run_evaluation.DOC_FORMATS * len(run_evaluation.CHUNK_METHODS),
    ):
        assert actual_call.kwargs["questions"] == questions
        assert actual_call.kwargs["top_k_candidates"] == run_evaluation.TOP_K_CANDIDATES
        assert actual_call.kwargs["fmt"] == doc_format
        assert actual_call.kwargs["rx_spans"] == rx_spans
        assert actual_call.kwargs["chunk_method"] == chunk_method
        assert callable(actual_call.kwargs["search_fn"])

    # 평가 결과 출력 확인
    output = capsys.readouterr().out

    assert "청킹 방법: fixed_64" in output
    assert "청킹 방법: fixed_1024" in output
    assert "문서 형식: table" in output
    assert "문서 형식: narrative" in output
    assert "평가 질문 수: 1" in output
    assert "Recall@1: 0.8000" in output
    if contamination is None:
        assert "Distractor Contamination: 미산출" in output
    else:
        assert (
            f"Distractor Contamination: {contamination:.4f}"
            in output
        )
    assert f"평가 split: {split}" in output
    assert "평가 환자 수: 1" in output

    # 전체 평가 결과가 한 번만 저장되는지 확인
    mock_save.assert_called_once_with(
        evaluation_rows * 10,
        run_evaluation.get_retrieval_results_path(split),
    )

    # 저장 결과 안내 메시지 확인
    assert "저장된 평가 결과 수: 10" in output


def test_create_search_fn_preserves_retrieval_order(monkeypatch):
    """검색 함수가 반환한 청크 순서가 유지되는지 확인한다."""

    # 검색 순서가 의도적으로 정렬되지 않은 테스트 데이터
    expected_chunks = [
        {"chunk_id": "C003"},
        {"chunk_id": "C001"},
        {"chunk_id": "C002"},
    ]

    # 실제 FAISS 검색 대신 가짜 검색 결과 사용
    mock_search = Mock(return_value=expected_chunks)
    monkeypatch.setattr(run_evaluation, "search", mock_search)

    # 평가용 검색 함수 생성
    search_fn = run_evaluation.create_search_fn(
        model=object(),
        index=object(),
        chunks=[],
        doc_format="table",
    )

    # 테스트용 질문
    question = {
        "qid": "P001-Q1",
        "question": "현재 복용 중인 약은 무엇인가요?",
        "patient_id": "P001",
    }

    # Top-3 검색 실행
    results = search_fn(question, 3)

    # 검색 결과 순서가 변경되지 않았는지 확인
    assert [chunk["chunk_id"] for chunk in results] == [
        "C003",
        "C001",
        "C002",
    ]


def test_create_search_fn_returns_empty_list(monkeypatch):
    """검색 결과가 없을 때 빈 리스트를 반환하는지 확인한다."""

    # 검색 결과가 없는 상황
    mock_search = Mock(return_value=[])
    monkeypatch.setattr(run_evaluation, "search", mock_search)

    # 평가용 검색 함수 생성
    search_fn = run_evaluation.create_search_fn(
        model=object(),
        index=object(),
        chunks=[],
        doc_format="table",
    )

    question = {
        "qid": "P001-Q1",
        "question": "현재 복용 중인 약은 무엇인가요?",
        "patient_id": "P001",
    }

    # 검색 실행
    results = search_fn(question, 3)

    # 검색 결과가 없으면 [] 반환
    assert results == []


@pytest.mark.parametrize(
    "split, expected_patient_ids",
    [
        ("train", {"P001"}),
        ("val", {"P002"}),
        ("test", {"P003"}),
        ("all", {"P001", "P002", "P003"}),
    ],
)
def test_filter_questions_by_split(
    monkeypatch, split, expected_patient_ids
):
    """선택한 split에 해당하는 환자의 질문만 반환하는지 확인한다."""

    questions = [
        {"qid": "P001-Q1", "patient_id": "P001"},
        {"qid": "P001-Q2", "patient_id": "P001"},
        {"qid": "P002-Q1", "patient_id": "P002"},
        {"qid": "P003-Q1", "patient_id": "P003"},
    ]

    splits = {
        "train": ["P001"],
        "val": ["P002"],
        "test": ["P003"],
    }

    records = [
        {"patient_id": "P001"},
        {"patient_id": "P002"},
        {"patient_id": "P003"},
    ]

    monkeypatch.setattr(
        run_evaluation,
        "load_splits",
        Mock(return_value=splits),
    )

    monkeypatch.setattr(
        run_evaluation,
        "load_records",
        Mock(return_value=records),
    )

    selected = run_evaluation.filter_questions_by_split(
        questions, split
    )

    expected = [
        q for q in questions
        if q["patient_id"] in expected_patient_ids
    ]

    assert selected == expected


@pytest.mark.parametrize(
    "splits",
    [
        {
            "train": ["P001", "P002"],
            "val": ["P002"],
            "test": ["P003"],
        },
        {
            "train": ["P001"],
            "val": ["P002"],
            "test": [],
        },
    ],
)
def test_filter_questions_rejects_invalid_splits(
    monkeypatch, splits
):
    """환자 중복 또는 누락이 있는 분할을 차단하는지 확인한다."""

    questions = [
        {"qid": "P001-Q1", "patient_id": "P001"},
        {"qid": "P002-Q1", "patient_id": "P002"},
        {"qid": "P003-Q1", "patient_id": "P003"},
    ]

    records = [
        {"patient_id": "P001"},
        {"patient_id": "P002"},
        {"patient_id": "P003"},
    ]

    monkeypatch.setattr(
        run_evaluation,
        "load_splits",
        Mock(return_value=splits),
    )

    monkeypatch.setattr(
        run_evaluation,
        "load_records",
        Mock(return_value=records),
    )

    with pytest.raises(AssertionError):
        run_evaluation.filter_questions_by_split(
            questions, "val"
        )


@pytest.mark.parametrize(
    "split", ["all", "train", "val", "test"]
)
def test_get_retrieval_results_path(
    monkeypatch, tmp_path, split
):
    """split별 검색 평가 결과 경로가 분리되는지 확인한다."""

    monkeypatch.setattr(
        run_evaluation, "PROJECT_ROOT", tmp_path
    )

    expected_path = (
        tmp_path
        / run_evaluation.CONFIG["paths"]["experiment_results_dir"]
        / "retrieval"
        / split
        / "retrieval_results.jsonl"
    )

    assert (
        run_evaluation.get_retrieval_results_path(split)
        == expected_path
    )


def test_parse_args_default():
    """기존 실행 방식의 기본값이 유지되는지 확인한다."""

    args = run_evaluation.parse_args([])

    assert args.methods is None
    assert args.split == "all"


def test_parse_args_with_split():
    """청킹 방법과 split 옵션이 올바르게 전달되는지 확인한다."""

    args = run_evaluation.parse_args(
        ["--methods", "fixed_256", "--split", "val"]
    )

    assert args.methods == ["fixed_256"]
    assert args.split == "val"


def test_parse_args_rejects_invalid_split():
    """지원하지 않는 split 옵션을 차단하는지 확인한다."""

    with pytest.raises(SystemExit):
        run_evaluation.parse_args(
            ["--split", "invalid"]
        )


# ===== 청킹 방법별 인덱스 참조 경로 검증 =====


@pytest.mark.parametrize(
    "chunk_method, source_name",
    [
        ("fixed_256", "legacy"),
        ("simple_rule", "legacy"),
        ("learned_a0", "current"),
        ("simple_rule_date", "current"),
    ],
)
def test_load_search_index_uses_configured_source(
    monkeypatch,
    tmp_path,
    chunk_method,
    source_name,
):
    """청킹 방법에 등록된 인덱스 경로를 사용한다."""

    chunks = [
        {"chunk_id": "C001", "text": "테스트 청크"},
    ]

    index_dir, _, mock_index, mock_read_index = (
        _prepare_test_index(
            monkeypatch,
            tmp_path,
            chunk_method,
            chunks,
            vector_count=1,
        )
    )

    source_roots = {
        "legacy": "legacy_results",
        "current": "current_results",
    }

    run_evaluation.CONFIG["retrieval"]["index_sources"] = {
        "source_roots": source_roots,
        "method_sources": {
            "fixed_256": "legacy",
            "simple_rule": "legacy",
            "learned_a0": "current",
            "simple_rule_date": "current",
        },
    }

    target_dir = (
        tmp_path
        / source_roots[source_name]
        / "indexes"
        / chunk_method
        / "all"
    )

    target_dir.parent.mkdir(parents=True)

    # 실제 인덱스가 아닌 테스트용 임시 파일만 이동한다.
    index_dir.rename(target_dir)

    fallback_mock = Mock(
        side_effect=AssertionError(
            "등록된 방법은 기본 경로를 사용하면 안 됩니다."
        )
    )

    monkeypatch.setattr(
        run_evaluation,
        "get_index_root",
        fallback_mock,
    )

    index, loaded_chunks = run_evaluation.load_search_index(
        chunk_method
    )

    mock_read_index.assert_called_once_with(
        str(target_dir / "index.faiss")
    )

    fallback_mock.assert_not_called()

    assert index is mock_index
    assert loaded_chunks == chunks


def test_load_search_index_unmapped_method_fallback(
    monkeypatch,
    tmp_path,
):
    """별도 등록되지 않은 방법은 기존 경로를 사용한다."""

    chunks = [
        {"chunk_id": "C001", "text": "테스트 청크"},
    ]

    index_dir, _, mock_index, mock_read_index = (
        _prepare_test_index(
            monkeypatch,
            tmp_path,
            "fixed_128",
            chunks,
            vector_count=1,
        )
    )

    run_evaluation.CONFIG["retrieval"]["index_sources"] = {
        "source_roots": {
            "legacy": "legacy_results",
        },
        "method_sources": {
            "fixed_256": "legacy",
        },
    }

    index, loaded_chunks = run_evaluation.load_search_index(
        "fixed_128"
    )

    mock_read_index.assert_called_once_with(
        str(index_dir / "index.faiss")
    )

    assert index is mock_index
    assert loaded_chunks == chunks


def test_load_search_index_rejects_unknown_source(
    monkeypatch,
    tmp_path,
):
    """등록되지 않은 참조 경로 이름을 거부한다."""

    _, _, _, mock_read_index = _prepare_test_index(
        monkeypatch,
        tmp_path,
        "fixed_256",
        [{"chunk_id": "C001", "text": "테스트 청크"}],
        vector_count=1,
    )

    run_evaluation.CONFIG["retrieval"]["index_sources"] = {
        "source_roots": {
            "legacy": "legacy_results",
        },
        "method_sources": {
            "fixed_256": "unknown",
        },
    }

    with pytest.raises(
        ValueError,
        match="등록되지 않은 인덱스 참조 경로",
    ):
        run_evaluation.load_search_index("fixed_256")

    mock_read_index.assert_not_called()


def test_load_search_index_rejects_missing_source_files(
    monkeypatch,
    tmp_path,
):
    """등록된 경로에 인덱스가 없으면 기존 경로로 우회하지 않는다."""

    _, _, _, mock_read_index = _prepare_test_index(
        monkeypatch,
        tmp_path,
        "fixed_256",
        [{"chunk_id": "C001", "text": "테스트 청크"}],
        vector_count=1,
    )

    run_evaluation.CONFIG["retrieval"]["index_sources"] = {
        "source_roots": {
            "legacy": "missing_results",
        },
        "method_sources": {
            "fixed_256": "legacy",
        },
    }

    with pytest.raises(FileNotFoundError):
        run_evaluation.load_search_index("fixed_256")

    mock_read_index.assert_not_called()