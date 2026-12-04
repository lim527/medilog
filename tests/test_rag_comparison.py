"""RAG 비교 실험 통합 테스트."""

import pytest

from src.evaluation.run_rag_comparison import (
    load_config,
    prepare_comparison,
    run_comparison_generation,
    run_comparison_evaluation,
    get_output_dir,
    read_json,
    read_jsonl,
    select_comparison_conditions,
    get_partition_output_dir,
)


class MockLLM:
    def __init__(self, model):
        self.model = model
        self.last_usage = None
        self.last_attempt_count = 0
        self.last_elapsed_seconds = None
        self.call_count = 0

    def __call__(self, prompt):
        self.call_count += 1
        self.last_attempt_count = 1
        self.last_elapsed_seconds = 0.01

        self.last_usage = {
            "prompt_token_count": 100,
            "candidates_token_count": 3,
            "thoughts_token_count": None,
            "cached_content_token_count": None,
            "total_token_count": 103,
        }

        return "확인할 수 없습니다"


@pytest.mark.parametrize(
    "additional, doc_format, condition_count",
    [
        (False, "narrative", 8),
        (False, "table", 8),
        (True, "narrative", 6),
        (True, "table", 6),
    ],
)
def test_rag_comparison_pipeline(
    tmp_path,
    additional,
    doc_format,
    condition_count,
):
    config = load_config()

    if additional:
        config["rag_comparison"] = config[
            "rag_comparison_additional"
        ]
    else:
        # 기존 실험 입력은 기존 medilog 폴더에서 읽는다.
        settings = config["rag_comparison"]
        settings["source_roots"] = {
            "legacy": config["rag_comparison_additional"][
                "source_roots"
            ]["legacy"]
        }
        settings["method_sources"] = {
            condition["method"]: "legacy"
            for condition in settings["conditions"]
        }

    prepared = prepare_comparison(config, doc_format)

    client = MockLLM(config["generation"]["model"])
    output_dir = tmp_path / "rag_comparison"

    expected = 90 * condition_count
    tasks = prepared["tasks"]

    assert prepared["metadata"]["question_count"] == 90
    assert prepared["metadata"]["condition_count"] == condition_count
    assert prepared["metadata"]["expected_row_count"] == expected
    assert len(tasks) == expected

    expected_calls = sum(bool(task["chunks"]) for task in tasks)

    # 실제 실험 저장 경로 분리 확인
    expected_subdir = (
        "rag_comparison_additional"
        if additional
        else "rag_comparison"
    )

    actual_output_dir = get_output_dir(config, doc_format)

    assert actual_output_dir.parts[-4:] == (
        expected_subdir,
        "val",
        config["generation"]["model"],
        doc_format,
    )

    # 일부 답변 생성
    rows = run_comparison_generation(
        prepared,
        client,
        output_dir,
        max_new_answers=3,
    )

    assert len(rows) == 3
    assert client.call_count == sum(
        bool(task["chunks"]) for task in tasks[:3]
    )

    # 나머지 답변 생성
    rows = run_comparison_generation(
        prepared,
        client,
        output_dir,
        resume=True,
    )

    assert len(rows) == expected
    assert client.call_count == expected_calls

    # 완료된 실험을 재개해도 추가 호출하지 않는다.
    run_comparison_generation(
        prepared,
        client,
        output_dir,
        resume=True,
    )

    assert client.call_count == expected_calls

    # 저장된 답변의 개수 및 고유 키 검증
    saved_rows = read_jsonl(output_dir / "answers.jsonl")

    assert len(saved_rows) == expected

    keys = {
        (row["qid"], row["condition_id"], row["doc_format"])
        for row in saved_rows
    }

    assert len(keys) == expected

    # 공식 답변 평가 및 결과 저장
    summary = run_comparison_evaluation(
        config,
        prepared,
        output_dir,
    )

    evaluation_dir = output_dir / "evaluation"

    assert len(summary) == condition_count

    assert len(read_jsonl(
        evaluation_dir / "answer_eval.jsonl"
    )) == expected

    assert len(read_jsonl(
        evaluation_dir / "combined_results.jsonl"
    )) == expected

    assert read_json(
        evaluation_dir / "summary.json"
    ) == summary

    for condition in summary.values():
        assert condition["n"] == 90
        assert condition["answer_metrics"]["accuracy"] == 0
        assert condition["answer_metrics"]["abstain_rate"] == 1

    assert sum(
        condition["api_metrics"]["called_count"]
        for condition in summary.values()
    ) == expected_calls


def test_select_final_comparison_conditions():
    config = load_config()
    config["rag_comparison"] = config["rag_comparison_final"]

    original_ids = [
        condition["id"]
        for condition in config["rag_comparison"]["conditions"]
    ]

    selected = select_comparison_conditions(
        config,
        ["simple_rule_k3", "fixed_256_k3"],
    )

    selected_ids = [
        condition["id"]
        for condition in selected["rag_comparison"]["conditions"]
    ]

    assert len(original_ids) == 9
    assert selected_ids == [
        "fixed_256_k3",
        "simple_rule_k3",
    ]

    assert selected["rag_comparison"]["split"] == "test"

    assert [
        condition["id"]
        for condition in config["rag_comparison"]["conditions"]
    ] == original_ids

    assert selected is not config
    assert selected["rag_comparison"] is not config["rag_comparison"]


@pytest.mark.parametrize(
    "condition_ids, error_message",
    [
        ([], "실행할 조건을 지정해야 합니다"),
        (
            ["invalid_condition"],
            "등록되지 않은 조건 ID",
        ),
        (
            ["fixed_256_k3", "fixed_256_k3"],
            "선택한 조건 ID가 중복되었습니다",
        ),
    ],
)
def test_reject_invalid_final_conditions(
    condition_ids,
    error_message,
):
    config = load_config()
    config["rag_comparison"] = config["rag_comparison_final"]

    with pytest.raises(ValueError, match=error_message):
        select_comparison_conditions(
            config,
            condition_ids,
        )


def test_final_partition_output_dirs():
    config = load_config()
    config["rag_comparison"] = config["rag_comparison_final"]

    first = select_comparison_conditions(
        config,
        ["fixed_256_k3", "simple_rule_k3"],
    )

    reordered = select_comparison_conditions(
        config,
        ["simple_rule_k3", "fixed_256_k3"],
    )

    other = select_comparison_conditions(
        config,
        ["learned_a0_k3"],
    )

    first_dir = get_partition_output_dir(
        first,
        "narrative",
    )

    reordered_dir = get_partition_output_dir(
        reordered,
        "narrative",
    )

    other_dir = get_partition_output_dir(
        other,
        "narrative",
    )

    table_dir = get_partition_output_dir(
        first,
        "table",
    )

    base_dir = get_output_dir(config, "narrative")

    assert first_dir == reordered_dir
    assert first_dir != other_dir
    assert first_dir != table_dir

    assert first_dir.parent == base_dir / "parts"
    assert first_dir != base_dir

    assert len(first_dir.name) == 64

    assert first_dir.parts[-6:-2] == (
        "rag_comparison_final",
        "test",
        config["generation"]["model"],
        "narrative",
    )


def test_final_partition_resume(tmp_path, monkeypatch):
    from copy import deepcopy
    import src.evaluation.run_rag_comparison as comparison

    config = load_config()
    config["rag_comparison"] = config["rag_comparison_final"]

    # 실제 실험 결과 대신 임시 경로에 저장한다.
    monkeypatch.setattr(comparison, "PROJECT_ROOT", tmp_path)

    first = select_comparison_conditions(
        config,
        ["fixed_256_k3", "simple_rule_k3"],
    )

    reordered = select_comparison_conditions(
        config,
        ["simple_rule_k3", "fixed_256_k3"],
    )

    other = select_comparison_conditions(
        config,
        ["learned_a0_k3"],
    )

    # 실제 Test 질문을 읽지 않고 가상 입력으로 검증한다.
    def make_prepared(selected_config):
        conditions = selected_config["rag_comparison"]["conditions"]
        tasks = []

        for condition in conditions:
            for i in range(1, 4):
                tasks.append({
                    "qid": f"MOCK-Q{i}",
                    "patient_id": "MOCK",
                    "question": "현재 복용량은 얼마인가요?",
                    "condition_id": condition["id"],
                    "chunk_method": condition["method"],
                    "doc_format": "narrative",
                    "selection_type": condition["selection"],
                    "k": condition.get("k"),
                    "token_budget": condition.get("token_budget"),
                    "retrieved_chunk_ids": ["mock-chunk"],
                    "retrieved_chunk_count": 1,
                    "retrieved_token_count": 10,
                    "chunks": [{
                        "chunk_id": "mock-chunk",
                        "text": "복용량은 10mg입니다.",
                    }],
                    "prompt_hash": "mock-prompt-hash",
                })

        return {
            "tasks": tasks,
            "metadata": {
                "split": "test",
                "doc_format": "narrative",
                "generation": selected_config["generation"],
                "conditions": conditions,
                "expected_row_count": len(tasks),
            },
        }

    prepared = make_prepared(first)
    output_dir = get_partition_output_dir(first, "narrative")
    client = MockLLM(config["generation"]["model"])

    # 6개 중 2개만 생성한다.
    rows = run_comparison_generation(
        prepared,
        client,
        output_dir,
        max_new_answers=2,
    )

    assert len(rows) == 2
    assert client.call_count == 2

    saved_before = read_jsonl(output_dir / "answers.jsonl")

    # Resume 없이 기존 결과를 덮어쓰지 못한다.
    with pytest.raises(FileExistsError):
        run_comparison_generation(
            prepared,
            client,
            output_dir,
        )

    # 다른 설정으로 Resume하지 못한다.
    changed = deepcopy(prepared)
    changed["metadata"]["generation"]["temperature"] = 0.5

    with pytest.raises(ValueError, match="기존 실험과 현재 실험"):
        run_comparison_generation(
            changed,
            client,
            output_dir,
            resume=True,
        )

    assert client.call_count == 2

    # 조건 입력 순서를 바꿔도 동일한 경로에서 재개한다.
    resume_dir = get_partition_output_dir(
        reordered,
        "narrative",
    )

    assert resume_dir == output_dir

    rows = run_comparison_generation(
        make_prepared(reordered),
        client,
        resume_dir,
        resume=True,
    )

    assert len(rows) == 6
    assert client.call_count == 6
    assert rows[:2] == saved_before

    # 완료된 분담 실험은 추가 호출하지 않는다.
    run_comparison_generation(
        prepared,
        client,
        output_dir,
        resume=True,
    )

    assert client.call_count == 6

    # 다른 분담 조건은 별도 경로에 저장한다.
    other_dir = get_partition_output_dir(other, "narrative")

    assert other_dir != output_dir

    original_answers = (output_dir / "answers.jsonl").read_bytes()
    original_metadata = (output_dir / "metadata.json").read_bytes()

    other_rows = run_comparison_generation(
        make_prepared(other),
        client,
        other_dir,
    )

    assert len(other_rows) == 3
    assert client.call_count == 9

    assert (output_dir / "answers.jsonl").read_bytes() == original_answers
    assert (output_dir / "metadata.json").read_bytes() == original_metadata

    saved_rows = read_jsonl(output_dir / "answers.jsonl")

    keys = {
        (row["qid"], row["condition_id"], row["doc_format"])
        for row in saved_rows
    }

    assert len(saved_rows) == len(keys) == 6


@pytest.fixture
def mock_final_merge(tmp_path, monkeypatch):
    import src.evaluation.run_rag_comparison as comparison

    config = load_config()
    config["rag_comparison"] = config["rag_comparison_final"]

    monkeypatch.setattr(comparison, "PROJECT_ROOT", tmp_path)

    input_path = tmp_path / "mock_input.json"
    input_path.write_text("mock input", encoding="utf-8")

    def make_prepared(selected_config, doc_format):
        conditions = selected_config["rag_comparison"]["conditions"]
        tasks = []

        for condition in conditions:
            for i in range(1, 4):
                tasks.append({
                    "qid": f"MOCK-Q{i}",
                    "patient_id": "MOCK",
                    "question": "현재 복용량은 얼마인가요?",
                    "condition_id": condition["id"],
                    "chunk_method": condition["method"],
                    "doc_format": doc_format,
                    "selection_type": condition["selection"],
                    "k": condition.get("k"),
                    "token_budget": condition.get("token_budget"),
                    "retrieved_chunk_ids": ["mock-chunk"],
                    "retrieved_chunk_count": 1,
                    "retrieved_token_count": 10,
                    "chunks": [{
                        "chunk_id": "mock-chunk",
                        "text": "복용량은 10mg입니다.",
                    }],
                    "prompt_hash": (
                        f"{condition['id']}-{doc_format}-{i}"
                    ),
                })

        return {
            "tasks": tasks,
            "metadata": {
                "split": "test",
                "doc_format": doc_format,
                "generation": selected_config["generation"],
                "conditions": conditions,
                "question_count": 3,
                "condition_count": len(conditions),
                "expected_row_count": len(tasks),
                "input_file_hashes": {
                    "mock_input.json": comparison.file_hash(input_path)
                },
                "prompt_hashes": {
                    "|".join(comparison.result_key(task)):
                        task["prompt_hash"]
                    for task in tasks
                },
            },
        }

    monkeypatch.setattr(
        comparison,
        "prepare_comparison",
        make_prepared,
    )

    def setup(doc_format="narrative"):
        prepared = make_prepared(config, doc_format)
        client = MockLLM(config["generation"]["model"])

        condition_ids = [
            condition["id"]
            for condition in config["rag_comparison"]["conditions"]
        ]

        groups = [
            condition_ids[:4],
            condition_ids[4:7],
            condition_ids[7:],
        ]

        part_dirs = []

        for group in groups:
            selected = select_comparison_conditions(config, group)
            part_prepared = make_prepared(selected, doc_format)

            part_dir = get_partition_output_dir(
                selected,
                doc_format,
            )

            run_comparison_generation(
                part_prepared,
                client,
                part_dir,
            )

            part_dirs.append(part_dir)

        return {
            "comparison": comparison,
            "config": config,
            "prepared": prepared,
            "client": client,
            "doc_format": doc_format,
            "part_dirs": part_dirs,
            "output_dir": get_output_dir(config, doc_format),
            "input_path": input_path,
        }

    return setup


@pytest.mark.parametrize("doc_format", ["narrative", "table"])
def test_final_merge_success(mock_final_merge, doc_format):
    env = mock_final_merge(doc_format)

    comparison = env["comparison"]
    output_dir = env["output_dir"]
    prepared = env["prepared"]
    client = env["client"]

    originals = {
        path: path.read_bytes()
        for part_dir in env["part_dirs"]
        for path in (
            part_dir / "metadata.json",
            part_dir / "answers.jsonl",
        )
    }

    assert client.call_count == 27

    rows = comparison.merge_comparison_parts(
        env["config"],
        doc_format,
        prepared,
    )

    assert len(rows) == 27
    assert client.call_count == 27

    assert read_json(output_dir / "metadata.json") == (
        prepared["metadata"]
    )

    assert read_jsonl(output_dir / "answers.jsonl") == rows

    assert [
        comparison.result_key(row)
        for row in rows
    ] == [
        comparison.result_key(task)
        for task in prepared["tasks"]
    ]

    assert len({
        comparison.result_key(row)
        for row in rows
    }) == 27

    assert not (output_dir / "evaluation").exists()
    assert not list(output_dir.glob(".merge_*"))

    for path, content in originals.items():
        assert path.read_bytes() == content

    merged_metadata = (
        output_dir / "metadata.json"
    ).read_bytes()

    merged_answers = (
        output_dir / "answers.jsonl"
    ).read_bytes()

    # 이미 병합된 결과는 덮어쓰지 않는다.
    with pytest.raises(FileExistsError):
        comparison.merge_comparison_parts(
            env["config"],
            doc_format,
            prepared,
        )

    assert (
        output_dir / "metadata.json"
    ).read_bytes() == merged_metadata

    assert (
        output_dir / "answers.jsonl"
    ).read_bytes() == merged_answers


@pytest.mark.parametrize(
    "case, error_message",
    [
        ("duplicate", "분담 내부 중복 답변"),
        ("overlap", "분담 간 중복 답변"),
        ("incomplete", "분담 답변 생성 미완료"),
        ("missing_part", "전체 분담 답변 누락"),
        ("metadata", "분담 메타데이터 불일치"),
        ("prompt", "기존 답변의 입력 정보 불일치"),
        ("wrong_condition", "분담 조건에 없는 답변"),
        ("model", "기존 답변의 LLM 모델이 다릅니다"),
        ("changed_input", "분담 메타데이터 불일치"),
        ("wrong_directory", "분담 조건과 디렉터리 해시"),
    ],
)
def test_final_merge_reject_invalid_parts(
    mock_final_merge,
    case,
    error_message,
):
    import json
    import shutil

    env = mock_final_merge()

    comparison = env["comparison"]
    config = env["config"]
    prepared = env["prepared"]
    output_dir = env["output_dir"]
    part_dir = env["part_dirs"][0]

    answers_path = part_dir / "answers.jsonl"
    metadata_path = part_dir / "metadata.json"

    rows = read_jsonl(answers_path)

    if case == "duplicate":
        rows.append(rows[0].copy())

    elif case == "incomplete":
        rows.pop()

    elif case == "missing_part":
        shutil.rmtree(env["part_dirs"][-1])

    elif case == "metadata":
        metadata = read_json(metadata_path)
        metadata["generation"]["temperature"] = 0.5

        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False),
            encoding="utf-8",
        )

    elif case == "prompt":
        rows[0]["prompt_hash"] = "invalid-prompt-hash"

    elif case == "wrong_condition":
        rows[0]["condition_id"] = "invalid_condition"

    elif case == "model":
        rows[0]["model"] = "invalid-model"

    elif case == "changed_input":
        env["input_path"].write_text(
            "changed input",
            encoding="utf-8",
        )

    elif case == "wrong_directory":
        part_dir.rename(part_dir.parent / "invalid-hash")

    elif case == "overlap":
        condition_ids = [
            condition["id"]
            for condition in config["rag_comparison"]["conditions"]
        ]

        selected = select_comparison_conditions(
            config,
            [condition_ids[0]],
        )

        overlapping_prepared = comparison.prepare_comparison(
            selected,
            env["doc_format"],
        )

        overlapping_dir = get_partition_output_dir(
            selected,
            env["doc_format"],
        )

        run_comparison_generation(
            overlapping_prepared,
            env["client"],
            overlapping_dir,
        )

    if case in {
        "duplicate",
        "incomplete",
        "prompt",
        "wrong_condition",
        "model",
    }:
        answers_path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False) + "\n"
                for row in rows
            ),
            encoding="utf-8",
        )

    with pytest.raises(ValueError, match=error_message):
        comparison.merge_comparison_parts(
            config,
            env["doc_format"],
            prepared,
        )

    assert not (output_dir / "metadata.json").exists()
    assert not (output_dir / "answers.jsonl").exists()
    assert not (output_dir / "evaluation").exists()
    assert not list(output_dir.glob(".merge_*"))


def test_final_merge_save_failure(
    mock_final_merge,
    monkeypatch,
):
    env = mock_final_merge()

    comparison = env["comparison"]
    output_dir = env["output_dir"]

    originals = {
        path: path.read_bytes()
        for part_dir in env["part_dirs"]
        for path in (
            part_dir / "metadata.json",
            part_dir / "answers.jsonl",
        )
    }

    original_link = comparison.os.link

    def failing_link(source, target):
        if target.name == "answers.jsonl":
            raise OSError("mock save failure")

        return original_link(source, target)

    monkeypatch.setattr(
        comparison.os,
        "link",
        failing_link,
    )

    with pytest.raises(OSError, match="mock save failure"):
        comparison.merge_comparison_parts(
            env["config"],
            env["doc_format"],
            env["prepared"],
        )

    assert not (output_dir / "metadata.json").exists()
    assert not (output_dir / "answers.jsonl").exists()
    assert not list(output_dir.glob(".merge_*"))

    for path, content in originals.items():
        assert path.read_bytes() == content

    # 오류 해결 후 다시 병합할 수 있어야 한다.
    monkeypatch.setattr(
        comparison.os,
        "link",
        original_link,
    )

    rows = comparison.merge_comparison_parts(
        env["config"],
        env["doc_format"],
        env["prepared"],
    )

    assert len(rows) == 27
    assert env["client"].call_count == 27


def test_final_merge_cli(mock_final_merge, monkeypatch):
    import sys
    import src.retrieval.gemini_client as gemini

    env = mock_final_merge()
    comparison = env["comparison"]

    def forbidden_client(*args, **kwargs):
        pytest.fail("병합 중 GeminiClient가 생성되었습니다.")

    monkeypatch.setattr(
        gemini,
        "GeminiClient",
        forbidden_client,
    )

    monkeypatch.setattr(
        comparison,
        "load_config",
        lambda: env["config"],
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_rag_comparison",
            "--final",
            "--merge-parts",
            "--doc-format",
            "narrative",
        ],
    )

    comparison.main()

    assert len(read_jsonl(
        env["output_dir"] / "answers.jsonl"
    )) == 27


@pytest.mark.parametrize(
    "arguments",
    [
        ["--merge-parts"],
        ["--additional", "--merge-parts"],
        ["--final", "--merge-parts", "--resume"],
        ["--final", "--merge-parts", "--dry-run"],
        ["--final", "--merge-parts", "--evaluate-only"],
        ["--final", "--merge-parts", "--max-new-answers", "1"],
        ["--final", "--merge-parts", "--request-interval", "10"],
        ["--final", "--merge-parts", "--conditions", "fixed_256_k3"],
    ],
)
def test_final_merge_invalid_cli(
    monkeypatch,
    arguments,
):
    import sys
    import src.evaluation.run_rag_comparison as comparison

    def forbidden_load(*args, **kwargs):
        pytest.fail("잘못된 CLI 옵션이 설정 로딩까지 도달했습니다.")

    monkeypatch.setattr(
        comparison,
        "load_config",
        forbidden_load,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_rag_comparison", *arguments],
    )

    with pytest.raises(SystemExit) as exc:
        comparison.main()

    assert exc.value.code == 2