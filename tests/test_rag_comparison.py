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
