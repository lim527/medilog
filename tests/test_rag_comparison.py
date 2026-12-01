"""RAG 비교 실험 통합 테스트."""

from src.evaluation.run_rag_comparison import (
    load_config,
    prepare_comparison,
    run_comparison_generation,
    run_comparison_evaluation,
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


def test_rag_comparison_pipeline(tmp_path):
    config = load_config()
    prepared = prepare_comparison(config, "narrative")

    client = MockLLM(config["generation"]["model"])
    output_dir = tmp_path / "rag_comparison"

    expected = prepared["metadata"]["expected_row_count"]

    # 일부 답변 생성
    rows = run_comparison_generation(
        prepared,
        client,
        output_dir,
        max_new_answers=3,
    )

    assert len(rows) == 3
    assert client.call_count == 3

    # 나머지 답변 생성
    rows = run_comparison_generation(
        prepared,
        client,
        output_dir,
        resume=True,
    )

    assert len(rows) == expected
    assert client.call_count == expected

    # 완료된 실험을 재개해도 추가 호출하지 않는다.
    run_comparison_generation(
        prepared,
        client,
        output_dir,
        resume=True,
    )

    assert client.call_count == expected

    # 공식 답변 평가 및 결과 저장
    summary = run_comparison_evaluation(
        config,
        prepared,
        output_dir,
    )

    evaluation_dir = output_dir / "evaluation"

    assert len(summary) == 8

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