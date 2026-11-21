import pytest

from src.retrieval.generate_answer import build_prompt, generate_answer


def test_build_prompt_with_chunks():
    """검색된 청크가 프롬프트에 포함되는지 확인한다."""
    chunks = [
        {"chunk_id": "C001", "text": "아침 식후에 복용합니다."},
        {"chunk_id": "C002", "text": "하루 두 번 복용합니다."},
    ]

    prompt = build_prompt("언제 복용하나요?", chunks)

    assert "언제 복용하나요?" in prompt
    assert "C001" in prompt
    assert "C002" in prompt
    assert "아침 식후에 복용합니다." in prompt
    assert "하루 두 번 복용합니다." in prompt
    assert prompt.index("C001") < prompt.index("C002")


def test_build_prompt_without_chunks():
    """검색 결과가 없을 때도 프롬프트가 생성되는지 확인한다."""
    prompt = build_prompt("복용 방법이 무엇인가요?", [])

    assert "제공된 근거가 없습니다." in prompt
    assert "복용 방법이 무엇인가요?" in prompt


def test_build_prompt_empty_question():
    """빈 질문이 입력되면 오류가 발생하는지 확인한다."""
    with pytest.raises(ValueError):
        build_prompt("", [])

    with pytest.raises(ValueError):
        build_prompt("   ", [])


def test_build_prompt_with_actual_chunk(monkeypatch):
    """실제 청킹 함수의 출력이 프롬프트에 사용되는지 확인한다."""
    from src.chunking import fixed_chunker

    class FakeTokenizer:
        is_fast = True

        def __call__(self, text, **kwargs):
            return {
                "input_ids": list(range(len(text))),
                "offset_mapping": [
                    (i, i + 1) for i in range(len(text))
                ],
            }

    # 외부 모델 다운로드 없이 청킹 구조만 테스트한다.
    monkeypatch.setattr(
        fixed_chunker, "load_tokenizer", lambda: FakeTokenizer()
    )
    monkeypatch.setattr(
        fixed_chunker, "extract_drug_names", lambda text: []
    )

    document_text = "아침 식후에 복용합니다."

    chunks = fixed_chunker.chunk_document(
        document_text=document_text,
        document_id="P001-table",
        patient_id="P001",
        chunk_size=128,
    )

    prompt = build_prompt("언제 복용하나요?", chunks)

    assert chunks[0]["chunk_id"] in prompt
    assert document_text in prompt
    assert "언제 복용하나요?" in prompt


def test_generate_answer_with_chunks():
    """검색 근거를 사용하여 LLM 답변을 생성하는지 확인한다."""
    chunks = [
        {"chunk_id": "C001", "text": "아침 식후에 복용합니다."},
        {"chunk_id": "C002", "text": "하루 두 번 복용합니다."},
    ]

    def fake_llm(prompt):
        assert "아침 식후에 복용합니다." in prompt
        assert "하루 두 번 복용합니다." in prompt
        return "아침 식후에 하루 두 번 복용합니다."

    result = generate_answer(
        question="언제 복용하나요?",
        retrieved_chunks=chunks,
        llm_fn=fake_llm,
    )

    assert result["question"] == "언제 복용하나요?"
    assert result["answer"] == "아침 식후에 하루 두 번 복용합니다."
    assert result["used_chunk_ids"] == ["C001", "C002"]


def test_generate_answer_without_chunks():
    """검색 근거가 없으면 LLM을 호출하지 않는지 확인한다."""
    def fake_llm(prompt):
        raise AssertionError("검색 근거가 없으면 LLM을 호출하면 안 됩니다.")

    result = generate_answer(
        question="이 약은 언제 복용하나요?",
        retrieved_chunks=[],
        llm_fn=fake_llm,
    )

    assert result["question"] == "이 약은 언제 복용하나요?"
    assert "관련 근거를 찾지 못했습니다." in result["answer"]
    assert result["used_chunk_ids"] == []


def test_generate_answer_invalid_llm_response():
    """LLM이 유효하지 않은 답변을 반환하면 오류가 발생하는지 확인한다."""
    chunks = [
        {"chunk_id": "C001", "text": "하루 한 번 복용합니다."}
    ]

    with pytest.raises(ValueError):
        generate_answer(
            question="몇 번 복용하나요?",
            retrieved_chunks=chunks,
            llm_fn=lambda prompt: "",
        )

    with pytest.raises(ValueError):
        generate_answer(
            question="몇 번 복용하나요?",
            retrieved_chunks=chunks,
            llm_fn=lambda prompt: None,
        )


def test_generate_answer_evaluation_mode():
    """평가 모드에서 평가용 프롬프트를 사용하는지 확인한다."""

    chunks = [
        {
            "chunk_id": "P001-table-fixed_256-0001",
            "text": "2026-01-10: 현재 복용량은 80mg입니다.",
        }
    ]

    def fake_llm(prompt):
        assert "가장 최근 방문 날짜" in prompt
        assert "부연 설명은 추가하지 마세요" in prompt
        return "80mg"

    result = generate_answer(
        question="현재 복용량은 얼마인가요?",
        retrieved_chunks=chunks,
        llm_fn=fake_llm,
        mode="evaluation",
    )

    assert result["answer"] == "80mg"
    assert result["used_chunk_ids"] == [
        "P001-table-fixed_256-0001"
    ]


def test_generate_answer_evaluation_without_chunks():
    """평가 모드에서 근거가 없으면 LLM을 호출하지 않는다."""

    def fake_llm(prompt):
        raise AssertionError("LLM이 호출되면 안 됩니다.")

    result = generate_answer(
        question="현재 복용량은 얼마인가요?",
        retrieved_chunks=[],
        llm_fn=fake_llm,
        mode="evaluation",
    )

    assert result["answer"] == "확인할 수 없습니다"
    assert result["used_chunk_ids"] == []


def test_generate_answer_invalid_mode():
    """지원하지 않는 답변 모드는 거부한다."""

    with pytest.raises(ValueError, match="mode"):
        generate_answer(
            question="현재 복용량은 얼마인가요?",
            retrieved_chunks=[],
            llm_fn=lambda prompt: "80mg",
            mode="invalid",
        )


def test_evaluation_prompt_status_answer_format():
    """평가용 프롬프트에 복용 상태 출력 규칙이 포함되는지 확인한다."""
    from src.retrieval.generate_answer import (
        build_prompt,
        build_evaluation_prompt,
    )

    question = "실로스타졸 지금 먹고 있는 거 맞아요?"
    chunks = [
        {
            "chunk_id": "P001-table-fixed_256-0001",
            "text": "실로스타졸 복용 중단",
        }
    ]

    evaluation_prompt = build_evaluation_prompt(question, chunks)
    patient_prompt = build_prompt(question, chunks)

    # 평가용 프롬프트에 복용 상태 출력 규칙이 포함되어야 한다.
    assert "'복용 중' 또는 '중단'으로 답하세요." in evaluation_prompt
    assert "'네', '아니요' 대신" in evaluation_prompt

    # 근거가 부족할 때 답변을 보류하는 규칙도 유지되어야 한다.
    assert "'확인할 수 없습니다'라고 답하세요." in evaluation_prompt

    # 환자용 프롬프트에는 평가 전용 규칙이 없어야 한다.
    assert "'네', '아니요' 대신" not in patient_prompt