"""동일 토큰 예산 검색 평가 모듈의 테스트."""

from copy import deepcopy

import pytest

from src.retrieval.token_budget import (
    select_chunks_within_budget,
)
from src.evaluation import run_token_budget as budget_eval


# ===== 토큰 예산 기반 청크 선택 테스트 =====


@pytest.fixture
def ranked_chunks():
    """유사도 순서대로 정렬된 가상 검색 결과를 준비한다."""

    # 실제 토크나이저의 계산 결과가 아닌 테스트용 가상 토큰 수이다.
    # 예산 초과, 경계값, 후순위 청크 건너뛰기 금지를 검증한다.
    token_counts = [256, 256, 256, 128, 48]

    chunks = []

    start = 0

    for i, token_count in enumerate(
        token_counts, start=1
    ):

        text = f"테스트 청크 {i}"
        end = start + len(text)

        chunks.append({
            "chunk_id": f"C{i:03d}",
            "patient_id": "P001",
            "document_id": "P001-narrative",
            "chunk_method": "fixed_256",
            "text": text,
            "start": start,
            "end": end,
            "token_count": token_count,
            "score": 1.0 - i * 0.1,
            "metadata": {
                "dates": [],
                "drugs": [],
            },
            "source_spans": [
                {
                    "start": start,
                    "end": end,
                }
            ],
        })

        start = end

    return chunks


@pytest.mark.parametrize(
    "budget, expected_count, expected_tokens",
    [
        (1, 0, 0),
        (128, 0, 0),
        (255, 0, 0),
        (256, 1, 256),
        (511, 1, 256),
        (512, 2, 512),
        (640, 2, 512),
        (767, 2, 512),
        (768, 3, 768),
        (895, 3, 768),
        (896, 4, 896),
        (943, 4, 896),
        (944, 5, 944),
        (1024, 5, 944),
        (1536, 5, 944),
    ],
)
def test_select_chunks_within_budget(
    ranked_chunks,
    budget,
    expected_count,
    expected_tokens,
):
    """예산에 맞는 연속된 상위 청크를 선택한다."""

    selected = select_chunks_within_budget(
        ranked_chunks,
        budget,
    )

    assert len(selected) == expected_count

    assert selected == (
        ranked_chunks[:expected_count]
    )

    used_tokens = sum(
        chunk["token_count"]
        for chunk in selected
    )

    assert used_tokens == expected_tokens
    assert used_tokens <= budget


def test_prefix_does_not_skip_oversized_chunk(
    ranked_chunks,
):
    """예산 초과 청크 이후의 작은 청크도 선택하지 않는다."""

    selected = select_chunks_within_budget(
        ranked_chunks,
        640,
        policy="prefix",
    )

    assert [
        chunk["chunk_id"]
        for chunk in selected
    ] == ["C001", "C002"]

    # 세 번째 청크는 남은 예산 128을 초과한다.
    assert ranked_chunks[2]["token_count"] > 128

    # 네 번째 청크는 남은 예산에 들어갈 수 있다.
    assert ranked_chunks[3]["token_count"] <= 128

    # 그러나 prefix 정책에서는 건너뛰지 않는다.
    assert ranked_chunks[3] not in selected
    assert ranked_chunks[4] not in selected


def test_first_oversized_chunk_returns_empty(
    ranked_chunks,
):
    """첫 청크가 예산을 초과하면 뒤의 청크도 선택하지 않는다."""

    selected = select_chunks_within_budget(
        ranked_chunks,
        128,
    )

    assert ranked_chunks[0]["token_count"] > 128
    assert ranked_chunks[-1]["token_count"] <= 128

    assert selected == []


def test_selection_preserves_input(ranked_chunks):
    """원본 청크의 내용과 순서를 변경하지 않는다."""

    original = deepcopy(ranked_chunks)

    selected = select_chunks_within_budget(
        ranked_chunks,
        768,
    )

    assert ranked_chunks == original
    assert selected == original[:3]

    assert selected is not ranked_chunks


def test_selection_preserves_retrieval_order(
    ranked_chunks,
):
    """청크 ID나 토큰 수를 기준으로 재정렬하지 않는다."""

    order = [2, 0, 4, 1, 3]

    reordered = [
        {
            **ranked_chunks[index],
            "score": 1.0 - rank * 0.1,
        }
        for rank, index in enumerate(order)
    ]

    selected = select_chunks_within_budget(
        reordered,
        600,
    )

    assert [
        chunk["chunk_id"]
        for chunk in selected
    ] == ["C003", "C001", "C005"]

    assert selected == reordered[:3]


def test_empty_ranked_chunks():
    """검색 후보가 없으면 빈 리스트를 반환한다."""

    assert select_chunks_within_budget(
        [],
        256,
    ) == []


@pytest.mark.parametrize(
    "budget",
    [
        0,
        -1,
        True,
        False,
        256.0,
        "256",
        None,
    ],
)
def test_rejects_invalid_token_budget(
    ranked_chunks,
    budget,
):
    """양의 정수가 아닌 토큰 예산을 거부한다."""

    with pytest.raises(
        ValueError,
        match="token_budget",
    ):
        select_chunks_within_budget(
            ranked_chunks,
            budget,
        )


@pytest.mark.parametrize(
    "policy",
    [
        "skip",
        "truncate",
        "greedy",
        "",
        None,
    ],
)
def test_rejects_unsupported_policy(
    ranked_chunks,
    policy,
):
    """prefix 이외의 청크 선택 정책을 거부한다."""

    with pytest.raises(
        ValueError,
        match="prefix",
    ):
        select_chunks_within_budget(
            ranked_chunks,
            512,
            policy=policy,
        )


@pytest.mark.parametrize(
    "chunk_id",
    [
        "",
        "   ",
        None,
        123,
        True,
    ],
)
def test_rejects_invalid_chunk_id(
    ranked_chunks,
    chunk_id,
):
    """유효하지 않은 청크 ID를 거부한다."""

    ranked_chunks[0]["chunk_id"] = chunk_id

    with pytest.raises(
        ValueError,
        match="chunk_id",
    ):
        select_chunks_within_budget(
            ranked_chunks,
            512,
        )


def test_rejects_missing_chunk_id(ranked_chunks):
    """청크 ID가 없는 검색 결과를 거부한다."""

    del ranked_chunks[0]["chunk_id"]

    with pytest.raises(
        ValueError,
        match="chunk_id",
    ):
        select_chunks_within_budget(
            ranked_chunks,
            512,
        )


def test_rejects_duplicate_chunk_id(ranked_chunks):
    """동일한 청크가 중복 검색된 경우를 거부한다."""

    ranked_chunks[1]["chunk_id"] = (
        ranked_chunks[0]["chunk_id"]
    )

    with pytest.raises(
        ValueError,
        match="중복된 청크 ID",
    ):
        select_chunks_within_budget(
            ranked_chunks,
            512,
        )


@pytest.mark.parametrize(
    "token_count",
    [
        0,
        -1,
        True,
        False,
        256.0,
        "256",
        None,
    ],
)
def test_rejects_invalid_token_count(
    ranked_chunks,
    token_count,
):
    """양의 정수가 아닌 청크 토큰 수를 거부한다."""

    ranked_chunks[0]["token_count"] = token_count

    with pytest.raises(
        ValueError,
        match="token_count",
    ):
        select_chunks_within_budget(
            ranked_chunks,
            512,
        )


def test_rejects_missing_token_count(ranked_chunks):
    """토큰 수가 없는 청크를 거부한다."""

    del ranked_chunks[0]["token_count"]

    with pytest.raises(
        ValueError,
        match="token_count",
    ):
        select_chunks_within_budget(
            ranked_chunks,
            512,
        )


@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("token_count", 0),
        ("chunk_id", ""),
        ("chunk_id", "C001"),
    ],
)
def test_validates_chunks_outside_budget(
    ranked_chunks,
    field,
    invalid_value,
):
    """선택되지 않는 후순위 청크도 검증한다."""

    ranked_chunks[-1][field] = invalid_value

    # 첫 청크도 선택할 수 없는 예산이다.
    # 하지만 전체 후보 검증은 수행해야 한다.
    with pytest.raises(ValueError):
        select_chunks_within_budget(
            ranked_chunks,
            128,
        )


def test_increasing_budget_preserves_prefix(
    ranked_chunks,
):
    """예산 증가 시 기존 선택 청크가 유지된다."""

    budgets = [
        128,
        256,
        512,
        640,
        768,
        1024,
        1536,
    ]

    previous = []
    previous_tokens = 0

    for budget in budgets:

        selected = select_chunks_within_budget(
            ranked_chunks,
            budget,
        )

        used_tokens = sum(
            chunk["token_count"]
            for chunk in selected
        )

        assert selected[:len(previous)] == previous
        assert len(selected) >= len(previous)
        assert used_tokens >= previous_tokens
        assert used_tokens <= budget

        previous = selected
        previous_tokens = used_tokens



# ===== 질문별 공식 평가 함수 통합 테스트 =====


@pytest.fixture
def budget_evaluation_data():
    """청크 경계에서 분리된 정답 근거를 준비한다."""

    text = (
        "2026-10-01\n"
        "암로디핀 5mg\n"
        "2026-10-10\n"
        "암로디핀 10mg\n"
        "하루 한 번 복용"
    )

    required_spans = []
    gold_spans = []
    distractor_spans = []

    chunks_by_format = {}

    for fmt in ("narrative", "table"):

        document_id = f"P001-{fmt}"

        drug_start = text.rindex("암로디핀")
        value_start = text.index("10mg")
        value_end = value_start + len("10mg")

        date_start = text.index("2026-10-10")
        date_end = date_start + len("2026-10-10")

        freq_start = text.index("하루 한 번 복용")
        freq_end = freq_start + len("하루 한 번 복용")

        distractor_start = text.index("암로디핀 5mg")
        distractor_end = (
            distractor_start + len("암로디핀 5mg")
        )

        # 필수 근거: 약 이름, 현재 용량, 진료 날짜
        document_required = [
            {
                "document_id": document_id,
                "start": drug_start,
                "end": drug_start + len("암로디핀"),
                "roles": ["drug"],
                "hard": False,
            },
            {
                "document_id": document_id,
                "start": value_start,
                "end": value_end,
                "roles": ["value"],
                "hard": fmt == "narrative",
            },
            {
                "document_id": document_id,
                "start": date_start,
                "end": date_end,
                "roles": ["date"],
                "hard": False,
            },
        ]

        required_spans.extend(document_required)

        # 처방 전체 근거에는 복용 횟수도 포함한다.
        gold_spans.extend(deepcopy(document_required))

        gold_spans.append({
            "document_id": document_id,
            "start": freq_start,
            "end": freq_end,
            "roles": ["frequency"],
            "hard": False,
        })

        distractor_spans.append({
            "document_id": document_id,
            "start": distractor_start,
            "end": distractor_end,
        })

        # 실제 원문의 문자 오프셋을 사용한다.
        # 정답 값 10mg은 첫 두 청크에 분리된다.
        intervals = [
            (drug_start, value_start + 2),
            (value_start + 2, value_end),
            (date_start, date_end),
            (freq_start, freq_end),
            (distractor_start, distractor_end),
        ]

        chunks = []

        for rank, (start, end) in enumerate(
            intervals, start=1
        ):

            chunks.append({
                "chunk_id": (
                    f"{document_id}-fixed_256-{rank:04d}"
                ),
                "patient_id": "P001",
                "document_id": document_id,
                "chunk_method": "fixed_256",
                "text": text[start:end],
                "start": start,
                "end": end,

                # 평가 단계 검증을 위한 가상 토큰 수
                "token_count": 100,

                "score": 1.0 - rank * 0.1,
                "metadata": {
                    "dates": [],
                    "drugs": [],
                },
                "source_spans": [
                    {
                        "start": start,
                        "end": end,
                    }
                ],
            })

        chunks_by_format[fmt] = chunks

    question = {
        "qid": "P001-Q1",
        "patient_id": "P001",
        "question": "현재 암로디핀 복용량은 얼마인가요?",
        "question_type": "current_dose",
        "answer": "10mg",
        "gold_rx_ids": ["RX002"],
        "required_evidence_spans": required_spans,
        "gold_evidence_spans": gold_spans,
        "distractor_rx_ids": ["RX001"],
    }

    rx_spans = {
        "RX001": distractor_spans,
    }

    return {
        "text": text,
        "question": question,
        "chunks_by_format": chunks_by_format,
        "rx_spans": rx_spans,
    }


@pytest.mark.parametrize(
    "fmt",
    ["narrative", "table"],
)
def test_budget_question_official_metrics(
    budget_evaluation_data,
    fmt,
):
    """예산별 근거 확보와 혼입을 공식 지표로 평가한다."""

    data = budget_evaluation_data

    ranked = data["chunks_by_format"][fmt]

    budgets = [50, 100, 200, 300, 400, 500]

    rows = budget_eval.evaluate_budget_question(
        question=data["question"],
        ranked_chunks=ranked,
        token_budgets=budgets,
        policy="prefix",
        chunk_method="fixed_256",
        doc_format=fmt,
        rx_spans=data["rx_spans"],
    )

    assert len(rows) == len(budgets)

    # Recall, 공식 관계 완전성, 날짜 제외 관계 완전성,
    # 처방 전체 근거 완전성, distractor 혼입 순서
    expected_metrics = [
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0),
        (1, 0, 1, 0, 0),
        (1, 1, 1, 0, 0),
        (1, 1, 1, 1, 0),
        (1, 1, 1, 1, 1),
    ]

    expected_counts = [0, 1, 2, 3, 4, 5]

    for row, budget, metrics, count in zip(
        rows,
        budgets,
        expected_metrics,
        expected_counts,
    ):

        assert row["qid"] == "P001-Q1"
        assert row["patient_id"] == "P001"
        assert row["question_type"] == "current_dose"
        assert row["chunk_method"] == "fixed_256"
        assert row["doc_format"] == fmt
        assert row["token_budget"] == budget

        assert row["hard"] == int(
            fmt == "narrative"
        )

        assert row["has_distractor"] == 1

        assert row["retrieved_chunk_count"] == count

        assert row["retrieved_chunk_ids"] == [
            chunk["chunk_id"]
            for chunk in ranked[:count]
        ]

        assert row["retrieved_token_count"] == (
            count * 100
        )

        assert row["budget_utilization"] == (
            pytest.approx(count * 100 / budget)
        )

        actual_metrics = (
            row["evidence_recall"],
            row["relation_complete"],
            row["relation_complete_no_date"],
            row["rx_evidence_complete"],
            row["distractor_contamination"],
        )

        assert actual_metrics == metrics

        # 동일 토큰 예산 결과에는 k를 사용하지 않는다.
        assert "k" not in row


@pytest.mark.parametrize(
    "fmt",
    ["narrative", "table"],
)
def test_budget_question_matches_top_k_metrics(
    budget_evaluation_data,
    fmt,
):
    """동일 청크를 사용하면 기존 Top-K 지표와 일치한다."""

    from src.evaluation.evaluate_retrieval import (
        evaluate_retrieval,
    )

    data = budget_evaluation_data
    ranked = data["chunks_by_format"][fmt]

    budgets = [100, 300, 500]

    budget_rows = budget_eval.evaluate_budget_question(
        question=data["question"],
        ranked_chunks=ranked,
        token_budgets=budgets,
        policy="prefix",
        chunk_method="fixed_256",
        doc_format=fmt,
        rx_spans=data["rx_spans"],
    )

    def search_fn(question, k):
        return ranked[:k]

    top_k_result = evaluate_retrieval(
        questions=[data["question"]],
        search_fn=search_fn,
        top_k_candidates=[1, 3, 5],
        fmt=fmt,
        rx_spans=data["rx_spans"],
        chunk_method="fixed_256",
    )

    top_k_rows = {
        row["k"]: row
        for row in top_k_result["rows"]
    }

    common_fields = [
        "qid",
        "patient_id",
        "question_type",
        "chunk_method",
        "doc_format",
        "hard",
        "has_distractor",
        "retrieved_chunk_ids",
        "retrieved_token_count",
        "evidence_recall",
        "relation_complete",
        "relation_complete_no_date",
        "rx_evidence_complete",
        "distractor_contamination",
    ]

    for budget_row in budget_rows:

        k = budget_row["retrieved_chunk_count"]
        top_k_row = top_k_rows[k]

        for field in common_fields:

            assert budget_row[field] == (
                top_k_row[field]
            ), field


@pytest.mark.parametrize(
    "fmt",
    ["narrative", "table"],
)
def test_budget_question_empty_retrieval(
    budget_evaluation_data,
    fmt,
):
    """검색 결과가 없어도 공식 지표를 0으로 계산한다."""

    data = budget_evaluation_data

    rows = budget_eval.evaluate_budget_question(
        question=data["question"],
        ranked_chunks=[],
        token_budgets=[256, 512],
        policy="prefix",
        chunk_method="fixed_256",
        doc_format=fmt,
        rx_spans=data["rx_spans"],
    )

    assert len(rows) == 2

    for row in rows:

        assert row["retrieved_chunk_ids"] == []
        assert row["retrieved_chunk_count"] == 0
        assert row["retrieved_token_count"] == 0
        assert row["budget_utilization"] == 0

        assert row["evidence_recall"] == 0
        assert row["relation_complete"] == 0
        assert row["relation_complete_no_date"] == 0
        assert row["rx_evidence_complete"] == 0
        assert row["distractor_contamination"] == 0

        assert row["has_distractor"] == 1


def test_budget_question_without_distractor(
    budget_evaluation_data,
):
    """Distractor가 없는 질문의 혼입 여부를 검증한다."""

    data = budget_evaluation_data

    question = {
        **data["question"],
        "distractor_rx_ids": [],
    }

    rows = budget_eval.evaluate_budget_question(
        question=question,
        ranked_chunks=data["chunks_by_format"]["narrative"],
        token_budgets=[100, 500],
        policy="prefix",
        chunk_method="fixed_256",
        doc_format="narrative",
        rx_spans=data["rx_spans"],
    )

    for row in rows:

        assert row["has_distractor"] == 0
        assert row["distractor_contamination"] == 0


def test_budget_question_preserves_inputs(
    budget_evaluation_data,
):
    """평가 과정에서 질문, 청크 및 근거를 변경하지 않는다."""

    data = budget_evaluation_data

    original = deepcopy(data)

    budget_eval.evaluate_budget_question(
        question=data["question"],
        ranked_chunks=data["chunks_by_format"]["narrative"],
        token_budgets=[50, 200, 500],
        policy="prefix",
        chunk_method="fixed_256",
        doc_format="narrative",
        rx_spans=data["rx_spans"],
    )

    assert data == original


@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("patient_id", "P999"),
        ("document_id", "P001-table"),
        ("document_id", "P999-narrative"),
        ("chunk_method", "simple_rule"),
    ],
)
def test_budget_question_rejects_wrong_chunk(
    budget_evaluation_data,
    field,
    invalid_value,
):
    """다른 환자·문서·청킹 방법의 청크를 거부한다."""

    data = budget_evaluation_data

    ranked = deepcopy(
        data["chunks_by_format"]["narrative"]
    )

    # 예산으로 선택되지 않는 후순위 청크도 검증한다.
    ranked[-1][field] = invalid_value

    with pytest.raises(ValueError):

        budget_eval.evaluate_budget_question(
            question=data["question"],
            ranked_chunks=ranked,
            token_budgets=[100],
            policy="prefix",
            chunk_method="fixed_256",
            doc_format="narrative",
            rx_spans=data["rx_spans"],
        )


def test_budget_question_rejects_invalid_format(
    budget_evaluation_data,
):
    """지원하지 않는 문서 형식을 거부한다."""

    data = budget_evaluation_data

    with pytest.raises(
        ValueError,
        match="지원하지 않는 문서 형식",
    ):

        budget_eval.evaluate_budget_question(
            question=data["question"],
            ranked_chunks=[],
            token_budgets=[256],
            policy="prefix",
            chunk_method="fixed_256",
            doc_format="invalid",
            rx_spans=data["rx_spans"],
        )



# ===== 결과 집계 및 무결성 테스트 =====


@pytest.fixture
def budget_summary_rows(budget_evaluation_data):
    """집계 분모와 Hard 그룹을 검증할 결과를 준비한다."""

    data = budget_evaluation_data

    ranked = data["chunks_by_format"]["narrative"]

    q1 = deepcopy(data["question"])

    q2 = deepcopy(q1)
    q2["qid"] = "P001-Q2"

    q3 = deepcopy(q1)
    q3["qid"] = "P001-Q3"
    q3["distractor_rx_ids"] = []

    # Q2와 Q3는 non-Hard 질문으로 구성한다.
    for question in (q2, q3):

        for span in question["required_evidence_spans"]:
            span["hard"] = False

        for span in question["gold_evidence_spans"]:
            span["hard"] = False

    rows = []

    for question, candidates in [
        (q1, ranked),
        (q2, []),
        (q3, ranked[:4]),
    ]:

        rows.extend(
            budget_eval.evaluate_budget_question(
                question=question,
                ranked_chunks=candidates,
                token_budgets=[500],
                policy="prefix",
                chunk_method="fixed_256",
                doc_format="narrative",
                rx_spans=data["rx_spans"],
            )
        )

    return rows


def test_budget_metric_means(budget_summary_rows):
    """전체 질문과 distractor 질문의 분모를 구분한다."""

    result = budget_eval.compute_budget_metric_means(
        budget_summary_rows
    )

    assert result == {
        "evidence_recall": 0.6667,
        "relation_complete": 0.6667,
        "relation_complete_no_date": 0.6667,
        "rx_evidence_complete": 0.6667,
        "distractor_contamination": 0.5,
        "retrieved_token_count": 300.0,
        "retrieved_chunk_count": 3.0,
        "budget_utilization": 0.6,
        "empty_retrieval_count": 1,
        "empty_retrieval_rate": 0.3333,
    }


def test_budget_metric_means_without_distractor(
    budget_summary_rows,
):
    """Distractor 질문이 없으면 혼입률을 None으로 처리한다."""

    result = budget_eval.compute_budget_metric_means(
        [budget_summary_rows[2]]
    )

    assert result["distractor_contamination"] is None

    assert result["evidence_recall"] == 1.0
    assert result["relation_complete"] == 1.0
    assert result["retrieved_token_count"] == 400.0
    assert result["empty_retrieval_rate"] == 0.0


def test_budget_metric_means_all_empty(
    budget_summary_rows,
):
    """모든 검색 결과가 비어 있어도 집계한다."""

    result = budget_eval.compute_budget_metric_means(
        [budget_summary_rows[1]]
    )

    assert result == {
        "evidence_recall": 0.0,
        "relation_complete": 0.0,
        "relation_complete_no_date": 0.0,
        "rx_evidence_complete": 0.0,
        "distractor_contamination": 0.0,
        "retrieved_token_count": 0.0,
        "retrieved_chunk_count": 0.0,
        "budget_utilization": 0.0,
        "empty_retrieval_count": 1,
        "empty_retrieval_rate": 1.0,
    }


def test_budget_metric_means_rejects_empty_rows():
    """집계할 질문 자체가 없는 경우를 거부한다."""

    with pytest.raises(
        ValueError,
        match="집계할 평가 결과가 없습니다",
    ):
        budget_eval.compute_budget_metric_means([])


def test_budget_summary_hard_group(
    budget_summary_rows,
):
    """전체 질문과 Hard 질문의 지표를 별도로 집계한다."""

    summary = budget_eval.summarize_budget_rows(
        budget_summary_rows
    )

    key = ("fixed_256", "narrative", 500)

    assert set(summary) == {key}

    condition = summary[key]

    assert condition["n"] == 3
    assert condition["n_hard"] == 1
    assert condition["n_with_distractor"] == 2

    assert condition["all"]["evidence_recall"] == 0.6667
    assert condition["all"]["distractor_contamination"] == 0.5

    assert condition["hard"] == {
        "evidence_recall": 1.0,
        "relation_complete": 1.0,
        "relation_complete_no_date": 1.0,
        "rx_evidence_complete": 1.0,
        "distractor_contamination": 1.0,
        "retrieved_token_count": 500.0,
        "retrieved_chunk_count": 5.0,
        "budget_utilization": 1.0,
        "empty_retrieval_count": 0,
        "empty_retrieval_rate": 0.0,
    }


def test_budget_summary_without_hard(
    budget_summary_rows,
):
    """Hard 질문이 없는 조건을 정상적으로 집계한다."""

    summary = budget_eval.summarize_budget_rows(
        budget_summary_rows[1:]
    )

    condition = summary[
        ("fixed_256", "narrative", 500)
    ]

    assert condition["n"] == 2
    assert condition["n_hard"] == 0
    assert condition["n_with_distractor"] == 1
    assert condition["hard"] is None

    assert condition["all"]["evidence_recall"] == 0.5
    assert condition["all"]["distractor_contamination"] == 0.0


@pytest.fixture
def budget_validation_data(budget_evaluation_data):
    """여러 방법·형식·예산의 전체 평가 결과를 준비한다."""

    data = budget_evaluation_data

    methods = ["fixed_256", "simple_rule"]
    formats = ["narrative", "table"]
    budgets = [50, 100, 200, 300, 400, 500]

    questions = [deepcopy(data["question"])]

    rows = []

    for method in methods:

        for fmt in formats:

            ranked = deepcopy(
                data["chunks_by_format"][fmt]
            )

            # 청킹 방법별 집계와 결과 키 검증을 위한 가상 청크이다.
            # 실제 simple_rule 청킹을 수행하는 테스트는 아니다.
            for chunk in ranked:

                chunk["chunk_method"] = method

                chunk["chunk_id"] = (
                    chunk["chunk_id"].replace(
                        "fixed_256",
                        method,
                    )
                )

            rows.extend(
                budget_eval.evaluate_budget_question(
                    question=questions[0],
                    ranked_chunks=ranked,
                    token_budgets=budgets,
                    policy="prefix",
                    chunk_method=method,
                    doc_format=fmt,
                    rx_spans=data["rx_spans"],
                )
            )

    return {
        "rows": rows,
        "questions": questions,
        "chunk_methods": methods,
        "doc_formats": formats,
        "token_budgets": budgets,
    }


def test_budget_summary_groups_all_conditions(
    budget_validation_data,
):
    """청킹 방법·문서 형식·예산별로 독립적으로 집계한다."""

    data = budget_validation_data

    summary = budget_eval.summarize_budget_rows(
        data["rows"]
    )

    expected_keys = {
        (method, fmt, budget)
        for method in data["chunk_methods"]
        for fmt in data["doc_formats"]
        for budget in data["token_budgets"]
    }

    assert len(summary) == 24
    assert set(summary) == expected_keys

    for (method, fmt, budget), condition in summary.items():

        assert condition["n"] == 1
        assert condition["n_hard"] == int(
            fmt == "narrative"
        )

        assert condition["all"]["retrieved_token_count"] == (
            budget // 100 * 100
        )

        assert condition["all"]["empty_retrieval_count"] == (
            int(budget == 50)
        )


def test_validate_budget_results_success(
    budget_validation_data,
):
    """모든 실험 조건의 정상적인 결과를 허용한다."""

    assert len(budget_validation_data["rows"]) == 24

    budget_eval.validate_budget_results(
        **budget_validation_data
    )


def test_validate_budget_results_preserves_inputs(
    budget_validation_data,
):
    """검증 과정에서 원본 평가 결과를 변경하지 않는다."""

    original = deepcopy(budget_validation_data)

    budget_eval.validate_budget_results(
        **budget_validation_data
    )

    assert budget_validation_data == original


def test_validate_budget_results_unordered_rows(
    budget_validation_data,
):
    """결과 행의 저장 순서와 무관하게 무결성을 검증한다."""

    budget_validation_data["rows"].reverse()

    budget_eval.validate_budget_results(
        **budget_validation_data
    )


def test_validate_budget_results_duplicate_key(
    budget_validation_data,
):
    """동일한 결과 키의 중복을 거부한다."""

    rows = budget_validation_data["rows"]

    rows.append(deepcopy(rows[0]))

    with pytest.raises(
        ValueError,
        match="중복된 평가 결과 키",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


def test_validate_budget_results_missing_key(
    budget_validation_data,
):
    """누락된 실험 조건을 거부한다."""

    budget_validation_data["rows"].pop()

    with pytest.raises(
        ValueError,
        match="평가 결과 조합 불일치",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


def test_validate_budget_results_unexpected_key(
    budget_validation_data,
):
    """설정에 없는 실험 조건을 거부한다."""

    rows = budget_validation_data["rows"]

    extra = deepcopy(rows[0])
    extra["token_budget"] = 999

    rows.append(extra)

    with pytest.raises(
        ValueError,
        match="평가 결과 조합 불일치",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


def test_validate_budget_results_duplicate_question(
    budget_validation_data,
):
    """원본 질문의 중복 qid를 거부한다."""

    questions = budget_validation_data["questions"]

    questions.append(deepcopy(questions[0]))

    with pytest.raises(
        ValueError,
        match="중복 qid",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


def test_validate_budget_results_empty_questions(
    budget_validation_data,
):
    """평가 질문이 없는 실험을 거부한다."""

    budget_validation_data["questions"] = []

    with pytest.raises(
        ValueError,
        match="평가 질문이 없습니다",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


@pytest.mark.parametrize(
    "field",
    [
        "chunk_methods",
        "doc_formats",
        "token_budgets",
    ],
)
def test_validate_budget_results_duplicate_condition(
    budget_validation_data,
    field,
):
    """중복된 실험 조건 설정을 거부한다."""

    values = budget_validation_data[field]

    values.append(values[0])

    with pytest.raises(
        ValueError,
        match="실험 조건에 중복된 값",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


@pytest.mark.parametrize(
    "field, invalid_value, message",
    [
        ("k", 3, "k 필드"),
        ("patient_id", "P999", "환자 ID 불일치"),
        ("question_type", "stop", "질문 유형 불일치"),
        ("hard", 0, "Hard 여부 불일치"),
        ("has_distractor", 0, "Distractor 여부 불일치"),
        ("evidence_recall", 2, "잘못된 이진 지표"),
        ("evidence_recall", True, "잘못된 이진 지표"),
        ("relation_complete", 0.0, "잘못된 이진 지표"),
        ("retrieved_chunk_ids", "C001", "청크 ID 목록 형식"),
        ("retrieved_chunk_ids", [""], "잘못된 청크 ID"),
        ("retrieved_chunk_ids", ["C001", "C001"], "중복 검색 청크"),
        ("retrieved_chunk_count", 99, "검색 청크 수 불일치"),
        ("retrieved_token_count", 301, "검색 토큰 수 오류"),
        ("retrieved_token_count", -1, "검색 토큰 수 오류"),
        ("budget_utilization", 1.1, "사용률 범위 오류"),
        ("budget_utilization", 0.5, "사용률 불일치"),
        ("evidence_recall", 0, "관계 완전성과 Recall 불일치"),
        ("relation_complete_no_date", 0, "날짜 제외 관계 완전성 불일치"),
    ],
)
def test_validate_budget_results_invalid_field(
    budget_validation_data,
    field,
    invalid_value,
    message,
):
    """개별 결과 필드의 무결성 위반을 거부한다."""

    row = next(
        row
        for row in budget_validation_data["rows"]
        if row["chunk_method"] == "fixed_256"
        and row["doc_format"] == "narrative"
        and row["token_budget"] == 300
    )

    row[field] = invalid_value

    with pytest.raises(
        ValueError,
        match=message,
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


def test_validate_budget_results_invalid_empty_metrics(
    budget_validation_data,
):
    """빈 검색 결과에 성공 지표가 기록되는 것을 거부한다."""

    row = next(
        row
        for row in budget_validation_data["rows"]
        if row["token_budget"] == 50
    )

    row["evidence_recall"] = 1

    with pytest.raises(
        ValueError,
        match="빈 검색의 평가 지표 오류",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


def test_validate_budget_results_invalid_empty_tokens(
    budget_validation_data,
):
    """빈 검색 결과에 양의 토큰 수가 기록되는 것을 거부한다."""

    row = next(
        row
        for row in budget_validation_data["rows"]
        if row["token_budget"] == 50
    )

    row["retrieved_token_count"] = 1
    row["budget_utilization"] = 1 / 50

    with pytest.raises(
        ValueError,
        match="빈 검색의 토큰 수 오류",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


def test_validate_budget_results_tokens_below_chunk_count(
    budget_validation_data,
):
    """검색 청크 수보다 토큰 수가 작은 결과를 거부한다."""

    row = next(
        row
        for row in budget_validation_data["rows"]
        if row["token_budget"] == 300
    )

    row["retrieved_token_count"] = 2
    row["budget_utilization"] = 2 / 300

    with pytest.raises(
        ValueError,
        match="검색 청크 수와 토큰 수 불일치",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


def test_validate_budget_results_contamination_without_distractor(
    budget_validation_data,
):
    """Distractor가 없는 질문의 혼입 기록을 거부한다."""

    question = budget_validation_data["questions"][0]
    question["distractor_rx_ids"] = []

    for row in budget_validation_data["rows"]:

        row["has_distractor"] = 0
        row["distractor_contamination"] = 0

    row = next(
        row
        for row in budget_validation_data["rows"]
        if row["token_budget"] == 500
    )

    row["distractor_contamination"] = 1

    with pytest.raises(
        ValueError,
        match="Distractor가 없는 질문에서 혼입 발생",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


def test_validate_budget_results_prefix_mismatch(
    budget_validation_data,
):
    """예산 증가 시 기존 검색 순위가 변경되는 것을 거부한다."""

    row = next(
        row
        for row in budget_validation_data["rows"]
        if row["chunk_method"] == "fixed_256"
        and row["doc_format"] == "narrative"
        and row["token_budget"] == 300
    )

    row["retrieved_chunk_ids"].reverse()

    with pytest.raises(
        ValueError,
        match="예산별 Prefix 불일치",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


def test_validate_budget_results_decreasing_tokens(
    budget_validation_data,
):
    """예산 증가 시 검색 토큰 수가 감소하는 것을 거부한다."""

    row = next(
        row
        for row in budget_validation_data["rows"]
        if row["chunk_method"] == "fixed_256"
        and row["doc_format"] == "narrative"
        and row["token_budget"] == 300
    )

    row["retrieved_token_count"] = 199
    row["budget_utilization"] = 199 / 300

    with pytest.raises(
        ValueError,
        match="예산 증가 시 검색 토큰 수 감소",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )


@pytest.mark.parametrize(
    "field",
    [
        "evidence_recall",
        "relation_complete",
        "relation_complete_no_date",
        "rx_evidence_complete",
        "distractor_contamination",
    ],
)
def test_validate_budget_results_decreasing_metrics(
    budget_validation_data,
    field,
):
    """예산 증가 시 근거 포함 및 혼입 지표의 감소를 거부한다."""

    rows = budget_validation_data["rows"]

    row = next(
        row
        for row in rows
        if row["chunk_method"] == "fixed_256"
        and row["doc_format"] == "narrative"
        and row["token_budget"] == 500
    )

    if field == "distractor_contamination":

        # 이전 예산에서 혼입이 발생했다고 가정한다.
        previous = next(
            row
            for row in rows
            if row["chunk_method"] == "fixed_256"
            and row["doc_format"] == "narrative"
            and row["token_budget"] == 400
        )

        previous[field] = 1

    row[field] = 0

    # 개별 지표 간 관계는 유지하면서
    # 예산 증가에 따른 지표 감소만 검증한다.
    if field in (
        "evidence_recall",
        "relation_complete_no_date",
    ):
        row["relation_complete"] = 0

    with pytest.raises(
        ValueError,
        match="예산 증가 시 지표 감소",
    ):
        budget_eval.validate_budget_results(
            **budget_validation_data
        )



# ===== 전체 실험 실행 함수 Mock 테스트 =====


@pytest.fixture
def mock_budget_experiment(
    monkeypatch,
    tmp_path,
    budget_evaluation_data,
):
    """실제 모델 없이 전체 토큰 예산 실험을 검증한다."""

    data = deepcopy(budget_evaluation_data)

    methods = ["fixed_256", "simple_rule"]
    formats = list(budget_eval.DOC_FORMATS)
    budgets = [50, 100, 200, 300, 500]

    config = {
        "seed": 42,
        "paths": {
            "records": "data/synthetic/records.jsonl",
            "splits_dir": "data/splits",
            "experiment_results_dir": "results/mock",
        },
        "chunking": {
            "tokenizer": "mock-tokenizer",
            "chunk_size_candidates": [256],
        },
        "retrieval": {
            "embedding_model": "mock-model",
            "token_budget_candidates": budgets,
            "token_budget_policy": "prefix",
        },
    }

    splits = {
        "train": ["P002"],
        "val": ["P001"],
        "test": ["P003"],
    }

    records = [
        {
            "patient_id": patient_id,
            "document_id": f"{patient_id}-{fmt}",
            "format": fmt,
            "text": data["text"],
        }
        for patient_id in ("P001", "P002", "P003")
        for fmt in formats
    ]

    questions = []

    for i in range(1, 4):

        question = deepcopy(data["question"])
        question["qid"] = f"P001-Q{i}"

        questions.append(question)

    chunks_by_method = {}

    for method in methods:

        chunks = []

        for patient_id in ("P001", "P002", "P003"):

            for fmt in formats:

                candidates = deepcopy(
                    data["chunks_by_format"][fmt]
                )

                # 조건별 검색 범위 검증용 가상 청크이다.
                # 실제 청킹이나 임베딩을 수행하지 않는다.
                for chunk in candidates:

                    chunk["patient_id"] = patient_id
                    chunk["document_id"] = (
                        f"{patient_id}-{fmt}"
                    )
                    chunk["chunk_method"] = method

                    chunk["chunk_id"] = (
                        chunk["chunk_id"]
                        .replace("P001", patient_id)
                        .replace("fixed_256", method)
                    )

                    # 인덱스의 원본 청크에는 검색 점수가 없다.
                    chunk.pop("score", None)

                chunks.extend(candidates)

        chunks_by_method[method] = chunks

    calls = {
        "model": [],
        "index": [],
        "search": [],
        "split": [],
        "split_check": [],
    }

    model_object = object()

    def fake_model(model_name):

        calls["model"].append(model_name)

        return model_object

    def fake_load_index(chunk_method):

        calls["index"].append(chunk_method)

        return (
            chunk_method,
            chunks_by_method[chunk_method],
        )

    def fake_load_evaluation_data(split):

        calls["split"].append(split)

        assert split == "val"

        return questions, data["rx_spans"]

    def fake_check_splits(actual_splits, patient_ids):

        calls["split_check"].append(
            (deepcopy(actual_splits), list(patient_ids))
        )

        assert actual_splits == splits
        assert patient_ids == ["P001", "P002", "P003"]

    def fake_create_search_fn(
        model,
        index,
        chunks,
        doc_format,
    ):

        assert model is model_object
        assert index in methods
        assert chunks is chunks_by_method[index]

        def search_fn(question, k):

            # 검색 함수에 정답과 근거가 전달되면 실패한다.
            assert set(question) == {
                "question",
                "patient_id",
            }

            assert question["patient_id"] == "P001"

            candidates = [
                chunk
                for chunk in chunks
                if chunk["patient_id"] == question["patient_id"]
                and chunk["document_id"].endswith(
                    f"-{doc_format}"
                )
            ]

            # Top-K가 아닌 전체 후보 검색인지 확인한다.
            assert k == len(candidates) == 5

            calls["search"].append({
                "chunk_method": index,
                "doc_format": doc_format,
                "question": deepcopy(question),
                "k": k,
            })

            return [
                {
                    **deepcopy(chunk),
                    "score": 1.0 - rank * 0.1,
                }
                for rank, chunk in enumerate(
                    candidates, start=1
                )
            ]

        return search_fn

    monkeypatch.setattr(
        budget_eval,
        "PROJECT_ROOT",
        tmp_path,
    )

    monkeypatch.setattr(
        budget_eval,
        "load_config",
        lambda: config,
    )

    monkeypatch.setattr(
        budget_eval,
        "fixed_chunk_methods",
        lambda config: ["fixed_256"],
    )

    monkeypatch.setattr(
        budget_eval,
        "load_records",
        lambda path: records,
    )

    monkeypatch.setattr(
        budget_eval,
        "compute_dataset_hash",
        lambda records: "mock-dataset-hash",
    )

    monkeypatch.setattr(
        budget_eval,
        "load_splits",
        lambda path: splits,
    )

    monkeypatch.setattr(
        budget_eval,
        "check_splits",
        fake_check_splits,
    )

    monkeypatch.setattr(
        budget_eval,
        "load_evaluation_data",
        fake_load_evaluation_data,
    )

    monkeypatch.setattr(
        budget_eval,
        "SentenceTransformer",
        fake_model,
    )

    monkeypatch.setattr(
        budget_eval,
        "load_search_index",
        fake_load_index,
    )

    monkeypatch.setattr(
        budget_eval,
        "create_search_fn",
        fake_create_search_fn,
    )

    return {
        "config": config,
        "records": records,
        "splits": splits,
        "questions": questions,
        "chunks_by_method": chunks_by_method,
        "methods": methods,
        "formats": formats,
        "budgets": budgets,
        "calls": calls,
        "output_dir": (
            tmp_path
            / "results/mock/token_budget/val"
        ),
    }


def test_run_budget_experiment_success(
    mock_budget_experiment,
):
    """전체 실험의 결과 행과 조건별 집계를 검증한다."""

    data = mock_budget_experiment

    result = budget_eval.run_token_budget_evaluation()

    rows = result["rows"]
    summary = result["summary"]

    assert len(rows) == 60
    assert len(summary) == 20

    expected_keys = {
        (question["qid"], method, fmt, budget)
        for question in data["questions"]
        for method in data["methods"]
        for fmt in data["formats"]
        for budget in data["budgets"]
    }

    actual_keys = {
        (
            row["qid"],
            row["chunk_method"],
            row["doc_format"],
            row["token_budget"],
        )
        for row in rows
    }

    assert len(actual_keys) == 60
    assert actual_keys == expected_keys

    for row in rows:

        assert row["patient_id"] == "P001"
        assert "k" not in row

        assert row["retrieved_token_count"] <= (
            row["token_budget"]
        )

        assert all(
            chunk_id.startswith(
                f"P001-{row['doc_format']}-"
            )
            for chunk_id in row["retrieved_chunk_ids"]
        )

    for condition in summary.values():

        assert condition["n"] == 3

    # 실행 함수 자체는 결과 파일을 저장하지 않는다.
    assert result["output_dir"] == data["output_dir"]
    assert not data["output_dir"].exists()


def test_run_budget_experiment_call_counts(
    mock_budget_experiment,
):
    """모델·인덱스 로드와 검색 횟수를 검증한다."""

    data = mock_budget_experiment

    budget_eval.run_token_budget_evaluation()

    calls = data["calls"]

    assert calls["model"] == ["mock-model"]

    assert calls["index"] == [
        "fixed_256",
        "simple_rule",
    ]

    assert calls["split"] == ["val"]
    assert len(calls["split_check"]) == 1

    assert len(calls["search"]) == 12

    for method in data["methods"]:

        for fmt in data["formats"]:

            condition_calls = [
                call
                for call in calls["search"]
                if call["chunk_method"] == method
                and call["doc_format"] == fmt
            ]

            # 예산 수와 무관하게 질문별 한 번만 검색한다.
            assert len(condition_calls) == 3

            assert all(
                call["k"] == 5
                for call in condition_calls
            )


def test_run_budget_experiment_metadata(
    mock_budget_experiment,
):
    """실험 조건과 재현용 메타데이터를 검증한다."""

    data = mock_budget_experiment

    result = budget_eval.run_token_budget_evaluation()

    metadata = result["metadata"]

    expected = {
        "experiment": "token_budget",
        "split": "val",
        "dataset_hash": "mock-dataset-hash",
        "seed": 42,
        "embedding_model": "mock-model",
        "tokenizer": "mock-tokenizer",
        "token_budget_candidates": data["budgets"],
        "token_budget_policy": "prefix",
        "chunk_methods": data["methods"],
        "doc_formats": data["formats"],
        "patient_ids": ["P001"],
        "patient_count": 1,
        "document_count": 2,
        "question_count": 3,
        "condition_count": 20,
        "row_count": 60,
        "search_count": 12,
        "index_load_count": 2,
        "result_key_fields": [
            "qid",
            "chunk_method",
            "doc_format",
            "token_budget",
        ],
        "search_scope": "same_patient_same_format",
        "search_all_candidates": True,
        "reuse_ranking_across_budgets": True,
        "allow_chunk_truncation": False,
        "allow_chunk_skipping": False,
        "include_empty_retrieval": True,
        "token_count_basis": "sum_of_chunk_token_counts",
        "budget_is_upper_limit": True,
        "document_reembedding": False,
    }

    assert metadata == expected


def test_run_budget_experiment_preserves_inputs(
    mock_budget_experiment,
):
    """실험 과정에서 입력 데이터를 변경하지 않는다."""

    data = mock_budget_experiment

    fields = [
        "config",
        "records",
        "splits",
        "questions",
        "chunks_by_method",
    ]

    original = {
        field: deepcopy(data[field])
        for field in fields
    }

    budget_eval.run_token_budget_evaluation()

    for field in fields:

        assert data[field] == original[field]


def test_run_budget_experiment_rejects_existing_output(
    mock_budget_experiment,
):
    """기존 결과가 존재하면 실험을 시작하지 않는다."""

    data = mock_budget_experiment

    output_dir = data["output_dir"]

    output_dir.mkdir(parents=True)

    existing = output_dir / "existing.jsonl"
    existing.write_bytes(b"existing result")

    with pytest.raises(FileExistsError):

        budget_eval.run_token_budget_evaluation()

    assert existing.read_bytes() == b"existing result"

    assert data["calls"]["model"] == []
    assert data["calls"]["index"] == []
    assert data["calls"]["search"] == []


def test_run_budget_experiment_rejects_empty_validation(
    mock_budget_experiment,
):
    """Validation 환자가 없으면 실험을 중단한다."""

    data = mock_budget_experiment

    data["splits"]["val"].clear()

    with pytest.raises(
        ValueError,
        match="Validation 환자가 없습니다",
    ):
        budget_eval.run_token_budget_evaluation()

    assert data["calls"]["model"] == []


@pytest.mark.parametrize(
    "case, message",
    [
        ("missing", "환자별 문서 구성"),
        ("duplicate", "문서 ID가 중복"),
        ("wrong_format", "원본 문서 정보 불일치"),
    ],
)
def test_run_budget_experiment_rejects_invalid_documents(
    mock_budget_experiment,
    case,
    message,
):
    """Validation 문서의 누락과 중복을 차단한다."""

    data = mock_budget_experiment

    records = data["records"]

    target = next(
        record
        for record in records
        if record["document_id"] == "P001-narrative"
    )

    if case == "missing":

        records.remove(target)

    elif case == "duplicate":

        records.append(deepcopy(target))

    else:

        target["format"] = "table"

    with pytest.raises(ValueError, match=message):

        budget_eval.run_token_budget_evaluation()

    assert data["calls"]["model"] == []


@pytest.mark.parametrize(
    "case, message",
    [
        ("empty", "평가 질문이 없습니다"),
        ("foreign_patient", "환자 목록이 Validation"),
        ("duplicate", "질문 ID가 중복"),
    ],
)
def test_run_budget_experiment_rejects_invalid_questions(
    mock_budget_experiment,
    case,
    message,
):
    """잘못된 Validation 평가 질문을 차단한다."""

    data = mock_budget_experiment

    questions = data["questions"]

    if case == "empty":

        questions.clear()

    elif case == "foreign_patient":

        questions[0]["patient_id"] = "P003"

    else:

        questions.append(deepcopy(questions[0]))

    with pytest.raises(ValueError, match=message):

        budget_eval.run_token_budget_evaluation()

    assert data["calls"]["model"] == []


def test_run_budget_experiment_rejects_missing_candidates(
    mock_budget_experiment,
):
    """Validation 환자의 검색 후보 누락을 차단한다."""

    data = mock_budget_experiment

    chunks = data["chunks_by_method"]["fixed_256"]

    chunks[:] = [
        chunk
        for chunk in chunks
        if chunk["document_id"] != "P001-narrative"
    ]

    with pytest.raises(
        ValueError,
        match="검색 후보가 없습니다",
    ):
        budget_eval.run_token_budget_evaluation()

    assert data["calls"]["search"] == []
    assert not data["output_dir"].exists()


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "duplicate",
        "foreign",
        "modified",
    ],
)
def test_run_budget_experiment_rejects_invalid_ranking(
    monkeypatch,
    mock_budget_experiment,
    case,
):
    """검색 결과의 누락·중복·범위 위반·변조를 차단한다."""

    data = mock_budget_experiment

    original_create = budget_eval.create_search_fn

    def invalid_create_search_fn(
        model,
        index,
        chunks,
        doc_format,
    ):

        original_search = original_create(
            model,
            index,
            chunks,
            doc_format=doc_format,
        )

        def search_fn(question, k):

            ranked = original_search(question, k)

            if case == "missing":

                ranked.pop()

            elif case == "duplicate":

                ranked[-1] = deepcopy(ranked[0])

            elif case == "foreign":

                foreign = next(
                    chunk
                    for chunk in chunks
                    if chunk["patient_id"] == "P003"
                    and chunk["document_id"].endswith(
                        f"-{doc_format}"
                    )
                )

                ranked[-1] = {
                    **deepcopy(foreign),
                    "score": 0.1,
                }

            else:

                ranked[-1]["text"] += "변조"

            return ranked

        return search_fn

    monkeypatch.setattr(
        budget_eval,
        "create_search_fn",
        invalid_create_search_fn,
    )

    with pytest.raises(ValueError):

        budget_eval.run_token_budget_evaluation()

    assert len(data["calls"]["search"]) == 1
    assert not data["output_dir"].exists()


# ===== 결과 저장 및 main 연결 테스트 =====


def test_save_budget_results_success(
    tmp_path,
    budget_validation_data,
):
    """평가 결과와 메타데이터를 정확하게 저장한다."""

    import json

    rows = budget_validation_data["rows"]

    metadata = {
        "experiment": "token_budget",
        "split": "val",
        "row_count": len(rows),
    }

    output_dir = tmp_path / "token_budget" / "val"

    original_rows = deepcopy(rows)
    original_metadata = deepcopy(metadata)

    budget_eval.save_token_budget_results(
        rows=rows,
        metadata=metadata,
        output_dir=output_dir,
    )

    assert output_dir.is_dir()

    assert {
        path.name
        for path in output_dir.iterdir()
    } == {
        "retrieval_results.jsonl",
        "metadata.json",
    }

    results_path = output_dir / "retrieval_results.jsonl"

    with results_path.open(
        "r",
        encoding="utf-8",
    ) as f:

        saved_rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    metadata_path = output_dir / "metadata.json"

    with metadata_path.open(
        "r",
        encoding="utf-8",
    ) as f:

        saved_metadata = json.load(f)

    assert saved_rows == original_rows
    assert saved_metadata == original_metadata

    assert rows == original_rows
    assert metadata == original_metadata

    assert not list(
        tmp_path.rglob(".token_budget_*")
    )


def test_save_budget_results_rejects_overwrite(
    tmp_path,
    budget_validation_data,
):
    """기존 평가 결과를 덮어쓰지 않는다."""

    rows = budget_validation_data["rows"]

    metadata = {
        "row_count": len(rows),
    }

    output_dir = tmp_path / "token_budget" / "val"

    budget_eval.save_token_budget_results(
        rows=rows,
        metadata=metadata,
        output_dir=output_dir,
    )

    original_files = {
        path.name: path.read_bytes()
        for path in output_dir.iterdir()
    }

    with pytest.raises(FileExistsError):

        budget_eval.save_token_budget_results(
            rows=rows,
            metadata=metadata,
            output_dir=output_dir,
        )

    actual_files = {
        path.name: path.read_bytes()
        for path in output_dir.iterdir()
    }

    assert actual_files == original_files


def test_save_budget_results_rejects_empty(
    tmp_path,
):
    """빈 평가 결과의 저장을 거부한다."""

    output_dir = tmp_path / "token_budget" / "val"

    with pytest.raises(
        ValueError,
        match="저장할 평가 결과가 없습니다",
    ):

        budget_eval.save_token_budget_results(
            rows=[],
            metadata={"row_count": 0},
            output_dir=output_dir,
        )

    assert not output_dir.exists()


def test_save_budget_results_rejects_row_count_mismatch(
    tmp_path,
    budget_validation_data,
):
    """메타데이터의 결과 행 수 불일치를 거부한다."""

    rows = budget_validation_data["rows"]

    output_dir = tmp_path / "token_budget" / "val"

    with pytest.raises(
        ValueError,
        match="메타데이터와 결과 행 수",
    ):

        budget_eval.save_token_budget_results(
            rows=rows,
            metadata={
                "row_count": len(rows) + 1,
            },
            output_dir=output_dir,
        )

    assert not output_dir.exists()


def test_save_budget_results_rejects_duplicate_keys(
    tmp_path,
    budget_validation_data,
):
    """중복된 평가 결과 키의 저장을 거부한다."""

    rows = deepcopy(
        budget_validation_data["rows"]
    )

    rows.append(deepcopy(rows[0]))

    output_dir = tmp_path / "token_budget" / "val"

    with pytest.raises(
        ValueError,
        match="중복 키",
    ):

        budget_eval.save_token_budget_results(
            rows=rows,
            metadata={
                "row_count": len(rows),
            },
            output_dir=output_dir,
        )

    assert not output_dir.exists()


@pytest.mark.parametrize(
    "target",
    ["rows", "metadata"],
)
def test_save_budget_results_cleans_failed_write(
    tmp_path,
    budget_validation_data,
    target,
):
    """직렬화 실패 시 불완전한 결과와 임시 폴더를 제거한다."""

    rows = deepcopy(
        budget_validation_data["rows"]
    )

    metadata = {
        "row_count": len(rows),
    }

    if target == "rows":

        # 일부 결과가 기록된 이후 저장에 실패하도록 한다.
        rows[-1]["budget_utilization"] = float("nan")

    else:

        # 결과 JSONL 작성 이후 메타데이터 저장에 실패한다.
        metadata["invalid_value"] = float("nan")

    output_dir = tmp_path / "token_budget" / "val"

    with pytest.raises(ValueError):

        budget_eval.save_token_budget_results(
            rows=rows,
            metadata=metadata,
            output_dir=output_dir,
        )

    assert not output_dir.exists()

    assert not list(
        tmp_path.rglob(".token_budget_*")
    )

    assert not list(
        tmp_path.rglob("retrieval_results.jsonl")
    )

    assert not list(
        tmp_path.rglob("metadata.json")
    )


def test_budget_main_runs_and_saves(
    monkeypatch,
    mock_budget_experiment,
    capsys,
):
    """main에서 평가 실행과 실제 결과 저장을 연결한다."""

    import json
    from unittest.mock import Mock

    data = mock_budget_experiment

    original_run = budget_eval.run_token_budget_evaluation
    original_save = budget_eval.save_token_budget_results

    run_mock = Mock(wraps=original_run)
    save_mock = Mock(wraps=original_save)

    monkeypatch.setattr(
        budget_eval,
        "run_token_budget_evaluation",
        run_mock,
    )

    monkeypatch.setattr(
        budget_eval,
        "save_token_budget_results",
        save_mock,
    )

    budget_eval.main()

    run_mock.assert_called_once_with()
    save_mock.assert_called_once()

    output_dir = data["output_dir"]

    assert output_dir.is_dir()

    with (
        output_dir / "retrieval_results.jsonl"
    ).open("r", encoding="utf-8") as f:

        rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    with (
        output_dir / "metadata.json"
    ).open("r", encoding="utf-8") as f:

        metadata = json.load(f)

    assert len(rows) == 60
    assert metadata["row_count"] == 60
    assert metadata["condition_count"] == 20
    assert metadata["search_count"] == 12
    assert metadata["index_load_count"] == 2

    captured = capsys.readouterr()

    assert (
        "TOKEN BUDGET EVALUATION SUMMARY"
        in captured.out
    )

    assert (
        "TOKEN BUDGET EVALUATION SAVED"
        in captured.out
    )


def test_budget_main_does_not_save_on_evaluation_failure(
    monkeypatch,
    capsys,
):
    """평가에 실패하면 결과 저장을 호출하지 않는다."""

    from unittest.mock import Mock

    run_mock = Mock(
        side_effect=ValueError("테스트 평가 실패")
    )

    save_mock = Mock()

    monkeypatch.setattr(
        budget_eval,
        "run_token_budget_evaluation",
        run_mock,
    )

    monkeypatch.setattr(
        budget_eval,
        "save_token_budget_results",
        save_mock,
    )

    with pytest.raises(
        ValueError,
        match="테스트 평가 실패",
    ):

        budget_eval.main()

    run_mock.assert_called_once_with()
    save_mock.assert_not_called()

    captured = capsys.readouterr()

    assert (
        "TOKEN BUDGET EVALUATION SAVED"
        not in captured.out
    )


# ===== Test split 지원 검증 =====


def test_budget_output_dir_by_split(
    mock_budget_experiment,
):
    """Validation과 Test의 결과 저장 경로를 분리한다."""

    data = mock_budget_experiment
    config = data["config"]

    val_dir = budget_eval.get_token_budget_output_dir(config)
    test_dir = budget_eval.get_token_budget_output_dir(
        config, split="test"
    )

    assert val_dir == data["output_dir"]
    assert test_dir == val_dir.parent / "test"
    assert val_dir != test_dir


@pytest.mark.parametrize("split", ["all", "train", "invalid"])
def test_budget_rejects_invalid_split(
    mock_budget_experiment,
    split,
):
    """지원하지 않는 split은 모델 로드 전에 거부한다."""

    data = mock_budget_experiment

    with pytest.raises(ValueError, match="지원하지 않는 split"):
        budget_eval.get_token_budget_output_dir(
            data["config"], split=split
        )

    with pytest.raises(ValueError, match="지원하지 않는 split"):
        budget_eval.run_token_budget_evaluation(split=split)

    assert data["calls"]["model"] == []
    assert data["calls"]["index"] == []
    assert data["calls"]["search"] == []


def test_budget_test_split_rejects_existing_output(
    mock_budget_experiment,
):
    """기존 Test 결과를 덮어쓰지 않는다."""

    data = mock_budget_experiment
    test_dir = data["output_dir"].parent / "test"

    test_dir.mkdir(parents=True)

    existing = test_dir / "existing.jsonl"
    existing.write_bytes(b"existing test result")

    with pytest.raises(FileExistsError):
        budget_eval.run_token_budget_evaluation(split="test")

    assert existing.read_bytes() == b"existing test result"

    assert data["calls"]["model"] == []
    assert data["calls"]["index"] == []
    assert data["calls"]["search"] == []


def test_budget_test_split_rejects_validation_questions(
    monkeypatch,
    mock_budget_experiment,
):
    """Test 평가에 Validation 질문이 섞이면 중단한다."""

    data = mock_budget_experiment

    def fake_load_evaluation_data(split):
        assert split == "test"
        return data["questions"], {}

    monkeypatch.setattr(
        budget_eval,
        "load_evaluation_data",
        fake_load_evaluation_data,
    )

    with pytest.raises(
        ValueError,
        match="환자 목록이 Test 분할과 다릅니다",
    ):
        budget_eval.run_token_budget_evaluation(split="test")

    assert data["calls"]["model"] == []
    assert data["calls"]["search"] == []


def test_budget_test_split_preserves_validation_output(
    monkeypatch,
    mock_budget_experiment,
):
    """Test 실행 준비 시 기존 Validation 결과를 보호한다."""

    data = mock_budget_experiment
    val_dir = data["output_dir"]
    test_dir = val_dir.parent / "test"

    val_dir.mkdir(parents=True)

    existing = val_dir / "existing.jsonl"
    existing.write_bytes(b"existing validation result")

    def fake_load_evaluation_data(split):
        assert split == "test"
        return [], {}

    monkeypatch.setattr(
        budget_eval,
        "load_evaluation_data",
        fake_load_evaluation_data,
    )

    # Validation 결과가 있어도 Test 실행 준비는 가능하다.
    # 빈 질문 오류까지 도달하는지 확인한다.
    with pytest.raises(
        ValueError,
        match="Test 평가 질문이 없습니다",
    ):
        budget_eval.run_token_budget_evaluation(split="test")

    assert existing.read_bytes() == b"existing validation result"
    assert not test_dir.exists()
    assert data["calls"]["model"] == []


def test_budget_main_passes_test_split(monkeypatch):
    """main이 선택한 Test split과 청킹 방법을 전달한다."""

    from unittest.mock import Mock

    run_mock = Mock(
        side_effect=RuntimeError("mock stop")
    )

    monkeypatch.setattr(
        budget_eval,
        "run_token_budget_evaluation",
        run_mock,
    )

    with pytest.raises(RuntimeError, match="mock stop"):
        budget_eval.main(
            methods=["fixed_256"],
            split="test",
        )

    run_mock.assert_called_once_with(
        methods=["fixed_256"],
        split="test",
    )


def test_budget_main_runs_and_saves_test_split(
    monkeypatch,
    mock_budget_experiment,
    budget_evaluation_data,
):
    """Test 환자만 검색하고 별도 경로에 결과를 저장한다."""

    import json

    data = mock_budget_experiment

    # 가상 Validation 질문을 가상 Test 질문으로 변환한다.
    questions = deepcopy(data["questions"])
    rx_spans = deepcopy(budget_evaluation_data["rx_spans"])

    for question in questions:
        question["qid"] = question["qid"].replace(
            "P001", "P003"
        )
        question["patient_id"] = "P003"

        for field in (
            "required_evidence_spans",
            "gold_evidence_spans",
        ):
            for span in question[field]:
                span["document_id"] = span[
                    "document_id"
                ].replace("P001", "P003")

    for spans in rx_spans.values():
        for span in spans:
            span["document_id"] = span[
                "document_id"
            ].replace("P001", "P003")

    def fake_load_evaluation_data(split):
        data["calls"]["split"].append(split)

        assert split == "test"

        return questions, rx_spans

    def fake_create_search_fn(
        model,
        index,
        chunks,
        doc_format,
    ):
        assert index in data["methods"]
        assert chunks is data["chunks_by_method"][index]

        def search_fn(question, k):
            # 정답 및 근거 정보의 검색 단계 유입을 차단한다.
            assert set(question) == {
                "question",
                "patient_id",
            }

            assert question["patient_id"] == "P003"

            candidates = [
                chunk
                for chunk in chunks
                if chunk["patient_id"] == "P003"
                and chunk["document_id"].endswith(
                    f"-{doc_format}"
                )
            ]

            assert k == len(candidates) == 5

            data["calls"]["search"].append({
                "chunk_method": index,
                "doc_format": doc_format,
                "question": deepcopy(question),
                "k": k,
            })

            return [
                {
                    **deepcopy(chunk),
                    "score": 1.0 - rank * 0.1,
                }
                for rank, chunk in enumerate(
                    candidates, start=1
                )
            ]

        return search_fn

    monkeypatch.setattr(
        budget_eval,
        "load_evaluation_data",
        fake_load_evaluation_data,
    )

    monkeypatch.setattr(
        budget_eval,
        "create_search_fn",
        fake_create_search_fn,
    )

    # 기존 Validation 결과가 존재하는 상황을 재현한다.
    val_dir = data["output_dir"]
    val_dir.mkdir(parents=True)

    existing = val_dir / "retrieval_results.jsonl"
    existing.write_bytes(b"existing validation result")

    test_dir = val_dir.parent / "test"

    assert not test_dir.exists()

    # 실제 평가 및 저장 로직을 Mock 검색과 연결한다.
    budget_eval.main(split="test")

    assert test_dir.is_dir()

    rows = [
        json.loads(line)
        for line in (
            test_dir / "retrieval_results.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    metadata = json.loads(
        (test_dir / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    # Test 분할 및 결과 수 검증
    assert metadata["split"] == "test"
    assert metadata["patient_ids"] == ["P003"]
    assert metadata["patient_count"] == 1
    assert metadata["document_count"] == 2
    assert metadata["question_count"] == 3
    assert metadata["condition_count"] == 20
    assert metadata["row_count"] == 60
    assert metadata["search_count"] == 12
    assert metadata["index_load_count"] == 2

    assert len(rows) == 60

    assert {row["qid"] for row in rows} == {
        "P003-Q1",
        "P003-Q2",
        "P003-Q3",
    }

    assert all(
        row["patient_id"] == "P003"
        for row in rows
    )

    assert all(
        chunk_id.startswith("P003-")
        for row in rows
        for chunk_id in row["retrieved_chunk_ids"]
    )

    keys = {
        (
            row["qid"],
            row["chunk_method"],
            row["doc_format"],
            row["token_budget"],
        )
        for row in rows
    }

    assert len(keys) == 60

    # 실제 호출 횟수 검증
    assert data["calls"]["split"] == ["test"]
    assert len(data["calls"]["model"]) == 1
    assert len(data["calls"]["index"]) == 2
    assert len(data["calls"]["search"]) == 12

    # 기존 Validation 결과가 변경되지 않았는지 확인한다.
    assert existing.read_bytes() == b"existing validation result"
    assert list(val_dir.iterdir()) == [existing]