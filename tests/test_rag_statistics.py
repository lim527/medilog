"""analyze_rag_statistics 테스트: 보조 정규화 규칙, 입력 검증, 환자 단위 paired bootstrap."""

import json

import pytest

from src.evaluation.analyze_rag_statistics import (
    FINAL_COMPARISONS,
    NOT_SIGNIFICANT,
    SIGNIFICANT_HIGHER,
    SIGNIFICANT_LOWER,
    auxiliary_match,
    build_analysis_rows,
    FINAL_TEST_PATIENTS,
    confidence_label,
    daily_frequency_gold,
    index_questions,
    paired_bootstrap,
    question_set_fingerprints,
    read_jsonl_with_hash,
    run_comparisons,
    summarize_conditions,
    validate_comparisons,
    validate_expected_rows,
    validate_final_questions,
    validate_final_split_patients,
    validate_final_settings,
    validate_statistics_settings,
)
from src.evaluation.evaluate_answers import match_answer


def _q(question, answer="1회/일", qtype="frequency", qid="P001-Q1", pid="P001"):
    return {"qid": qid, "patient_id": pid, "question_type": qtype,
            "question": question, "answer": answer}


DAILY_Q = _q("암로디핀 지금 하루 몇 번 먹는 거예요?")
DAILY_Q2 = _q("암로디핀 하루에 몇 번 먹어야 해요?", answer="2회/일")


def aux(answer, question=DAILY_Q):
    """실제 공식 채점(match_answer)과 연결해서 보조 판정을 확인한다."""
    official = match_answer(answer, question["answer"], None, question["question"])
    return auxiliary_match(answer, question, official)


# ---------------------------------------------------------------------------
# 대상 질문
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "암로디핀 지금 하루 몇 번 먹는 거예요?",
    "하루에 몇 번 먹어야 해요?",
    "암로디핀은 1일 몇 회 복용하나요?",
    "1일 복용 횟수가 어떻게 돼요?",
    "1일에 몇 번 먹어요?",
])
def test_daily_questions_are_included(question):
    assert daily_frequency_gold(_q(question)) == "1회/일"


@pytest.mark.parametrize("question", [
    "암로디핀 복용 횟수가 어떻게 돼요?",     # 기간이 없음
    "일주일에 몇 번 먹어야 해요?",            # 다른 기간
    "하루 걸러 일주일에 몇 번 먹어요?",
    "한 달에 몇 번 먹어야 해요?",
    # 2차 리뷰: "11일"의 일부인 "1일", 하루 기준이 아닌 질문
    "11일에 몇 번 먹었어요?",
    "11일 복용 횟수가 어떻게 돼요?",
    "하루 건너 총 몇 번 먹어요?",
    "하루 걸러 몇 번 먹어요?",
    "하루에 총 몇 번 먹었어요?",
    # 3차 리뷰: 처방 기간 전체, 하루 최대, 특정 시간대 질문
    "처방 기간 동안 하루 몇 번 먹어요?",
    "하루 최대 몇 번까지 먹어도 돼요?",
    "하루 몇 번 이상 먹으면 안 돼요?",
    "아침에 하루 몇 번 먹어요?",
    "하루 중 저녁에 몇 번 먹어요?",
    "식후 하루 몇 번 먹어요?",
    "하루 몇 알 먹어요?",
    "하루 전에 몇 번 먹었어요?",
    # 3차 리뷰에 적힌 반례 그대로
    "하루 한 번 먹던 약은 이번 처방 기간에 몇 번 복용하나요?",
    "하루에 최대 몇 번까지 복용할 수 있나요?",
    "하루 중 아침에는 몇 번 복용하나요?",
])
def test_non_daily_questions_are_excluded(question):
    assert daily_frequency_gold(_q(question)) is None


def test_non_frequency_or_prn_gold_excluded():
    assert daily_frequency_gold(_q("하루 용량이 얼마예요?", "5mg", "dose")) is None
    assert daily_frequency_gold(_q("하루 몇 번 먹어요?", "필요시")) is None


# ---------------------------------------------------------------------------
# 보조 인정 (화이트리스트)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "1회", "1번", "한 번", "한번", "1회.", "1회 복용합니다", "1번 드세요",
    "1회씩 복용하세요", "1회예요", "1회입니다", "1번 먹어요",
])
def test_positive_period_omitted_answer_is_rescued(answer):
    assert aux(answer) == (True, True)


def test_other_count_values():
    assert aux("2번", DAILY_Q2) == (True, True)
    assert aux("두 번 드세요", DAILY_Q2) == (True, True)
    assert aux("1번", DAILY_Q2) == (False, False)


def test_official_exact_stays_correct_without_rescue():
    assert aux("하루 1회") == (True, False)
    assert aux("1회/일") == (True, False)


@pytest.mark.parametrize("answer", [
    # 리뷰에서 지적된 오인정 사례
    "1회/주",
    "1회씩 3일마다",
    "1회가 아닙니다",
    "1회만 복용하지 마세요",
    "-1회",
    "1회로 추정됩니다",
    # 다른 기간
    "주 1회", "일주일에 1번", "12시간마다 1회", "한 달에 1번", "2일에 한 번",
    # 부정·추정·불확실
    "1회는 아니에요", "1번은 안 됩니다", "아마 1회", "1회인 것 같아요", "1회인 듯합니다",
    "1회인지 확인할 수 없습니다", "모르겠습니다", "기록에 없습니다",
    # 복수 횟수·범위·부호
    "1번 또는 2번", "1~2회", "1회 혹은 2회", "1회부터 2회까지", "+1회", "1회나 2회",
    # 다른 값·형식
    "2회", "0회", "1회 용량은 5mg입니다", "한 번에 한 알", "하루 2번",
    "1회 복용 후 다시 1회",
    # 2차 리뷰: 앞부분이 대상·조건·기간을 바꾸는 답변
    "증상이 심하면 이 약은 1회 복용하세요",
    "복용 첫날은 1회 복용하세요",
    "한 해에는 1회 복용하세요",
    "최대 허용 횟수는 1회입니다",
    "다른 약은 1회입니다",
    "2번 먹던 약은 1회입니다",
    "암로디핀은 1번 드시면 됩니다",
    "아침에 1번",
])
def test_not_rescued(answer):
    assert aux(answer) == (False, False)


def test_only_daily_questions_are_rescued():
    assert aux("1회", _q("암로디핀 복용 횟수가 어떻게 돼요?")) == (False, False)
    assert aux("1회", _q("하루 용량이 얼마예요?", "5mg", "dose")) == (False, False)


def test_contains_is_not_changed_and_bogus_match_rejected():
    assert auxiliary_match("1회", DAILY_Q, "contains") == (False, False)
    with pytest.raises(ValueError):
        auxiliary_match("1회", DAILY_Q, "bogus")


# ---------------------------------------------------------------------------
# 입력 스키마·출처 검증
# ---------------------------------------------------------------------------

def _combined(qid="P001-Q1", pid="P001", cond="c", fmt="narrative",
              answer="1번", match="wrong", correct=None, rel=1):
    return {
        "qid": qid, "patient_id": pid, "condition_id": cond, "doc_format": fmt,
        "generated_answer": answer, "answer_match": match,
        "answer_correct": int(match == "exact") if correct is None else correct,
        "relation_complete": rel,
    }


def _build(rows, fmt="narrative", conditions=frozenset({"c"})):
    return build_analysis_rows(rows, {"P001-Q1": DAILY_Q}, fmt, set(conditions), "final")


def test_build_rows_marks_rescued():
    rows = _build([_combined()])
    assert rows[0]["strict_accuracy"] == 0
    assert rows[0]["auxiliary_accuracy"] == 1
    assert rows[0]["rescued"] == 1


@pytest.mark.parametrize("bad", [
    {"answer_match": "bogus"},
    {"answer_correct": 0.9},
    {"answer_correct": "1"},
    {"answer_correct": 1},                # wrong인데 정답 표시
    {"relation_complete": 2},
    {"relation_complete": 0.5},
    {"relation_complete": None},
    {"doc_format": "table"},              # 파일 형식과 다름
    {"condition_id": "unknown"},          # 설정에 없는 조건
    {"qid": "P999-Q1"},                   # 분석 대상(split) 밖 질문
    {"patient_id": "P002"},
])
def test_build_rows_rejects_invalid_input(bad):
    row = {**_combined(), **bad}
    with pytest.raises(ValueError):
        _build([row])


def test_duplicate_qid_in_question_file_rejected():
    with pytest.raises(ValueError):
        index_questions([DAILY_Q, dict(DAILY_Q)])


# ---------------------------------------------------------------------------
# 결과 완전성 검증
# ---------------------------------------------------------------------------

def _keys_rows(conds, fmts, qids):
    return [{"condition_id": c, "doc_format": f, "qid": q}
            for c in conds for f in fmts for q in qids]


QIDS = {"Q1", "Q2", "Q3"}
CONDS = {"a", "b"}
FMTS = {"narrative", "table"}


def test_expected_rows_pass():
    validate_expected_rows(_keys_rows(CONDS, FMTS, QIDS), QIDS, CONDS, FMTS, "t")


@pytest.mark.parametrize("rows", [
    _keys_rows(CONDS, FMTS, {"Q1", "Q2"}),                       # 질문 하나 전부 누락
    _keys_rows({"a"}, FMTS, QIDS),                                # 조건 전체 누락
    _keys_rows(CONDS, FMTS, {"Q1", "Q2", "X9"}),                  # 다른 질문으로 교체
    _keys_rows(CONDS | {"z"}, FMTS, QIDS),                        # 미등록 조건 추가
    _keys_rows(CONDS, FMTS | {"html"}, QIDS),                     # 미등록 형식 추가
    _keys_rows(CONDS, FMTS, QIDS) + _keys_rows({"a"}, {"table"}, {"Q1"}),  # 중복
])
def test_expected_rows_rejects(rows):
    with pytest.raises(ValueError):
        validate_expected_rows(rows, QIDS, CONDS, FMTS, "t")


# ---------------------------------------------------------------------------
# 비교 설정 검증
# ---------------------------------------------------------------------------

def test_validate_comparisons():
    pairs = validate_comparisons([{"condition": "a", "reference": "b"}])
    assert pairs == [("a", "b")]
    for bad in (
        [{"condition": "a", "reference": "b"}, {"condition": "a", "reference": "b"}],
        [{"condition": "a", "reference": "b"}, {"condition": "b", "reference": "a"}],
        [{"condition": "a", "reference": "a"}],
        [{"condition": "a"}],
        [],
    ):
        with pytest.raises(ValueError):
            validate_comparisons(bad)


def test_final_settings_must_match_agreement():
    conds = {c for pair in FINAL_COMPARISONS for c in pair}
    validate_final_settings(list(FINAL_COMPARISONS), conds, {"narrative", "table"})
    with pytest.raises(ValueError):
        validate_final_settings(list(FINAL_COMPARISONS)[:-1], conds, {"narrative", "table"})
    with pytest.raises(ValueError):
        validate_final_settings(list(FINAL_COMPARISONS), conds - {"full_document"},
                                {"narrative", "table"})
    with pytest.raises(ValueError):
        validate_final_settings(list(FINAL_COMPARISONS), conds, {"narrative"})


def test_final_config_matches_agreement():
    import yaml
    from pathlib import Path

    config = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "default.yaml").read_text(encoding="utf-8")
    )
    pairs = validate_comparisons(config["rag_statistics"]["comparisons"])
    final = config["rag_comparison_final"]
    validate_final_settings(
        pairs, {c["id"] for c in final["conditions"]}, set(final["doc_formats"]),
    )


def test_confidence_label():
    assert confidence_label(0.95) == "95%"
    assert confidence_label(0.9) == "90%"


# ---------------------------------------------------------------------------
# paired bootstrap
# ---------------------------------------------------------------------------

def _totals(values):
    return {f"P{i:03d}": (v, 3) for i, v in enumerate(values)}


def test_bootstrap_is_reproducible():
    a = _totals([3, 2, 3, 1, 3, 2, 3, 3])
    b = _totals([2, 2, 1, 1, 3, 1, 2, 2])
    r1 = paired_bootstrap(a, b, 2000, 0.95, 42)
    r2 = paired_bootstrap(a, b, 2000, 0.95, 42)
    assert r1 == r2
    assert r1["difference"] == pytest.approx((20 - 14) / 24)
    assert r1["ci_lower"] <= r1["difference"] <= r1["ci_upper"]
    assert r1["confidence_level"] == 0.95


def test_bootstrap_confidence_level_changes_interval():
    a = _totals([3, 2, 3, 1, 3, 2, 3, 3])
    b = _totals([2, 2, 1, 1, 3, 1, 2, 2])
    r95 = paired_bootstrap(a, b, 2000, 0.95, 42)
    r90 = paired_bootstrap(a, b, 2000, 0.90, 42)
    assert r90["ci_upper"] - r90["ci_lower"] <= r95["ci_upper"] - r95["ci_lower"]


def test_bootstrap_identical_conditions_not_significant():
    a = _totals([3, 2, 1, 3, 0])
    r = paired_bootstrap(a, dict(a), 1000, 0.95, 42)
    assert r["difference"] == 0
    assert (r["ci_lower"], r["ci_upper"]) == (0, 0)
    assert r["interpretation"] == NOT_SIGNIFICANT


def test_bootstrap_clear_difference_is_significant():
    a = _totals([3] * 30)
    b = _totals([1] * 30)
    assert paired_bootstrap(a, b, 1000, 0.95, 42)["interpretation"] == SIGNIFICANT_HIGHER
    assert paired_bootstrap(b, a, 1000, 0.95, 42)["interpretation"] == SIGNIFICANT_LOWER


def test_bootstrap_rejects_unpaired_patients():
    with pytest.raises(ValueError):
        paired_bootstrap(_totals([1, 2]), _totals([1, 2, 3]), 100, 0.95, 42)
    with pytest.raises(ValueError):
        paired_bootstrap({"P1": (1, 3)}, {"P1": (1, 2)}, 100, 0.95, 42)


def _metric_rows():
    rows = []
    for pid in ("P001", "P002", "P003"):
        for fmt in ("narrative", "table"):
            for cond, correct in (("base", 0), ("new", 1)):
                rows.append({
                    "qid": f"{pid}-Q1", "patient_id": pid, "condition_id": cond,
                    "doc_format": fmt, "strict_accuracy": correct,
                    "auxiliary_accuracy": correct, "rescued": 0,
                    "relation_complete": 1,
                })
    return rows


def test_run_comparisons_scopes_and_skips_missing():
    rows = _metric_rows()
    results, skipped = run_comparisons(
        rows, [("new", "base"), ("missing", "base")], 500, 0.95, 42,
    )
    assert skipped == [{"condition": "missing", "reference": "base"}]
    assert len(results) == 3 * 3
    combined = [r for r in results
                if r["scope"] == "combined" and r["metric"] == "strict_accuracy"][0]
    assert combined["n_questions"] == 6
    assert combined["difference"] == 1.0

    summary = summarize_conditions(rows)
    assert summary["combined"]["new"]["n"] == 6
    assert summary["narrative"]["base"]["strict_accuracy"] == 0.0


def test_run_comparisons_rejects_different_question_sets():
    rows = _metric_rows()
    # 같은 환자·같은 질문 수지만 질문 ID가 다름
    for r in rows:
        if r["condition_id"] == "new" and r["patient_id"] == "P001":
            r["qid"] = "P001-Q9"
    with pytest.raises(ValueError):
        run_comparisons(rows, [("new", "base")], 100, 0.95, 42)


def test_read_jsonl_with_hash(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps({"a": 1}) + "\n\n", encoding="utf-8")
    rows, digest = read_jsonl_with_hash(p)
    assert rows == [{"a": 1}]
    assert len(digest) == 64


# ---------------------------------------------------------------------------
# 2차 리뷰: 최종 Test 사전 확정 기준, 설정 타입, U+2028
# ---------------------------------------------------------------------------

def _final_questions():
    qs = []
    for pid in sorted(FINAL_TEST_PATIENTS):
        for i in (1, 2, 3):
            qs.append({"qid": f"{pid}-Q{i}", "patient_id": pid,
                       "question": "q", "question_type": "dose", "answer": "1mg"})
    return qs


def test_final_questions_reject_changed_sets(monkeypatch):
    import src.evaluation.analyze_rag_statistics as mod

    qs = _final_questions()
    qids_hash, content_hash = question_set_fingerprints(qs)
    monkeypatch.setattr(mod, "FINAL_TEST_QIDS_SHA256", qids_hash)
    monkeypatch.setattr(mod, "FINAL_TEST_QUESTIONS_SHA256", content_hash)

    validate_final_questions("test", qs)  # 사전 확정 집합 그대로면 통과

    with pytest.raises(ValueError):       # split을 val로 바꿈
        validate_final_questions("val", qs)
    with pytest.raises(ValueError):       # 질문 1개 제거 (89문항)
        validate_final_questions("test", qs[1:])
    with pytest.raises(ValueError):       # 환자 1명 제거 (29명)
        validate_final_questions("test", qs[3:])
    changed = [dict(q) for q in qs]
    changed[0]["answer"] = "2mg"
    with pytest.raises(ValueError):       # 질문 내용 변경
        validate_final_questions("test", changed)
    renamed = [dict(q) for q in qs]
    renamed[0]["qid"] = renamed[0]["patient_id"] + "-Q9"
    with pytest.raises(ValueError):       # 질문 ID 교체
        validate_final_questions("test", renamed)


def test_fingerprint_ignores_key_order():
    qs = _final_questions()
    reordered = [dict(reversed(list(q.items()))) for q in reversed(qs)]
    assert question_set_fingerprints(qs) == question_set_fingerprints(reordered)


def test_real_test_split_matches_fixed_fingerprint():
    """레포의 실제 질문·split 파일이 사전 확정 Test 기준과 같은지 확인한다."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    split_path = root / "data" / "splits" / "patient_split.json"
    questions_path = root / "data" / "evaluation" / "questions.jsonl"
    if not split_path.is_file() or not questions_path.is_file():
        pytest.skip("split 또는 질문 파일이 없습니다.")
    test_patients = set(json.loads(split_path.read_text(encoding="utf-8"))["test"])
    questions, _ = read_jsonl_with_hash(questions_path)
    validate_final_questions(
        "test", [q for q in questions if q["patient_id"] in test_patients],
    )


@pytest.mark.parametrize("n, conf, seed", [
    (0, 0.95, 42), (True, 0.95, 42), (100.0, 0.95, 42), ("100", 0.95, 42),
    (100, 1.0, 42), (100, 0, 42), (100, True, 42), (100, "0.95", 42),
    (100, 0.95, "42"), (100, 0.95, 4.2), (100, 0.95, True), (100, 0.95, -1),
])
def test_statistics_settings_types(n, conf, seed):
    with pytest.raises(ValueError):
        validate_statistics_settings(n, conf, seed)


def test_statistics_settings_ok():
    validate_statistics_settings(10000, 0.95, 42)


@pytest.mark.parametrize("bad", [
    {"qid": 1}, {"patient_id": None}, {"condition_id": 3}, {"generated_answer": None},
])
def test_build_rows_rejects_non_string_fields(bad):
    with pytest.raises(ValueError):
        _build([{**_combined(), **bad}])


def test_comparison_ids_must_be_strings():
    with pytest.raises(ValueError):
        validate_comparisons([{"condition": 1, "reference": "b"}])


def test_read_jsonl_keeps_u2028_inside_strings(tmp_path):
    p = tmp_path / "x.jsonl"
    rows = [{"a": "줄\u2028안"}, {"b": "다음\u2029줄"}]
    p.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    assert read_jsonl_with_hash(p)[0] == rows


# ---------------------------------------------------------------------------
# 3차 리뷰: 필터링 전 원본 split 검증, 실제 질문 템플릿 유지
# ---------------------------------------------------------------------------

def test_final_split_patients():
    patients = sorted(FINAL_TEST_PATIENTS)
    validate_final_split_patients(patients)
    for bad in (
        patients + ["P999"],             # 질문 없는 환자 추가
        patients + [patients[0]],        # 중복 ID
        patients[1:] + [patients[1]],    # 수는 같지만 중복
        patients[1:],                    # 환자 누락
        patients[1:] + ["P999"],         # 수는 같지만 다른 환자
        "P005",                          # 리스트가 아님
        None,
    ):
        with pytest.raises(ValueError):
            validate_final_split_patients(bad)


def test_real_daily_question_templates_still_included():
    """실제 질문 파일의 하루 횟수 질문 템플릿이 그대로 대상인지 확인한다."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "questions.jsonl"
    if not path.is_file():
        pytest.skip("질문 파일이 없습니다.")
    questions, _ = read_jsonl_with_hash(path)
    for q in questions:
        if q["question_type"] != "frequency" or q["answer"] == "필요시":
            continue
        has_daily_word = "하루" in q["question"]
        assert (daily_frequency_gold(q) is not None) == has_daily_word, q["question"]


@pytest.mark.parametrize("n, conf, seed", [(0, 0.95, 42), (100, 1.5, 42), (100, 0.95, -1), (True, 0.95, 42)])
def test_paired_bootstrap_validates_settings(n, conf, seed):
    a = {"P1": (1, 1), "P2": (0, 1)}
    with pytest.raises(ValueError):
        paired_bootstrap(a, dict(a), n, conf, seed)


@pytest.mark.parametrize("bad", [
    {"qid": None}, {"patient_id": 1}, {"question": None}, {"question_type": 3}, {"answer": None},
])
def test_index_questions_validates_fields(bad):
    with pytest.raises(ValueError):
        index_questions([{**DAILY_Q, **bad}])
    with pytest.raises(ValueError):
        index_questions(["not a dict"])
