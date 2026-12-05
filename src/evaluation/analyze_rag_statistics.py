"""
RAG 비교 실험 통계 분석: 보조 정규화 지표 + 환자 단위 paired bootstrap.

공식 평가(run_rag_comparison --evaluate-only)가 저장한 evaluation/combined_results.jsonl을
읽기만 하고, 공식 평가 결과와 답변 원본은 바꾸지 않는다. 결과는 별도 폴더에 저장한다.

팀 합의 (2026-12-04, Test 평가 전에 고정)
1. 공식 Strict 지표(answer_correct)는 그대로 두고, 결론도 Strict 기준으로 낸다.
2. 보조 정규화 지표(auxiliary_accuracy): 하루 복용 횟수를 묻는 질문에서만
   기간이 생략된 "n회/n번"을 정답 "n회/일"과 같은 것으로 인정한다.
   - 대상 질문: question_type이 frequency이고, 질문이 "하루"/"1일" 기준 횟수를 묻고
     (다른 기간 표현 없음), 정답이 "N회/일"인 질문.
   - 공식 채점이 이미 정답(exact)이면 그대로 정답.
   - 공식 채점이 오답(wrong)이고, 답변 전체가 앞부분 없이 횟수로 시작하는 짧은 긍정형 문장
     (예: "1회", "1번", "한 번", "1회 복용합니다", "1번 드세요")이며,
     그 횟수가 정답과 같을 때만 정답으로 바꾼다 (화이트리스트 방식).
     대상·조건·기간을 바꿀 수 있는 앞부분("다른 약은", "복용 첫날은", "최대 허용 횟수는")은
     허용하지 않는다.
   - 하루 기준이 아닌 질문("하루 건너", "하루 걸러", "총 몇 번")과 "11일"처럼 숫자의 일부인
     "1일"은 대상 질문에서 제외한다.
   - 다른 기간("1회/주", "3일마다"), 부정("아닙니다", "마세요"), 추정("추정됩니다"),
     부호("-1회"), 복수 횟수("1번 또는 2번"), 모름 답변은 모두 오답 그대로 둔다.
   - 관계 서술 답변(contains)은 공식 기준 그대로 둔다.
   - 정규화는 normalize.py의 normalize_frequency_period_omitted만 쓴다 (CLAUDE.md 규칙).
3. 통계: 환자 단위 paired bootstrap (공통 seed, 10,000회, 백분위 신뢰구간).
   - 같은 환자의 질문은 서로 독립이 아니므로 환자를 복원추출하고, 뽑힌 환자의 질문은 모두 포함한다.
   - 모든 조건이 같은 질문을 쓰므로 두 조건의 차이를 같은 재표본에서 계산한다 (paired).
   - 차이 = condition - reference. 신뢰구간이 0을 포함하면 "유의한 차이를 확인하지 못함"으로
     해석한다 (두 조건이 같다는 증명이 아님).
   - 범위: 서술형(narrative), 표형(table), 통합(combined: 두 형식의 답변을 환자별로 합침).
4. 최종 Test(final)는 split=test, 사전에 확정한 Test 환자 30명·질문 90개(ID와 내용 지문),
   9조건 x 2형식 = 1,620행이 정확히 있어야 하고, 사전에 확정한 비교 10쌍이 모두 계산되어야 한다.
   Validation(base, additional)은 설정에 있는 조건 중 결과가 있는 조건만 분석하고(부분 분석),
   결과가 없는 조건이 들어간 비교는 건너뛴다. 결과가 있는 조건은 질문이 빠짐없이 있어야 한다.

실행 예
    # 최종 Test (분담 답변 병합 + 공식 평가 이후)
    python -m src.evaluation.analyze_rag_statistics --experiments final
    # Validation (기존 8조건 + 추가 6조건을 함께 분석)
    python -m src.evaluation.analyze_rag_statistics --experiments base additional
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.evaluate_answers import UNKNOWN, extract_answer_fields
from src.preprocess.normalize import (
    normalize_frequency,
    normalize_frequency_period_omitted,
)


# 실험 이름 -> configs/default.yaml의 설정 키
EXPERIMENT_KEYS = {
    "base": "rag_comparison",
    "additional": "rag_comparison_additional",
    "final": "rag_comparison_final",
}

SCOPES = ("narrative", "table", "combined")
METRICS = ("strict_accuracy", "auxiliary_accuracy", "relation_complete")
VALID_ANSWER_MATCHES = {"exact", "contains", "wrong"}

# 최종 Test에서 사전에 확정한 비교 쌍 (2026-12-04 합의). config가 바뀌어도 여기와 같아야 한다.
FINAL_COMPARISONS = (
    ("simple_rule_k3", "fixed_256_k3"),
    ("learned_a0_k3", "fixed_256_k3"),
    ("simple_rule_date_k3", "fixed_256_k3"),
    ("simple_rule_b256", "fixed_256_b256"),
    ("learned_a0_b256", "fixed_256_b256"),
    ("simple_rule_date_b256", "fixed_256_b256"),
    ("fixed_256_b256", "full_document"),
    ("simple_rule_b256", "full_document"),
    ("learned_a0_b256", "full_document"),
    ("simple_rule_date_b256", "full_document"),
)
FINAL_DOC_FORMATS = ("narrative", "table")
FINAL_SPLIT = "test"
# 사전에 확정한 최종 Test 환자 (data/splits/patient_split.json의 test, 2026-12-04 기준)
FINAL_TEST_PATIENTS = frozenset({
    "P005", "P006", "P021", "P025", "P026", "P032", "P037", "P039", "P053", "P058",
    "P060", "P065", "P069", "P074", "P091", "P099", "P114", "P126", "P129", "P137",
    "P142", "P149", "P150", "P162", "P167", "P168", "P173", "P185", "P187", "P199",
})
FINAL_TEST_QUESTION_COUNT = 90
# Test 질문 90개의 ID 목록 지문과 내용 지문 (canonical JSON이라 줄바꿈 형식과 무관)
FINAL_TEST_QIDS_SHA256 = "e15f9f2b3599d6fa5335a8259765aff0d9e4154f47448de850af0ac188183ecc"
FINAL_TEST_QUESTIONS_SHA256 = "44b1c1d05029747bfe0b3e8034848647a966b0da41a1240df36e01161305d325"

NOT_SIGNIFICANT = "유의한 차이를 확인하지 못함"
SIGNIFICANT_HIGHER = "condition이 유의하게 높음"
SIGNIFICANT_LOWER = "condition이 유의하게 낮음"


# ---------------------------------------------------------------------------
# 보조 정규화 지표
# ---------------------------------------------------------------------------

# 질문이 "하루(1일) 복용 횟수"를 직접 묻는지 (화이트리스트).
#   "하루 몇 번", "하루에 몇 회", "1일 몇 번", "하루 복용 횟수", "1일 복용 횟수"
# "11일"의 일부인 "1일"은 제외한다.
_DAILY_QUESTION = re.compile(
    r"(?:하루|(?<!\d)1 ?일)(?: ?에)? ?(?:몇 ?(?:번|회)|(?:복용 ?)?횟수)"
)
# 일일 복용 횟수가 아닌 것을 묻는 질문: 기간 전체·총 횟수, 하루 최대/최소, 특정 시간대,
# 하루 건너/걸러 등
_NOT_DAILY_QUESTION = re.compile(
    r"건너|걸러|총|누적|전체|기간|동안|며칠|최대|최소|최고|많이|적게|이상|이하|넘"
    r"|아침|점심|저녁|밤|자기 ?전|취침|식전|식후|공복|오전|오후|새벽"
)
# 하루가 아닌 다른 기간 (질문·답변 공통)
_OTHER_PERIOD = re.compile(
    r"일주일|주일|매주|주에|주 ?\d|\d+ ?주|격일|이틀|사흘|\d+ ?일 ?(?:마다|간|에 ?한)|마다|해에|한 ?해"
    r"|개월|매월|한 ?달|달에|\d+ ?년|매년|\d+ ?시간|시간마다"
)
_DAILY_CANON = re.compile(r"\d+회/일")

# 보조 인정 답변 화이트리스트: 답변 "전체"가 이 형태여야 한다.
#   횟수 [씩] [허용된 서술어] [. 또는 !]
# 앞부분 텍스트는 허용하지 않는다. "다른 약은", "복용 첫날은", "최대 허용 횟수는" 같은 앞부분이
# 대상·조건·기간을 바꿀 수 있기 때문이다 (Validation 구제 30건은 모두 "1회"/"1번" 형태).
_AUX_ANSWER = re.compile(
    r"(?P<count>[1-9]\d*|한|두|세|네) ?(?:회|번)"
    r"(?: ?씩)?"
    r"(?: ?(?:복용(?:합니다|하세요|해요)|드세요|드십니다|먹어요|먹습니다|입니다|이에요|예요))?"
    r" ?[.!]?"
)
# 화이트리스트를 통과해도 이런 표현이 있으면 인정하지 않는다 (부정·추정·불확실·부호·범위).
_BLOCKED = re.compile(
    r"아니|않|말|마세요|못|없|추정|아마|같아|같습|듯|확인|모르|또는|혹은|이나|부터|까지"
    r"|[/~+\-]"
)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def daily_frequency_gold(question: dict[str, Any]) -> str | None:
    """하루 복용 횟수를 묻는 질문이면 정규화된 정답("N회/일")을, 아니면 None을 돌려준다."""
    if question["question_type"] != "frequency":
        return None
    text = _clean(question["question"])
    if not _DAILY_QUESTION.search(text):
        return None
    if _NOT_DAILY_QUESTION.search(text) or _OTHER_PERIOD.search(text):
        return None
    try:
        gold = normalize_frequency(question["answer"])
    except ValueError:
        return None
    return gold if _DAILY_CANON.fullmatch(gold) else None


def auxiliary_match(
    generated_answer: str,
    question: dict[str, Any],
    official_match: str,
) -> tuple[bool, bool]:
    """보조 정규화 기준의 정답 여부와 구제 여부를 돌려준다: (auxiliary_correct, rescued).

    official_match: 공식 채점 결과 ("exact" / "contains" / "wrong")
    rescued: 공식 기준 오답이었지만 보조 정규화로 정답이 된 경우 True
    """
    if official_match not in VALID_ANSWER_MATCHES:
        raise ValueError(f"알 수 없는 공식 판정 값: {official_match!r}")
    if official_match == "exact":
        return True, False
    if official_match != "wrong":
        return False, False

    gold = daily_frequency_gold(question)
    if gold is None:
        return False, False

    text = _clean(generated_answer)
    if _BLOCKED.search(text) or _OTHER_PERIOD.search(text):
        return False, False

    got = extract_answer_fields(text)
    # 공식 채점이 찾은 횟수 표현이 있거나(예: "하루 2번") 모름 답변이면 공식 판정을 따른다.
    if got["freq"] or got["status"] == UNKNOWN:
        return False, False

    m = _AUX_ANSWER.fullmatch(text)
    if m is None:
        return False, False

    value = normalize_frequency_period_omitted(f"{m.group('count')}회")
    if value == gold:
        return True, True
    return False, False


# ---------------------------------------------------------------------------
# 입력 검증
# ---------------------------------------------------------------------------

def _is_binary(value: Any) -> bool:
    """0/1 이진 값인지 (bool, 정수 0/1, 실수 0.0/1.0만 허용)."""
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value in (0, 1)
    return False


def index_questions(questions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """질문 레코드의 필수 필드·타입과 ID 유일성을 확인하고 qid -> 질문 사전을 만든다."""
    for i, q in enumerate(questions):
        if not isinstance(q, dict):
            raise ValueError(f"{i}번째 질문이 객체가 아닙니다.")
        for key in ("qid", "patient_id", "question", "question_type", "answer"):
            if not isinstance(q.get(key), str):
                raise ValueError(f"{i}번째 질문의 {key}가 문자열이 아닙니다: {q.get(key)!r}")
    counts = Counter(q["qid"] for q in questions)
    duplicated = sorted(q for q, n in counts.items() if n > 1)
    if duplicated:
        raise ValueError(f"질문 파일에 중복 QID가 있습니다: {duplicated[:5]}")
    return {q["qid"]: q for q in questions}


def build_analysis_rows(
    combined_rows: list[dict[str, Any]],
    questions_by_id: dict[str, dict[str, Any]],
    expected_doc_format: str,
    allowed_conditions: set[str],
    experiment: str,
) -> list[dict[str, Any]]:
    """평가 결과 파일 하나(실험 x 문서 형식)의 행을 검증하고 보조 정규화 결과를 붙인다."""
    required = (
        "qid", "patient_id", "condition_id", "doc_format",
        "generated_answer", "answer_match", "answer_correct",
        "relation_complete",
    )
    rows = []

    for i, row in enumerate(combined_rows):
        where = f"{experiment}/{expected_doc_format} {i}번째 행"
        missing = [k for k in required if k not in row]
        if missing:
            raise ValueError(f"{where}: 필드가 없습니다 {missing}")

        for key in ("qid", "patient_id", "condition_id", "doc_format",
                    "generated_answer", "answer_match"):
            if not isinstance(row[key], str):
                raise ValueError(f"{where}: {key}가 문자열이 아닙니다 {row[key]!r}")
        if row["doc_format"] != expected_doc_format:
            raise ValueError(
                f"{where}: 문서 형식이 입력 파일과 다릅니다 "
                f"({row['doc_format']!r} != {expected_doc_format!r})"
            )
        if row["condition_id"] not in allowed_conditions:
            raise ValueError(f"{where}: 설정에 없는 실험 조건 {row['condition_id']!r}")
        if row["answer_match"] not in VALID_ANSWER_MATCHES:
            raise ValueError(f"{where}: 알 수 없는 판정 값 {row['answer_match']!r}")
        if not _is_binary(row["answer_correct"]):
            raise ValueError(f"{where}: answer_correct가 0/1이 아닙니다 {row['answer_correct']!r}")
        if not _is_binary(row["relation_complete"]):
            raise ValueError(
                f"{where}: relation_complete가 0/1이 아닙니다 {row['relation_complete']!r}"
            )

        question = questions_by_id.get(row["qid"])
        if question is None:
            raise ValueError(f"{where}: 분석 대상 질문이 아닌 qid {row['qid']!r}")
        if question["patient_id"] != row["patient_id"]:
            raise ValueError(f"{where}: 환자 ID 불일치 {row['qid']}")

        strict = int(row["answer_correct"])
        if strict != int(row["answer_match"] == "exact"):
            raise ValueError(f"{where}: 공식 정답 여부와 판정이 다릅니다 {row['qid']}")

        aux, rescued = auxiliary_match(
            row["generated_answer"], question, row["answer_match"],
        )

        rows.append({
            "experiment": experiment,
            "qid": row["qid"],
            "patient_id": row["patient_id"],
            "condition_id": row["condition_id"],
            "doc_format": row["doc_format"],
            "question_type": question["question_type"],
            "question": question["question"],
            "gold_answer": question["answer"],
            "generated_answer": row["generated_answer"],
            "answer_match": row["answer_match"],
            "strict_accuracy": strict,
            "auxiliary_accuracy": int(aux),
            "rescued": int(rescued),
            "relation_complete": int(row["relation_complete"]),
        })

    return rows


def validate_expected_rows(
    rows: list[dict[str, Any]],
    expected_qids: set[str],
    conditions: set[str],
    doc_formats: set[str],
    label: str,
) -> None:
    """결과 키(조건, 형식, 질문)가 기대 집합과 정확히 같은지 확인한다 (중복·누락·추가 불가)."""
    if not expected_qids:
        raise ValueError(f"{label}: 기대 질문이 없습니다.")

    keys = [(r["condition_id"], r["doc_format"], r["qid"]) for r in rows]
    counts = Counter(keys)
    duplicated = [k for k, n in counts.items() if n > 1]
    if duplicated:
        raise ValueError(f"{label}: 중복 결과 키 {duplicated[:5]}")

    expected = {
        (c, f, q) for c in conditions for f in doc_formats for q in expected_qids
    }
    actual = set(keys)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing:
        raise ValueError(f"{label}: 누락된 결과 키 {len(missing)}개 (예: {missing[:3]})")
    if unexpected:
        raise ValueError(
            f"{label}: 예상하지 않은 결과 키 {len(unexpected)}개 (예: {unexpected[:3]})"
        )


def validate_comparisons(comparisons: list[dict[str, str]]) -> list[tuple[str, str]]:
    """비교 설정 검증: 형식, 자기 자신 비교, 중복(순서를 바꾼 쌍 포함)을 막는다."""
    pairs = []
    seen = set()
    for comp in comparisons:
        if set(comp) != {"condition", "reference"}:
            raise ValueError(f"비교 설정 형식이 잘못되었습니다: {comp}")
        condition, reference = comp["condition"], comp["reference"]
        if not isinstance(condition, str) or not isinstance(reference, str):
            raise ValueError(f"비교 조건 ID는 문자열이어야 합니다: {comp}")
        if condition == reference:
            raise ValueError(f"같은 조건끼리 비교할 수 없습니다: {condition}")
        key = frozenset((condition, reference))
        if key in seen:
            raise ValueError(f"중복된 비교 쌍입니다: {condition} vs {reference}")
        seen.add(key)
        pairs.append((condition, reference))
    if not pairs:
        raise ValueError("비교 설정이 비어 있습니다.")
    return pairs


def validate_statistics_settings(n_resamples: Any, confidence_level: Any, seed: Any) -> None:
    """bootstrap 설정 타입·범위 검증 (bool은 숫자로 보지 않는다)."""
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples <= 0:
        raise ValueError(f"n_resamples는 양의 정수여야 합니다: {n_resamples!r}")
    if (isinstance(confidence_level, bool)
            or not isinstance(confidence_level, (int, float))
            or not 0 < confidence_level < 1):
        raise ValueError(f"confidence_level은 0과 1 사이 숫자여야 합니다: {confidence_level!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed는 음이 아닌 정수여야 합니다: {seed!r}")


def question_set_fingerprints(questions: list[dict[str, Any]]) -> tuple[str, str]:
    """질문 ID 목록 지문과 내용 지문 (canonical JSON이라 줄바꿈·키 순서와 무관)."""
    ordered = sorted(questions, key=lambda q: q["qid"])
    qids = "\n".join(q["qid"] for q in ordered)
    content = "\n".join(
        json.dumps(q, ensure_ascii=False, sort_keys=True) for q in ordered
    )
    return (
        hashlib.sha256(qids.encode("utf-8")).hexdigest(),
        hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


def validate_final_split_patients(test_patients: Any) -> None:
    """필터링 전 원본 split 파일의 test 환자 목록 검증 (수·중복·사전 확정 집합)."""
    if not isinstance(test_patients, list) or not all(isinstance(p, str) for p in test_patients):
        raise ValueError("split 파일의 test 환자 목록이 문자열 리스트가 아닙니다.")
    duplicated = sorted({p for p in test_patients if test_patients.count(p) > 1})
    if duplicated:
        raise ValueError(f"split 파일의 test 환자 ID가 중복됩니다: {duplicated[:5]}")
    if len(test_patients) != len(FINAL_TEST_PATIENTS):
        raise ValueError(
            f"split 파일의 test 환자 수가 {len(FINAL_TEST_PATIENTS)}명이 아닙니다: "
            f"{len(test_patients)}"
        )
    if set(test_patients) != FINAL_TEST_PATIENTS:
        raise ValueError(
            "split 파일의 test 환자 집합이 사전 확정 집합과 다릅니다: "
            f"{sorted(set(test_patients) ^ FINAL_TEST_PATIENTS)[:5]}"
        )


def validate_final_questions(split: str, questions: list[dict[str, Any]]) -> None:
    """최종 Test가 사전에 확정한 split·환자·질문 집합을 그대로 쓰는지 확인한다."""
    if split != FINAL_SPLIT:
        raise ValueError(f"최종 Test split은 {FINAL_SPLIT}이어야 합니다: {split!r}")
    patients = {q["patient_id"] for q in questions}
    if patients != FINAL_TEST_PATIENTS:
        raise ValueError(
            f"최종 Test 환자 집합이 사전 확정 집합과 다릅니다: {len(patients)}명 "
            f"(차이 {sorted(patients ^ FINAL_TEST_PATIENTS)[:5]})"
        )
    if len(questions) != FINAL_TEST_QUESTION_COUNT:
        raise ValueError(
            f"최종 Test 질문 수가 {FINAL_TEST_QUESTION_COUNT}개가 아닙니다: {len(questions)}"
        )
    qids_hash, content_hash = question_set_fingerprints(questions)
    if qids_hash != FINAL_TEST_QIDS_SHA256:
        raise ValueError("최종 Test 질문 ID 집합이 사전 확정 집합과 다릅니다.")
    if content_hash != FINAL_TEST_QUESTIONS_SHA256:
        raise ValueError("최종 Test 질문 내용이 사전 확정 내용과 다릅니다.")


def validate_final_settings(
    pairs: list[tuple[str, str]],
    conditions: set[str],
    doc_formats: set[str],
) -> None:
    """최종 Test가 사전에 합의한 조건·형식·비교 쌍을 그대로 쓰는지 확인한다."""
    if list(pairs) != list(FINAL_COMPARISONS):
        raise ValueError("최종 Test 비교 쌍이 사전에 합의한 10쌍과 다릅니다.")
    needed = {c for pair in FINAL_COMPARISONS for c in pair}
    if conditions != needed:
        raise ValueError(
            f"최종 Test 조건이 사전에 합의한 9조건과 다릅니다: {sorted(conditions ^ needed)}"
        )
    if doc_formats != set(FINAL_DOC_FORMATS):
        raise ValueError(f"최종 Test 문서 형식이 다릅니다: {sorted(doc_formats)}")


# ---------------------------------------------------------------------------
# 집계
# ---------------------------------------------------------------------------

def _scope_rows(rows: list[dict[str, Any]], scope: str) -> list[dict[str, Any]]:
    if scope == "combined":
        return rows
    return [r for r in rows if r["doc_format"] == scope]


def summarize_conditions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """범위(서술형/표형/통합)별·조건별 Strict, 보조 정확도, 관계 완전성."""
    summary = {}
    for scope in SCOPES:
        by_condition: dict[str, list] = defaultdict(list)
        for r in _scope_rows(rows, scope):
            by_condition[r["condition_id"]].append(r)

        summary[scope] = {
            condition: {
                "n": len(rs),
                "n_patients": len({r["patient_id"] for r in rs}),
                "strict_correct": sum(r["strict_accuracy"] for r in rs),
                "strict_accuracy": float(np.mean([r["strict_accuracy"] for r in rs])),
                "auxiliary_correct": sum(r["auxiliary_accuracy"] for r in rs),
                "auxiliary_accuracy": float(np.mean([r["auxiliary_accuracy"] for r in rs])),
                "rescued_count": sum(r["rescued"] for r in rs),
                "relation_complete": float(np.mean([r["relation_complete"] for r in rs])),
            }
            for condition, rs in sorted(by_condition.items())
        }
    return summary


def patient_totals(
    rows: list[dict[str, Any]],
    condition_id: str,
    metric: str,
) -> dict[str, tuple[float, int]]:
    """조건 하나의 환자별 (지표 합, 질문 수)."""
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        if r["condition_id"] != condition_id:
            continue
        sums[r["patient_id"]] += r[metric]
        counts[r["patient_id"]] += 1
    return {p: (sums[p], counts[p]) for p in sums}


def interpret_interval(lower: float, upper: float) -> str:
    """신뢰구간 해석. 0을 포함하면 차이를 확인하지 못한 것으로 본다."""
    if lower > 0:
        return SIGNIFICANT_HIGHER
    if upper < 0:
        return SIGNIFICANT_LOWER
    return NOT_SIGNIFICANT


def confidence_label(confidence_level: float) -> str:
    """신뢰수준 표기 (0.95 -> '95%')."""
    return f"{confidence_level * 100:g}%"


def paired_bootstrap(
    condition_totals: dict[str, tuple[float, int]],
    reference_totals: dict[str, tuple[float, int]],
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, Any]:
    """환자 단위 paired bootstrap으로 (condition - reference) 차이의 신뢰구간을 구한다."""
    validate_statistics_settings(n_resamples, confidence_level, seed)
    if set(condition_totals) != set(reference_totals):
        raise ValueError("두 조건의 환자 목록이 다릅니다.")
    if not condition_totals:
        raise ValueError("비교할 환자가 없습니다.")

    patients = sorted(condition_totals)
    a = np.array([condition_totals[p][0] for p in patients], dtype=float)
    b = np.array([reference_totals[p][0] for p in patients], dtype=float)
    counts = np.array([condition_totals[p][1] for p in patients], dtype=float)

    if not np.array_equal(
        counts,
        np.array([reference_totals[p][1] for p in patients], dtype=float),
    ):
        raise ValueError("두 조건의 환자별 질문 수가 다릅니다.")

    # 같은 seed로 같은 재표본을 만들어 모든 비교를 재현 가능하게 한다.
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(patients), size=(n_resamples, len(patients)))

    n = counts[idx].sum(axis=1)
    diffs = a[idx].sum(axis=1) / n - b[idx].sum(axis=1) / n

    alpha = (1 - confidence_level) / 2
    lower, upper = np.quantile(diffs, [alpha, 1 - alpha])
    total = counts.sum()

    return {
        "condition_value": float(a.sum() / total),
        "reference_value": float(b.sum() / total),
        "difference": float(a.sum() / total - b.sum() / total),
        "confidence_level": confidence_level,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "interpretation": interpret_interval(float(lower), float(upper)),
        "n_patients": len(patients),
        "n_questions": int(total),
    }


def run_comparisons(
    rows: list[dict[str, Any]],
    pairs: list[tuple[str, str]],
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """비교 쌍을 범위·지표별로 계산한다. 결과가 없는 조건이 들어간 비교는 건너뛴다.

    함수 계약: rows는 validate_expected_rows를 통과한 행이어야 한다.
    추가로, 비교하는 두 조건의 (환자, 형식, 질문) 집합이 범위마다 같은지 다시 확인한다.
    """
    available = {r["condition_id"] for r in rows}
    results, skipped = [], []

    for condition, reference in pairs:
        if condition not in available or reference not in available:
            skipped.append({"condition": condition, "reference": reference})
            continue

        for scope in SCOPES:
            scope_rows = _scope_rows(rows, scope)
            keys_c = {(r["patient_id"], r["doc_format"], r["qid"])
                      for r in scope_rows if r["condition_id"] == condition}
            keys_r = {(r["patient_id"], r["doc_format"], r["qid"])
                      for r in scope_rows if r["condition_id"] == reference}
            if keys_c != keys_r:
                raise ValueError(
                    f"{scope}: 두 조건의 질문 집합이 다릅니다 ({condition} vs {reference})"
                )

            for metric in METRICS:
                result = paired_bootstrap(
                    patient_totals(scope_rows, condition, metric),
                    patient_totals(scope_rows, reference, metric),
                    n_resamples,
                    confidence_level,
                    seed,
                )
                results.append({
                    "scope": scope,
                    "metric": metric,
                    "condition": condition,
                    "reference": reference,
                    **result,
                })

    return results, skipped


# ---------------------------------------------------------------------------
# 입출력
# ---------------------------------------------------------------------------

def read_jsonl_with_hash(path: Path) -> tuple[list[dict[str, Any]], str]:
    """같은 바이트로 파싱과 SHA256 계산을 함께 한다 (분석 중 파일 변경에도 재현 가능)."""
    data = path.read_bytes()
    # splitlines()는 U+2028 같은 문자에서도 줄을 나누므로 "\n" 기준으로만 나눈다.
    rows = [
        json.loads(line)
        for line in data.decode("utf-8").split("\n")
        if line.strip()
    ]
    return rows, hashlib.sha256(data).hexdigest()


def save_statistics(
    output_dir: Path,
    metadata: dict[str, Any],
    summary: dict[str, Any],
    comparisons: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> None:
    """결과를 새 폴더에 저장한다. 기존 결과는 덮어쓰지 않는다."""
    import tempfile

    if output_dir.exists():
        raise FileExistsError(f"기존 통계 분석 결과가 있습니다: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".statistics_", dir=output_dir.parent,
    ) as temp_dir:
        staging = Path(temp_dir) / output_dir.name
        staging.mkdir()

        for name, data in (
            ("metadata.json", metadata),
            ("summary.json", summary),
            ("comparisons.json", comparisons),
        ):
            with (staging / name).open("x", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)

        # 표로 보기 쉬운 CSV (엑셀에서 한글이 깨지지 않게 utf-8-sig)
        with (staging / "comparisons.csv").open(
            "x", encoding="utf-8-sig", newline="",
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(comparisons[0].keys()))
            writer.writeheader()
            writer.writerows(comparisons)

        # 보조 정규화로 구제된 답변은 사람이 직접 검토할 수 있게 따로 저장한다.
        with (staging / "rescued_rows.jsonl").open("x", encoding="utf-8") as f:
            for r in rows:
                if r["rescued"]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        staging.rename(output_dir)


def print_report(
    summary: dict[str, Any],
    comparisons: list[dict[str, Any]],
    confidence_level: float,
) -> None:
    """콘솔 요약 (%p 단위)."""
    label = confidence_label(confidence_level)
    for scope in SCOPES:
        print(f"\n=== {scope} ===")
        for condition, s in summary[scope].items():
            print(
                f"{condition:24s} n={s['n']:4d} "
                f"strict={s['strict_accuracy'] * 100:6.2f}% "
                f"aux={s['auxiliary_accuracy'] * 100:6.2f}% "
                f"(구제 {s['rescued_count']}) "
                f"relation={s['relation_complete'] * 100:6.2f}%"
            )
        for c in comparisons:
            if c["scope"] != scope:
                continue
            print(
                f"  [{c['metric']}] {c['condition']} - {c['reference']}: "
                f"{c['difference'] * 100:+.2f}%p "
                f"({label} CI {c['ci_lower'] * 100:+.2f} ~ {c['ci_upper'] * 100:+.2f}) "
                f"{c['interpretation']}"
            )


def main() -> None:
    import argparse

    from src.evaluation.run_evaluation import PROJECT_ROOT, filter_questions_by_split, load_config
    from src.evaluation.run_rag_comparison import get_output_dir

    parser = argparse.ArgumentParser(
        description="RAG 비교 실험 보조 정규화 지표 및 환자 단위 paired bootstrap",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(EXPERIMENT_KEYS),
        required=True,
        help="분석할 실험 (Test: final / Validation: base additional)",
    )
    args = parser.parse_args()

    if len(args.experiments) != len(set(args.experiments)):
        parser.error("같은 실험을 두 번 지정할 수 없습니다.")
    is_final = "final" in args.experiments
    if is_final and len(args.experiments) != 1:
        parser.error("final은 다른 실험과 함께 분석할 수 없습니다.")

    config = load_config()
    settings = config["rag_statistics"]
    seed = config["seed"]
    model = config["generation"]["model"]
    confidence_level = settings["confidence_level"]
    validate_statistics_settings(settings["n_resamples"], confidence_level, seed)
    pairs = validate_comparisons(settings["comparisons"])

    questions_path = PROJECT_ROOT / config["paths"]["questions"]
    all_questions, questions_hash = read_jsonl_with_hash(questions_path)
    index_questions(all_questions)  # 전체 질문 파일의 QID 유일성
    input_hashes = {config["paths"]["questions"]: questions_hash}

    rows: list[dict[str, Any]] = []
    splits = set()
    all_conditions: set[str] = set()
    all_formats: set[str] = set()

    for experiment in args.experiments:
        exp_settings = config[EXPERIMENT_KEYS[experiment]]
        exp_config = dict(config)
        exp_config["rag_comparison"] = exp_settings

        split = exp_settings["split"]
        splits.add(split)
        split_question_list = filter_questions_by_split(all_questions, split)
        split_questions = index_questions(split_question_list)
        if experiment == "final":
            # 필터링 전 원본 split 파일부터 확인한다 (질문 없는 환자 추가, 중복 ID 방지).
            if split != FINAL_SPLIT:
                raise ValueError(f"최종 Test split은 {FINAL_SPLIT}이어야 합니다: {split!r}")
            split_file = PROJECT_ROOT / config["paths"]["splits_dir"] / "patient_split.json"
            split_data = json.loads(split_file.read_bytes().decode("utf-8"))
            validate_final_split_patients(split_data.get(FINAL_SPLIT))
            validate_final_questions(split, split_question_list)
        configured_conditions = {c["id"] for c in exp_settings["conditions"]}
        doc_formats = set(exp_settings["doc_formats"])

        exp_rows = []
        for doc_format in exp_settings["doc_formats"]:
            path = (
                get_output_dir(exp_config, doc_format)
                / "evaluation"
                / "combined_results.jsonl"
            )
            if not path.is_file():
                raise FileNotFoundError(
                    f"공식 평가 결과가 없습니다: {path} "
                    "(먼저 run_rag_comparison --evaluate-only를 실행해야 합니다)"
                )
            raw, digest = read_jsonl_with_hash(path)
            input_hashes[Path(path).relative_to(PROJECT_ROOT).as_posix()] = digest
            exp_rows.extend(build_analysis_rows(
                raw, split_questions, doc_format, configured_conditions, experiment,
            ))

        if experiment == "final":
            # 최종 Test: 설정된 조건이 모두 있어야 한다.
            conditions = configured_conditions
        else:
            # Validation: 결과가 있는 조건만 분석한다 (부분 분석). 있는 조건은 완전해야 한다.
            conditions = {r["condition_id"] for r in exp_rows}
            if not conditions:
                raise ValueError(f"{experiment}: 분석할 평가 결과가 없습니다.")
        validate_expected_rows(
            exp_rows, set(split_questions), conditions, doc_formats, experiment,
        )
        all_conditions |= conditions
        all_formats |= doc_formats
        rows.extend(exp_rows)

    if len(splits) != 1:
        raise ValueError(f"서로 다른 split을 함께 분석할 수 없습니다: {sorted(splits)}")
    split = splits.pop()

    # 여러 실험을 합칠 때 조건 ID가 겹치면 안 된다 (같은 키가 두 번 들어감).
    validate_expected_rows(
        rows,
        set(index_questions(filter_questions_by_split(all_questions, split))),
        all_conditions,
        all_formats,
        "+".join(args.experiments),
    )
    if is_final:
        validate_final_settings(pairs, all_conditions, all_formats)
        expected_rows = (
            len(all_conditions) * len(FINAL_DOC_FORMATS) * FINAL_TEST_QUESTION_COUNT
        )
        if len(rows) != expected_rows:
            raise ValueError(f"최종 Test 결과 행 수가 다릅니다: {len(rows)} != {expected_rows}")

    summary = summarize_conditions(rows)
    comparisons, skipped = run_comparisons(
        rows, pairs, settings["n_resamples"], confidence_level, seed,
    )
    if not comparisons:
        raise ValueError("계산된 비교가 없습니다. 조건 ID를 확인하세요.")

    expected_count = len(pairs) * len(SCOPES) * len(METRICS)
    if is_final and (skipped or len(comparisons) != expected_count):
        raise ValueError(
            f"최종 Test 비교가 모두 계산되지 않았습니다: "
            f"{len(comparisons)}/{expected_count}, skipped={skipped}"
        )

    label = confidence_label(confidence_level)
    metadata = {
        "experiments": args.experiments,
        "split": split,
        "model": model,
        "seed": seed,
        "n_resamples": settings["n_resamples"],
        "confidence_level": confidence_level,
        "bootstrap_unit": "patient",
        "paired": True,
        "ci_method": "percentile",
        "difference": "condition - reference",
        "auxiliary_rule": (
            "하루 복용 횟수 질문(하루/1일 기준, 다른 기간 없음, 정답 N회/일)에서 공식 판정이 "
            "wrong이고 답변 전체가 기간이 생략된 긍정형 횟수 문장 하나이며 값이 정답과 같을 때만 "
            "인정. 다른 기간·부정·추정·부호·복수 횟수는 오답. Strict는 그대로 유지"
        ),
        "interpretation_rule": f"{label} 신뢰구간이 0을 포함하면 '{NOT_SIGNIFICANT}'",
        "comparisons": [{"condition": c, "reference": r} for c, r in pairs],
        "skipped_comparisons": skipped,
        "row_count": len(rows),
        "patient_count": len({r["patient_id"] for r in rows}),
        "question_count": len({r["qid"] for r in rows}),
        "comparison_count": len(comparisons),
        "input_file_hashes": input_hashes,
    }

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["experiment_results_dir"]
        / settings["output_subdir"]
        / split
        / model
        / "+".join(args.experiments)
    )

    save_statistics(output_dir, metadata, summary, comparisons, rows)
    print_report(summary, comparisons, confidence_level)
    print(
        f"\nRows: {len(rows)} / Patients: {metadata['patient_count']} / "
        f"Questions: {metadata['question_count']} / Comparisons: {len(comparisons)} / "
        f"Skipped: {len(skipped)}"
    )
    print(f"Output directory: {output_dir}")
    print("RAG STATISTICS COMPLETED")


if __name__ == "__main__":
    main()
