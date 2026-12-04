"""
RAG 비교 실험 통계 분석: 보조 정규화 지표 + 환자 단위 paired bootstrap.

공식 평가(run_rag_comparison --evaluate-only)가 저장한 evaluation/combined_results.jsonl을
읽기만 하고, 공식 평가 결과와 답변 원본은 바꾸지 않는다. 결과는 별도 폴더에 저장한다.

팀 합의 (2026-12-04, Test 평가 전에 고정)
1. 공식 Strict 지표(answer_correct)는 그대로 두고, 결론도 Strict 기준으로 낸다.
2. 보조 정규화 지표(auxiliary_accuracy): "하루" 복용 횟수를 묻는 질문에서만
   기간이 생략된 "n회/n번"을 정답 "n회/일"과 같은 것으로 인정한다.
   - 공식 채점이 이미 정답(exact)이면 그대로 정답.
   - 공식 채점이 오답(wrong)이고, 답변에 공식 채점이 찾은 횟수 표현이 하나도 없으며,
     기간이 생략된 횟수 표현이 모두 정답과 같은 값일 때만 정답으로 바꾼다.
   - 숫자가 다르거나, 주·개월·시간 같은 다른 기간이 있거나, "모름"으로 답한 경우는 그대로 오답.
   - 관계 서술 답변(contains)은 공식 기준 그대로 둔다.
   - 정규화는 normalize.py의 normalize_frequency_period_omitted만 쓴다 (CLAUDE.md 규칙).
3. 통계: 환자 단위 paired bootstrap (공통 seed, 10,000회, 95% 백분위 신뢰구간).
   - 같은 환자의 질문은 서로 독립이 아니므로 환자를 복원추출하고, 뽑힌 환자의 질문은 모두 포함한다.
   - 모든 조건이 같은 질문을 쓰므로 두 조건의 차이를 같은 재표본에서 계산한다 (paired).
   - 차이 = condition - reference. 신뢰구간이 0을 포함하면 "유의한 차이를 확인하지 못함"으로
     해석한다 (두 조건이 같다는 증명이 아님).
   - 범위: 서술형(narrative), 표형(table), 통합(combined: 두 형식의 답변을 환자별로 합침).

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
from collections import defaultdict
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

DOC_FORMATS = ("narrative", "table")
SCOPES = ("narrative", "table", "combined")
METRICS = ("strict_accuracy", "auxiliary_accuracy", "relation_complete")

NOT_SIGNIFICANT = "유의한 차이를 확인하지 못함"
SIGNIFICANT_HIGHER = "condition이 유의하게 높음"
SIGNIFICANT_LOWER = "condition이 유의하게 낮음"

# 기간이 생략된 횟수 표현 "찾기" 정규식 (정규화는 normalize.py가 한다).
# "1회 용량", "한 번에", "회당", "2번째"처럼 횟수가 아닌 표현은 제외한다.
_FREQ_NO_PERIOD_FIND = re.compile(
    r"(?<![\d./])(?:\d+|한|두|세|네) ?(?:회|번)"
    r"(?! ?(?:째|차|용량|분량|에|당))"
)
# 하루가 아닌 다른 기간이 답변에 있으면 보조 정규화를 적용하지 않는다.
_OTHER_PERIOD_FIND = re.compile(
    r"일주일|매주|주 ?\d|\d+ ?주|격일|이틀|개월|매월|한 ?달|\d+ ?시간|시간마다"
)
_DAILY_CANON = re.compile(r"\d+회/일")


# ---------------------------------------------------------------------------
# 보조 정규화 지표
# ---------------------------------------------------------------------------

def daily_frequency_gold(question: dict[str, Any]) -> str | None:
    """하루 복용 횟수를 묻는 질문이면 정규화된 정답("N회/일")을, 아니면 None을 돌려준다.

    조건: question_type == "frequency", 질문에 "하루"가 있음, 정답이 "N회/일" (필요시 제외).
    """
    if question["question_type"] != "frequency":
        return None
    if "하루" not in unicodedata.normalize("NFKC", question["question"]):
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
    if official_match == "exact":
        return True, False
    if official_match != "wrong":
        return False, False

    gold = daily_frequency_gold(question)
    if gold is None:
        return False, False

    text = unicodedata.normalize("NFKC", generated_answer)
    got = extract_answer_fields(text)

    # 공식 채점이 찾은 횟수 표현이 있으면(예: "하루 2번") 공식 판정을 그대로 따른다.
    if got["freq"] or got["status"] == UNKNOWN:
        return False, False
    if _OTHER_PERIOD_FIND.search(text):
        return False, False

    values = []
    for m in _FREQ_NO_PERIOD_FIND.finditer(text):
        try:
            values.append(normalize_frequency_period_omitted(m.group()))
        except ValueError:
            pass

    if values and set(values) == {gold}:
        return True, True
    return False, False


def build_analysis_rows(
    combined_rows: list[dict[str, Any]],
    questions_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """공식 평가 결과 행에 보조 정규화 결과를 붙여 분석용 행을 만든다."""
    required = (
        "qid", "patient_id", "condition_id", "doc_format",
        "generated_answer", "answer_match", "answer_correct",
        "relation_complete",
    )
    rows = []

    for i, row in enumerate(combined_rows):
        missing = [k for k in required if k not in row]
        if missing:
            raise ValueError(f"{i}번째 평가 결과에 필드가 없습니다: {missing}")

        question = questions_by_id.get(row["qid"])
        if question is None:
            raise ValueError(f"질문 파일에 없는 qid: {row['qid']}")
        if question["patient_id"] != row["patient_id"]:
            raise ValueError(f"환자 ID 불일치: {row['qid']}")
        if row["relation_complete"] is None:
            raise ValueError(f"관계 완전성 값이 없습니다: {row['qid']}")

        strict = int(row["answer_correct"])
        if strict != int(row["answer_match"] == "exact"):
            raise ValueError(f"공식 정답 여부와 판정이 다릅니다: {row['qid']}")

        aux, rescued = auxiliary_match(
            row["generated_answer"], question, row["answer_match"],
        )

        rows.append({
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
            "relation_complete": float(row["relation_complete"]),
        })

    return rows


def validate_analysis_rows(rows: list[dict[str, Any]]) -> None:
    """모든 조건·형식이 같은 질문 집합을 빠짐없이, 중복 없이 갖고 있는지 확인한다."""
    if not rows:
        raise ValueError("분석할 평가 결과가 없습니다.")

    seen = set()
    qids_by_group: dict[tuple, set] = defaultdict(set)

    for r in rows:
        key = (r["condition_id"], r["doc_format"], r["qid"])
        if key in seen:
            raise ValueError(f"중복 평가 결과: {key}")
        seen.add(key)
        qids_by_group[(r["condition_id"], r["doc_format"])].add(r["qid"])

    reference = None
    for group, qids in sorted(qids_by_group.items()):
        if reference is None:
            reference = qids
        elif qids != reference:
            raise ValueError(f"조건별 질문 집합이 다릅니다: {group}")

    conditions = {c for c, _ in qids_by_group}
    formats = {f for _, f in qids_by_group}
    for c in conditions:
        for f in formats:
            if (c, f) not in qids_by_group:
                raise ValueError(f"문서 형식별 결과가 없습니다: {c}, {f}")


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
                "strict_accuracy": float(np.mean([r["strict_accuracy"] for r in rs])),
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


def paired_bootstrap(
    condition_totals: dict[str, tuple[float, int]],
    reference_totals: dict[str, tuple[float, int]],
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, Any]:
    """환자 단위 paired bootstrap으로 (condition - reference) 차이의 신뢰구간을 구한다."""
    if n_resamples <= 0:
        raise ValueError("재표본 횟수는 양수여야 합니다.")
    if not 0 < confidence_level < 1:
        raise ValueError("신뢰수준은 0과 1 사이여야 합니다.")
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
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "interpretation": interpret_interval(float(lower), float(upper)),
        "n_patients": len(patients),
        "n_questions": int(total),
    }


def run_comparisons(
    rows: list[dict[str, Any]],
    comparisons: list[dict[str, str]],
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """설정된 비교 쌍을 범위·지표별로 계산한다. 결과가 없는 조건이 들어간 비교는 건너뛴다."""
    available = {r["condition_id"] for r in rows}
    results, skipped = [], []

    for comp in comparisons:
        condition, reference = comp["condition"], comp["reference"]
        if condition == reference:
            raise ValueError(f"같은 조건끼리 비교할 수 없습니다: {condition}")
        if condition not in available or reference not in available:
            skipped.append({"condition": condition, "reference": reference})
            continue

        for scope in SCOPES:
            scope_rows = _scope_rows(rows, scope)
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

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def print_report(summary: dict[str, Any], comparisons: list[dict[str, Any]]) -> None:
    """콘솔 요약 (%p 단위)."""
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
                f"(95% CI {c['ci_lower'] * 100:+.2f} ~ {c['ci_upper'] * 100:+.2f}) "
                f"{c['interpretation']}"
            )


def main() -> None:
    import argparse

    from src.evaluation.run_evaluation import PROJECT_ROOT, load_config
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

    config = load_config()
    settings = config["rag_statistics"]
    seed = config["seed"]
    model = config["generation"]["model"]

    combined_rows, input_hashes, splits = [], {}, set()

    for experiment in args.experiments:
        exp_config = dict(config)
        exp_config["rag_comparison"] = config[EXPERIMENT_KEYS[experiment]]
        splits.add(exp_config["rag_comparison"]["split"])

        for doc_format in exp_config["rag_comparison"]["doc_formats"]:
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
            combined_rows.extend(_read_jsonl(path))
            input_hashes[Path(path).relative_to(PROJECT_ROOT).as_posix()] = _file_hash(path)

    if len(splits) != 1:
        raise ValueError(f"서로 다른 split을 함께 분석할 수 없습니다: {sorted(splits)}")
    split = splits.pop()

    questions_path = PROJECT_ROOT / config["paths"]["questions"]
    questions_by_id = {q["qid"]: q for q in _read_jsonl(questions_path)}
    input_hashes[config["paths"]["questions"]] = _file_hash(questions_path)

    rows = build_analysis_rows(combined_rows, questions_by_id)
    validate_analysis_rows(rows)

    summary = summarize_conditions(rows)
    comparisons, skipped = run_comparisons(
        rows,
        settings["comparisons"],
        settings["n_resamples"],
        settings["confidence_level"],
        seed,
    )
    if not comparisons:
        raise ValueError("계산된 비교가 없습니다. 조건 ID를 확인하세요.")

    metadata = {
        "experiments": args.experiments,
        "split": split,
        "model": model,
        "seed": seed,
        "n_resamples": settings["n_resamples"],
        "confidence_level": settings["confidence_level"],
        "bootstrap_unit": "patient",
        "paired": True,
        "ci_method": "percentile",
        "difference": "condition - reference",
        "auxiliary_rule": (
            "하루 복용 횟수 질문(질문에 '하루', 정답 N회/일)에서만 기간이 생략된 "
            "n회/n번을 정답으로 인정. 숫자·기간이 다르면 오답, Strict는 그대로 유지"
        ),
        "interpretation_rule": "95% 신뢰구간이 0을 포함하면 '유의한 차이를 확인하지 못함'",
        "skipped_comparisons": skipped,
        "row_count": len(rows),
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
    print_report(summary, comparisons)
    print(f"\nOutput directory: {output_dir}")
    print("RAG STATISTICS COMPLETED")


if __name__ == "__main__":
    main()
