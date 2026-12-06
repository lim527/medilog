"""
R1(날짜 포함 규칙) 보수적 규칙 제거 비교: 규칙 4·5를 끄면 날짜 연결이 어떻게 바뀌는지 잰다.

배경 (PR #24 리뷰, 2026-12-06):
    docs/project_context.md·보고서에 쓴 "규칙 4 없이 맞음 31.1% / 틀림 39.6% / 없음 29.3%"를
    다시 낼 수 있게 실행 코드와 결과 파일을 남긴다.

비교 조건 (src/chunking/date_rule_chunker.py의 규칙 번호):
    - current        : 현재 R1 그대로 (규칙 4·5 사용)
    - no_rule4       : 규칙 4만 끔 — 날짜 문장이 아닌 문장에 날짜가 있어도 이전 방문 날짜를 계속 붙인다
    - no_rule5       : 규칙 5만 끔 — 날짜로 시작하는 과거 진료 참조 문장도 방문 날짜로 쓴다
    - no_rule4_rule5 : 둘 다 끔
    규칙을 끄는 방법: 이 스크립트 안에서만 해당 판정 함수(has_unrecognized_date, is_past_reference)를
    "항상 False"로 바꿔 R1을 다시 돌린다 (unittest.mock.patch). 청킹 코드와 최종 실험 조건은 바꾸지 않는다.

대상: test 환자의 기존 문서(original)와 일반화 문서(generalization). split은 data/splits/ 공통 파일.
지표: evaluate_generalization.date_link_scores (첫 span 기준 date_link, 전체 근거 span 기준 date_link_all_spans).

정답 위치 파일(record_spans)을 읽으므로 평가 코드(src/evaluation/)에 둔다. 청킹 입력은 records의 text뿐이다.

출력: {paths.generalization_results_dir}/date_rule_ablation.json (Git 추적, 보고서 재현성 자료)

실행 (저장소 최상위 폴더에서):
    python -m src.evaluation.date_rule_ablation
"""

from __future__ import annotations

import json
from collections import defaultdict
from contextlib import ExitStack
from typing import Any
from unittest import mock

from src.chunking import date_rule_chunker, learned_chunker
from src.evaluation.evaluate_generalization import FORMATS, PROJECT_ROOT, SETS, _read_jsonl, date_link_scores
from src.preprocess.split_dataset import load_splits

# 조건 이름 → 끌 규칙의 판정 함수 이름 (date_rule_chunker 안의 함수)
RULE_FUNCTIONS = {"rule4": "has_unrecognized_date", "rule5": "is_past_reference"}
VARIANTS = {
    "current": (),
    "no_rule4": ("rule4",),
    "no_rule5": ("rule5",),
    "no_rule4_rule5": ("rule4", "rule5"),
}


def chunk_with_rules_off(records: list[dict[str, Any]], rules_off: tuple[str, ...],
                         splitter_backend: str) -> list[dict[str, Any]]:
    """지정한 규칙의 판정 함수를 항상 False로 바꾼 상태에서 R1 청킹을 돌린다 (끝나면 원래대로)."""
    with ExitStack() as stack:
        for rule in rules_off:
            stack.enter_context(mock.patch.object(date_rule_chunker, RULE_FUNCTIONS[rule], lambda *a, **k: False))
        return date_rule_chunker.chunk_all_documents(records, splitter_backend)


def _summary(scores: dict[str, Any]) -> dict[str, Any]:
    """형식별 개수·비율만 남긴다 (rx id 목록은 빼고 결과 파일을 작게 유지)."""
    keys = ("rx_total", "correct", "wrong", "missing", "correct_ratio", "wrong_ratio", "missing_ratio")
    return {fmt: {k: scores[fmt][k] for k in keys} for fmt in FORMATS if fmt in scores}


def run(config: dict[str, Any]) -> dict[str, Any]:
    """세트 × 조건별 R1 날짜 연결 결과."""
    paths = config["paths"]
    backend = config["chunking"]["sentence_splitter"]
    test_ids = set(load_splits(str(PROJECT_ROOT / paths["splits_dir"]))["test"])

    results: dict[str, Any] = {}
    for set_name, (rec_key, span_key) in SETS.items():
        records = [r for r in _read_jsonl(PROJECT_ROOT / paths[rec_key]) if r["patient_id"] in test_ids]
        record_spans = [d for d in _read_jsonl(PROJECT_ROOT / paths[span_key]) if d["patient_id"] in test_ids]
        if not records or not record_spans:
            raise ValueError(f"[{set_name}] test 환자의 문서 또는 정답 위치가 없습니다.")
        for variant, rules_off in VARIANTS.items():
            by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in chunk_with_rules_off(records, rules_off, backend):
                by_doc[c["document_id"]].append(c)
            for lst in by_doc.values():
                lst.sort(key=lambda c: c["start"])
            results[f"{set_name}/{variant}"] = {
                "rules_off": list(rules_off),
                "date_link": _summary(date_link_scores(record_spans, by_doc)),
                "date_link_all_spans": _summary(date_link_scores(record_spans, by_doc, all_spans=True)),
            }
    return results


def main() -> None:
    config = learned_chunker.load_config()
    results = run(config)

    out_dir = PROJECT_ROOT / config["paths"]["generalization_results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "date_rule_ablation.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out_path}")
    for key, r in results.items():
        for fmt in FORMATS:
            d = r["date_link"][fmt]
            print(f"{key:36s} {fmt:9s} 맞음 {d['correct_ratio']:.3f} 틀림 {d['wrong_ratio']:.3f} 없음 {d['missing_ratio']:.3f}")


if __name__ == "__main__":
    main()
