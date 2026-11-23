"""
공통 문장 분리(src/chunking/sentence_splitter.py)와 gold 문장 경계의 일치율 측정.

gold 문장 위치는 data/gold/record_spans.jsonl의 sentences(start, end)다.
정답 파일을 읽으므로 평가 코드(src/evaluation/)에 둔다 (CLAUDE.md 데이터 규칙).

지표 (형식별 서술형/표형, 분리 방법별로 따로 낸다):
    - 문장 일치 (span): 예측 문장 [start, end)가 gold 문장과 정확히 같은 비율 → precision / recall / F1
    - 경계 일치 (boundary): 문장 사이 경계 위치(두 번째 이후 문장의 start)가 gold와 같은 비율 → precision / recall / F1
    - 문서 완전 일치: 문서 안 모든 문장이 gold와 같은 문서 비율

실행 (저장소 최상위 폴더에서):
    python -m src.evaluation.evaluate_sentence_split               # rule, kiwi 둘 다
    python -m src.evaluation.evaluate_sentence_split --backend rule --show-errors 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.chunking.sentence_splitter import BACKENDS, split_sentence_spans

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _prf(tp: int, n_pred: int, n_gold: int) -> dict[str, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def compare_document(pred: list[tuple[int, int]], gold: list[tuple[int, int]]) -> dict[str, Any]:
    """문서 하나의 예측 문장 위치와 gold 문장 위치를 비교한 개수."""
    pred_set, gold_set = set(pred), set(gold)
    pred_b = {s for s, _ in sorted(pred)[1:]}
    gold_b = {s for s, _ in sorted(gold)[1:]}
    return {
        "span_tp": len(pred_set & gold_set), "span_pred": len(pred_set), "span_gold": len(gold_set),
        "boundary_tp": len(pred_b & gold_b), "boundary_pred": len(pred_b), "boundary_gold": len(gold_b),
        "exact": pred_set == gold_set,
        "missed_gold": sorted(gold_set - pred_set), "extra_pred": sorted(pred_set - gold_set),
    }


def evaluate(records: list[dict[str, Any]], record_spans: list[dict[str, Any]],
             backend: str) -> dict[str, Any]:
    """형식별 일치율 요약과 문서별 오류 목록."""
    spans_by_doc = {d["document_id"]: d for d in record_spans}
    per_format: dict[str, dict[str, int]] = {}
    errors: list[dict[str, Any]] = []
    for rec in records:
        gold = [(s["start"], s["end"]) for s in spans_by_doc[rec["document_id"]]["sentences"]]
        pred = split_sentence_spans(rec["text"], backend=backend)
        c = compare_document(pred, gold)
        agg = per_format.setdefault(rec["format"], {k: 0 for k in (
            "docs", "exact_docs", "span_tp", "span_pred", "span_gold",
            "boundary_tp", "boundary_pred", "boundary_gold")})
        agg["docs"] += 1
        agg["exact_docs"] += int(c["exact"])
        for k in ("span_tp", "span_pred", "span_gold", "boundary_tp", "boundary_pred", "boundary_gold"):
            agg[k] += c[k]
        if not c["exact"]:
            text = rec["text"]
            errors.append({
                "document_id": rec["document_id"],
                "missed_gold": [text[s:e] for s, e in c["missed_gold"]],
                "extra_pred": [text[s:e] for s, e in c["extra_pred"]],
            })

    summary = {}
    for fmt, a in sorted(per_format.items()):
        summary[fmt] = {
            "docs": a["docs"],
            "exact_doc_ratio": a["exact_docs"] / a["docs"],
            "gold_sentences": a["span_gold"],
            "pred_sentences": a["span_pred"],
            "span": _prf(a["span_tp"], a["span_pred"], a["span_gold"]),
            "boundary": _prf(a["boundary_tp"], a["boundary_pred"], a["boundary_gold"]),
        }
    return {"backend": backend, "by_format": summary, "errors": errors}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description="문장 분리 gold 일치율 측정")
    parser.add_argument("--backend", choices=BACKENDS, default=None, help="생략하면 전부")
    parser.add_argument("--show-errors", type=int, default=3, help="출력할 불일치 문서 수")
    args = parser.parse_args()

    with open(PROJECT_ROOT / "configs" / "default.yaml", encoding="utf-8") as f:
        paths = yaml.safe_load(f)["paths"]
    records = _read_jsonl(PROJECT_ROOT / paths["records"])
    record_spans = _read_jsonl(PROJECT_ROOT / paths["record_spans"])

    for backend in ([args.backend] if args.backend else BACKENDS):
        result = evaluate(records, record_spans, backend)
        print(f"===== {backend} =====")
        print(json.dumps(result["by_format"], ensure_ascii=False, indent=2))
        print(f"불일치 문서 {len(result['errors'])}개")
        for err in result["errors"][:args.show_errors]:
            print(json.dumps(err, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
