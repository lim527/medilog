"""
청크 경계 평가: 청킹 결과가 gold 처방 경계를 얼마나 잘 지키는지 잰다 (R0·A안 공용).

정답 파일(data/gold/record_spans.jsonl)을 읽으므로 평가 코드(src/evaluation/)에 둔다.

지표 (형식별):
    1. Boundary P/R/F1: 경계 라벨(make_boundary_labels, ambiguous 제외)과 청크 경계 비교
       - 예측 경계 = 인접 두 문장이 서로 다른 청크에 들어감
       - all: 전체 문장 쌍 / rx_only(머리말 제외): 경계 라벨 규칙 2(rule == non_rx_sentence, 같은 방문 안에서
         날짜·진단·표형 "처방:" 줄처럼 처방이 없는 문장이 걸린 쌍)만 뺀 쌍. 방문이 바뀌는 쌍(규칙 1)은 남는다
    2. 처방 보존율 (rx_intact): gold 처방 하나의 근거 span이 모두 한 청크 안에 들어간 비율
    3. 처방 청크 순도 (single_rx_chunk): 처방이 들어 있는 청크 중 처방이 정확히 1개인 청크 비율
       (다중 처방 문장 때문에 1보다 작아질 수 있다)

실행 (저장소 최상위 폴더에서):
    python -m src.evaluation.evaluate_chunk_boundaries --method simple_rule
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.preprocess.make_boundary_labels import (
    LABEL_AMBIGUOUS, LABEL_BOUNDARY, RULE_NON_RX, build_all_samples,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def _chunk_index(chunks: list[dict[str, Any]], pos: int) -> int | None:
    """문자 위치 pos가 들어 있는 청크 번호 (없으면 None)."""
    for i, c in enumerate(chunks):
        if c["start"] <= pos < c["end"]:
            return i
    return None


def boundary_scores(samples: list[dict[str, Any]], chunks_by_doc: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """경계 라벨 샘플과 청크 경계 비교 (ambiguous 샘플은 제외하고 개수만 센다)."""
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    n_ambiguous: dict[str, int] = defaultdict(int)
    for s in samples:
        fmt = s["format"]
        if s["label"] == LABEL_AMBIGUOUS:
            n_ambiguous[fmt] += 1
            continue
        chunks = chunks_by_doc.get(s["document_id"], [])
        pred = _chunk_index(chunks, s["span_1"][0]) != _chunk_index(chunks, s["span_2"][0])
        gold = s["label"] == LABEL_BOUNDARY
        key = "tp" if pred and gold else "fp" if pred else "fn" if gold else "tn"
        counts[(fmt, "all")][key] += 1
        if s["rule"] != RULE_NON_RX:
            counts[(fmt, "rx_only")][key] += 1

    out: dict[str, Any] = {}
    for (fmt, scope), c in sorted(counts.items()):
        out.setdefault(fmt, {"ambiguous_excluded": n_ambiguous[fmt]})[scope] = _prf(c["tp"], c["fp"], c["fn"])
    return out


def rx_scores(record_spans: list[dict[str, Any]], chunks_by_doc: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """처방 보존율과 처방 청크 순도."""
    out: dict[str, Any] = {}
    for doc in record_spans:
        fmt = doc["format"]
        chunks = chunks_by_doc.get(doc["document_id"], [])
        agg = out.setdefault(fmt, {"rx_total": 0, "rx_intact": 0, "rx_chunks": 0, "single_rx_chunks": 0,
                                   "broken_rx_ids": []})
        spans_by_rx: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for sp in doc["spans"]:
            spans_by_rx[sp["rx_id"]].append((sp["start"], sp["end"]))
        rx_per_chunk: dict[int, set[str]] = defaultdict(set)
        for rx_id, spans in spans_by_rx.items():
            agg["rx_total"] += 1
            holders = {i for i, c in enumerate(chunks) for s, e in spans if c["start"] < e and s < c["end"]}
            for i in holders:
                rx_per_chunk[i].add(rx_id)
            inside = len(holders) == 1 and all(
                chunks[next(iter(holders))]["start"] <= s and e <= chunks[next(iter(holders))]["end"] for s, e in spans)
            if inside:
                agg["rx_intact"] += 1
            else:
                agg["broken_rx_ids"].append(rx_id)
        agg["rx_chunks"] += len(rx_per_chunk)
        agg["single_rx_chunks"] += sum(len(v) == 1 for v in rx_per_chunk.values())

    for agg in out.values():
        agg["rx_intact_ratio"] = agg["rx_intact"] / agg["rx_total"] if agg["rx_total"] else 0.0
        agg["single_rx_chunk_ratio"] = agg["single_rx_chunks"] / agg["rx_chunks"] if agg["rx_chunks"] else 0.0
    return out


def evaluate_chunks(chunks: list[dict[str, Any]], records_path: Path, record_spans_path: Path) -> dict[str, Any]:
    """청크 목록 하나를 평가한다."""
    chunks_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in chunks:
        chunks_by_doc[c["document_id"]].append(c)
    for lst in chunks_by_doc.values():
        lst.sort(key=lambda c: c["start"])

    samples = build_all_samples(records_path, record_spans_path)
    with open(record_spans_path, encoding="utf-8") as f:
        record_spans = [json.loads(line) for line in f if line.strip()]
    return {"boundary": boundary_scores(samples, chunks_by_doc), "rx": rx_scores(record_spans, chunks_by_doc)}


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description="청크 경계 평가 (Boundary F1, 처방 보존율)")
    parser.add_argument("--method", choices=["simple_rule"], default="simple_rule")
    parser.add_argument("--show-broken", type=int, default=5, help="출력할 깨진 처방 수 (형식별)")
    args = parser.parse_args()

    with open(PROJECT_ROOT / "configs" / "default.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    paths = config["paths"]
    with open(PROJECT_ROOT / paths["records"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    if args.method == "simple_rule":
        from src.chunking.simple_rule_chunker import chunk_all_documents

        backend = config.get("chunking", {}).get("sentence_splitter", "rule")
        chunks = chunk_all_documents(records, backend)

    result = evaluate_chunks(chunks, PROJECT_ROOT / paths["records"], PROJECT_ROOT / paths["record_spans"])
    for fmt, agg in result["rx"].items():
        broken = agg.pop("broken_rx_ids")
        agg["broken_examples"] = broken[:args.show_broken]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
