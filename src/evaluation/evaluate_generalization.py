"""
일반화 평가: test 환자 30명의 기존 문서와 일반화 문서(render_generalization.py)를 R0·A0로 청킹해서 비교한다.

정답 위치 파일(record_spans, generalization_record_spans)을 읽으므로 평가 코드(src/evaluation/)에 둔다.
지표는 evaluate_chunk_boundaries.py의 boundary_scores(경계 F1, ambiguous 제외)·rx_scores(처방 보존율·순도)를 그대로 쓰고,
청크 수·평균 토큰 수를 더한다. 문장 쌍·라벨은 make_boundary_labels.build_all_samples(공통 문장 분리)로 만든다.

저장 전 입력 검증 (하나라도 틀리면 ValueError, 결과 파일을 하나도 쓰지 않음):
    - 환자·문서 구성: split의 test 환자가 전부 있고 환자마다 서술형·표형 문서가 하나씩 (두 세트 모두)
    - 원문과 gold 대응: 문서마다 gold가 있고, span·date_spans·sentences 오프셋이 원문 범위 안이며 앞뒤 공백 없이
      원문과 맞는지. 처방 span 원문에 그 처방의 약 이름이, 날짜 span에 그 방문 날짜(normalize_date)가 있는지
      (gold 처방 이력 data/gold/patients.jsonl은 이 확인에만 읽는다)
    - 청커 출력: 빈 목록이 아니고, 평가하는 모든 문장 시작점이 어떤 청크 안에 있는지

출력 (paths.results_dir/generalization/, Git 무시):
    metrics.json             세트·방법별 지표
    ambiguous_pairs.jsonl    ambiguous 경계마다 R0·A0가 나눴는지
    a0_errors.jsonl          A0가 틀린 경계 (ambiguous 제외) + 앞뒤 문장

실행 (저장소 최상위 폴더에서, 먼저 python -m src.preprocess.render_generalization):
    python -m src.evaluation.evaluate_generalization
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.chunking import learned_chunker, simple_rule_chunker
from src.evaluation.evaluate_chunk_boundaries import _chunk_index, boundary_scores, rx_scores
from src.preprocess.make_boundary_labels import LABEL_AMBIGUOUS, LABEL_BOUNDARY, build_all_samples
from src.preprocess.normalize import normalize_date
from src.preprocess.split_dataset import load_splits

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHODS = ("simple_rule", "learned_a0")
FORMATS = ("narrative", "table")
SETS = {"original": ("records", "record_spans"), "generalization": ("generalization_records", "generalization_record_spans")}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _chunk(method: str, records: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    if method == "simple_rule":
        return simple_rule_chunker.chunk_all_documents(records, config["chunking"]["sentence_splitter"])
    return learned_chunker.chunk_all_documents(records, method, config)


def _is_split(sample: dict[str, Any], chunks: list[dict[str, Any]]) -> bool:
    """두 문장이 서로 다른 청크에 들어갔는지 (evaluate_chunk_boundaries와 같은 기준: 각 문장 시작 위치)."""
    return _chunk_index(chunks, sample["span_1"][0]) != _chunk_index(chunks, sample["span_2"][0])


def _date_or_none(text: str) -> str | None:
    try:
        return normalize_date(text)
    except ValueError:
        return None


def validate_inputs(records: list[dict[str, Any]], record_spans: list[dict[str, Any]], test_ids: set[str],
                    patients: list[dict[str, Any]]) -> list[str]:
    """환자·문서 구성과 원문-gold 대응 검사. 틀린 내용 목록을 돌려준다 (빈 목록 = 통과)."""
    errors = []
    formats: dict[str, list[str]] = defaultdict(list)
    for r in records:
        formats[r["patient_id"]].append(r["format"])
    for pid in sorted(test_ids):
        if not formats.get(pid):
            errors.append(f"{pid}: 환자 문서 없음")
        elif sorted(formats[pid]) != sorted(FORMATS):
            errors.append(f"{pid}: 문서 구성 {sorted(formats[pid])} (서술형·표형 하나씩이어야 함)")

    rx_drug = {rx["rx_id"]: rx["drug"] for p in patients for v in p["visits"] for rx in v["prescriptions"]}
    visit_date = {v["visit_id"]: v["date"] for p in patients for v in p["visits"]}
    gold = {d["document_id"]: d for d in record_spans}
    for r in records:
        did, text = r["document_id"], r["text"]
        d = gold.get(did)
        if d is None:
            errors.append(f"{did}: gold 없음")
            continue
        if (d["patient_id"], d["format"]) != (r["patient_id"], r["format"]):
            errors.append(f"{did}: gold의 환자·형식이 원문과 다름")
        for key in ("spans", "date_spans", "sentences"):
            for x in d[key]:
                piece = text[x["start"]:x["end"]]
                if not (0 <= x["start"] < x["end"] <= len(text)) or piece != piece.strip():
                    errors.append(f"{did}: {key} 오프셋 ({x['start']}, {x['end']})이 원문과 안 맞음")
        bodies: dict[str, str] = defaultdict(str)
        for x in d["spans"]:
            bodies[x["rx_id"]] += text[x["start"]:x["end"]] + "\n"
        errors += [f"{did}: {rid} span 원문에 약 이름 {rx_drug.get(rid)!r} 없음"
                   for rid, body in bodies.items() if rx_drug.get(rid) is None or rx_drug[rid] not in body]
        errors += [f"{did}: {x['visit_id']} 날짜 span이 방문 날짜와 다름"
                   for x in d["date_spans"] if _date_or_none(text[x["start"]:x["end"]]) != visit_date.get(x["visit_id"])]
    return errors


def validate_chunks(by_doc: dict[str, list[dict[str, Any]]], samples: list[dict[str, Any]]) -> list[str]:
    """청커 출력 검사: 비어 있지 않고, 평가에 쓰는 모든 문장 시작점이 어떤 청크 안에 있는지."""
    if not any(by_doc.values()):
        return ["청커 출력이 비어 있음"]
    errors = []
    for s in samples:
        for key in ("span_1", "span_2"):
            if _chunk_index(by_doc.get(s["document_id"], []), s[key][0]) is None:
                errors.append(f"{s['document_id']}: 문장 시작점 {s[key][0]}이 어떤 청크에도 없음")
    return list(dict.fromkeys(errors))


def _raise_if(errors: list[str], where: str) -> None:
    if errors:
        raise ValueError(f"[{where}] 입력 검증 실패 {len(errors)}건 (결과 저장 안 함): " + " / ".join(errors[:5]))


def _size_stats(chunks: list[dict[str, Any]], fmt_of: dict[str, str]) -> dict[str, Any]:
    out = {}
    for fmt in ("narrative", "table"):
        tokens = [c["token_count"] for c in chunks if fmt_of[c["document_id"]] == fmt]
        out[fmt] = {"n_chunks": len(tokens), "mean_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0}
    return out


def main() -> None:
    config = learned_chunker.load_config()
    paths = config["paths"]
    test_ids = set(load_splits(str(PROJECT_ROOT / paths["splits_dir"]))["test"])
    patients = [p for p in _read_jsonl(PROJECT_ROOT / paths["patients"]) if p["patient_id"] in test_ids]

    # 두 세트의 입력을 먼저 모두 검사한다 (청킹 전에 실패)
    loaded = {}
    for set_name, (rec_key, span_key) in SETS.items():
        rec_path, span_path = PROJECT_ROOT / paths[rec_key], PROJECT_ROOT / paths[span_key]
        records = [r for r in _read_jsonl(rec_path) if r["patient_id"] in test_ids]
        record_spans = [d for d in _read_jsonl(span_path) if d["patient_id"] in test_ids]
        _raise_if(validate_inputs(records, record_spans, test_ids, patients), set_name)
        samples = [s for s in build_all_samples(rec_path, span_path, config["chunking"]["sentence_splitter"])
                   if s["patient_id"] in test_ids]
        loaded[set_name] = (records, record_spans, samples)

    metrics: dict[str, Any] = {}
    ambiguous_rows, error_rows = [], []
    for set_name, (records, record_spans, samples) in loaded.items():
        fmt_of = {r["document_id"]: r["format"] for r in records}
        print(f"[{set_name}] 문서 {len(records)}개, 문장 쌍 {len(samples)}개")

        for method in METHODS:
            chunks = _chunk(method, records, config)
            by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in chunks:
                by_doc[c["document_id"]].append(c)
            for lst in by_doc.values():
                lst.sort(key=lambda c: c["start"])
            _raise_if(validate_chunks(by_doc, samples), f"{set_name}/{method}")
            rx = rx_scores(record_spans, by_doc)
            for agg in rx.values():
                agg["broken_rx_ids"] = agg["broken_rx_ids"][:20]
            metrics[f"{set_name}/{method}"] = {
                "boundary": boundary_scores(samples, by_doc), "rx": rx, "size": _size_stats(chunks, fmt_of)}

            for s in samples:
                split = _is_split(s, by_doc[s["document_id"]])
                if s["label"] == LABEL_AMBIGUOUS:
                    ambiguous_rows.append({"set": set_name, "method": method, "sample_id": s["sample_id"],
                                           "rule": s["rule"], "split": split,
                                           "sentence_1": s["sentence_1"], "sentence_2": s["sentence_2"]})
                elif method == "learned_a0" and split != (s["label"] == LABEL_BOUNDARY):
                    error_rows.append({"set": set_name, "sample_id": s["sample_id"], "format": s["format"],
                                       "rule": s["rule"], "gold": s["label"], "pred_split": split,
                                       "sentence_1": s["sentence_1"], "sentence_2": s["sentence_2"]})

    out_dir = PROJECT_ROOT / paths["results_dir"] / "generalization"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, rows in (("ambiguous_pairs.jsonl", ambiguous_rows), ("a0_errors.jsonl", error_rows)):
        with open(out_dir / name, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"저장: {out_dir} (ambiguous {len(ambiguous_rows)}줄, A0 오류 {len(error_rows)}개)")


if __name__ == "__main__":
    main()
