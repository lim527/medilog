"""
일반화 평가: test 환자 30명의 기존 문서와 일반화 문서(render_generalization.py)를 청킹해서 비교한다.

평가 방법 (2026-12-05): 최종 Test 비교 조건(configs/default.yaml rag_comparison_final)의 청킹 방법 전체
    (Fixed256, R0, A0, R1 날짜 포함 규칙. Full-document는 청킹이 없어 제외, A3 = A0라 learned_a0 하나).
    "original" 세트 결과가 Test 경계 F1이고, "generalization" 세트 결과가 새 표현에서의 일반화 성능이다.
    R1(simple_rule_date)은 start/end가 R0와 같아 경계 F1·처방 보존율도 R0와 같다 (청크를 나누는 방식은 같음).
    그래서 R1에는 날짜 연결 정확도를 따로 잰다: 처방 청크에 붙인 날짜 문장이 gold 방문 날짜(date_spans)를
    포함하는지 → 맞음 / 틀림(다른 방문 날짜) / 없음(붙이지 않음). 두 가지 기준으로 잰다 (PR 리뷰, 2026-12-06).
      - date_link: 처방의 첫 span이 든 청크 하나만 본다 (경계 평가와 같은 기준)
      - date_link_all_spans: 처방 근거 span이 걸친 청크 전부를 본다. 처방이 여러 청크로 나뉘었을 때
        뒤쪽 청크의 날짜 누락·오연결까지 잡는다 (하나라도 틀림 → 틀림, 틀림 없이 하나라도 없음 → 없음).
        span 일부라도 어떤 청크에도 덮이지 않으면 그 부분은 날짜가 없는 것으로 보고 없음으로 센다

정답 위치 파일(record_spans, generalization_record_spans)을 읽으므로 평가 코드(src/evaluation/)에 둔다.
지표는 evaluate_chunk_boundaries.py의 boundary_scores(경계 F1, ambiguous 제외)·rx_scores(처방 보존율·순도)를 그대로 쓰고,
청크 수·평균 토큰 수를 더한다. 문장 쌍·라벨은 make_boundary_labels.build_all_samples(공통 문장 분리)로 만든다.

저장 전 입력 검증 (하나라도 틀리면 ValueError, 결과 파일을 하나도 쓰지 않음):
    - 환자·문서 구성: split의 test 환자가 전부 있고 환자마다 서술형·표형 문서가 하나씩 (두 세트 모두)
    - 문서 ID: 원문·gold 각각 document_id 중복이 없고, 원문과 gold 문서가 일대일로 대응하는지
    - 처방·방문 ID: gold span의 (rx_id, visit_id)가 환자 처방 이력의 처방·방문과 맞는지,
      date_spans의 visit_id가 그 환자의 방문인지
    - 원문과 gold 대응: 문서마다 gold가 있고, span·date_spans·sentences 오프셋이 원문 범위 안이며 앞뒤 공백 없이
      원문과 맞는지. 환자의 모든 처방에 span이 있고 그 원문에 약 이름이 있는지, 모든 방문에 날짜 span이 정확히
      하나 있고 그 방문 날짜(normalize_date)를 가리키는지, 환자에 없는 처방의 span이 없는지
      (gold 처방 이력 data/gold/patients.jsonl은 이 확인에만 읽는다. 빠진 처방이 있으면 보존율 분모가 줄어든다)
    - 청커 출력: 빈 목록이 아니고, 평가하는 모든 문장 시작점이 어떤 청크 안에 있는지

출력 (paths.generalization_results_dir):
    metrics.json             세트·방법별 지표 (Git 추적, docs/project_context.md 표의 근거, R1은 date_link 포함)
    ambiguous_pairs.jsonl    ambiguous 경계마다 R0·A0가 나눴는지 (Git 무시)
    a0_errors.jsonl          A0가 틀린 경계 (ambiguous 제외) + 앞뒤 문장 (Git 무시)

실행 (저장소 최상위 폴더에서, 먼저 python -m src.preprocess.render_generalization):
    python -m src.evaluation.evaluate_generalization
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.chunking import learned_chunker
from src.chunking.registry import get_chunker
from src.evaluation.evaluate_chunk_boundaries import _chunk_index, boundary_scores, rx_scores
from src.preprocess.make_boundary_labels import LABEL_AMBIGUOUS, LABEL_BOUNDARY, build_all_samples
from src.preprocess.split_dataset import load_splits
from src.preprocess.validate_records import date_or_none

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FULL_DOCUMENT = "full_document"
FORMATS = ("narrative", "table")
SETS = {"original": ("records", "record_spans"), "generalization": ("generalization_records", "generalization_record_spans")}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluation_methods(config: dict[str, Any]) -> list[str]:
    """최종 Test 비교 조건에 나오는 청킹 방법 (설정 순서, 중복·Full-document 제외)."""
    methods = [c["method"] for c in config["rag_comparison_final"]["conditions"] if c["method"] != FULL_DOCUMENT]
    return list(dict.fromkeys(methods))


def _chunk(method: str, records: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    return get_chunker(method, config)(records)


def _link_status(chunk: dict[str, Any], gold: tuple[int, int] | None) -> str:
    """청크 하나에 붙은 날짜 문장(metadata.date_span)이 gold 방문 날짜 span을 포함하는지."""
    attached = (chunk.get("metadata") or {}).get("date_span")
    if not attached:
        return "missing"
    if gold is not None and attached[0] <= gold[0] and gold[1] <= attached[1]:
        return "correct"
    return "wrong"


def _covered(span: dict[str, Any], chunks: list[dict[str, Any]]) -> bool:
    """span [start, end) 전체가 청크 구간들의 합집합으로 빈틈없이 덮이는지."""
    pos = span["start"]
    for c in sorted(chunks, key=lambda c: c["start"]):
        if c["start"] > pos:
            break
        pos = max(pos, c["end"])
        if pos >= span["end"]:
            return True
    return pos >= span["end"]


def date_link_scores(record_spans: list[dict[str, Any]], chunks_by_doc: dict[str, list[dict[str, Any]]],
                     all_spans: bool = False) -> dict[str, Any]:
    """처방마다 그 처방이 든 청크에 붙은 날짜 문장이 gold 방문 날짜를 가리키는지.

    all_spans=False (date_link): 처방의 첫 span 시작 위치가 든 청크 하나만 본다 (경계 평가와 같은 기준).
    all_spans=True (date_link_all_spans): 처방의 모든 span과 겹치는 청크를 전부 본다.
        우선순위: 하나라도 틀림 → 틀림 / 틀림 없이 하나라도 없음 → 없음 / 전부 맞음 → 맞음
        "없음"에는 span 일부라도 청크에 덮이지 않은 경우도 들어간다 (덮이지 않은 부분은 날짜가 연결되지 않음)
    맞음: 붙인 날짜 문장 구간이 그 처방 방문의 gold 날짜 span을 포함 / 틀림: 다른 구간 / 없음: 날짜를 붙이지 않음.
    correct + wrong + missing = rx_total (처방마다 정확히 하나로 센다).
    """
    out: dict[str, Any] = {}
    for doc in record_spans:
        agg = out.setdefault(doc["format"], {"rx_total": 0, "correct": 0, "wrong": 0, "missing": 0,
                                              "wrong_rx_ids": [], "missing_rx_ids": []})
        chunks = chunks_by_doc.get(doc["document_id"], [])
        gold_date = {d["visit_id"]: (d["start"], d["end"]) for d in doc["date_spans"]}
        spans_by_rx: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sp in doc["spans"]:
            spans_by_rx[sp["rx_id"]].append(sp)
        for rx_id, spans in sorted(spans_by_rx.items()):
            agg["rx_total"] += 1
            gold = gold_date.get(spans[0]["visit_id"])
            if all_spans:
                holders = [c for c in chunks if any(c["start"] < sp["end"] and sp["start"] < c["end"] for sp in spans)]
                found = {_link_status(c, gold) for c in holders}
                if not all(_covered(sp, holders) for sp in spans):
                    found.add("missing")
                status = "wrong" if "wrong" in found else "missing" if "missing" in found else "correct"
            else:
                i = _chunk_index(chunks, min(sp["start"] for sp in spans))
                status = _link_status(chunks[i], gold) if i is not None else "missing"
            agg[status] += 1
            if status != "correct":
                agg[f"{status}_rx_ids"].append(rx_id)
    for agg in out.values():
        n = agg["rx_total"]
        for key in ("correct", "wrong", "missing"):
            agg[f"{key}_ratio"] = agg[key] / n if n else 0.0
        agg["wrong_rx_ids"] = agg["wrong_rx_ids"][:20]
        agg["missing_rx_ids"] = agg["missing_rx_ids"][:20]
    return out


def _is_split(sample: dict[str, Any], chunks: list[dict[str, Any]]) -> bool:
    """두 문장이 서로 다른 청크에 들어갔는지 (evaluate_chunk_boundaries와 같은 기준: 각 문장 시작 위치)."""
    return _chunk_index(chunks, sample["span_1"][0]) != _chunk_index(chunks, sample["span_2"][0])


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

    # 문서 ID 중복·일대일 대응 (중복이 있으면 dict로 바꿀 때 한쪽이 조용히 사라진다)
    for name, rows in (("원문", records), ("gold", record_spans)):
        counts = Counter(x["document_id"] for x in rows)
        errors += [f"{did}: {name} 문서 ID 중복 {n}개" for did, n in sorted(counts.items()) if n > 1]
    record_ids = {r["document_id"] for r in records}
    errors += [f"{d['document_id']}: 원문 없는 gold 문서" for d in record_spans if d["document_id"] not in record_ids]

    visits = {p["patient_id"]: p["visits"] for p in patients}
    gold = {d["document_id"]: d for d in record_spans}
    for d in record_spans:
        # 처방 ID와 방문 ID가 처방 이력과 맞는지
        pv = visits.get(d["patient_id"], [])
        rx_visit = {rx["rx_id"]: v["visit_id"] for v in pv for rx in v["prescriptions"]}
        visit_ids = {v["visit_id"] for v in pv}
        for x in d["spans"]:
            if x["rx_id"] in rx_visit and rx_visit[x["rx_id"]] != x["visit_id"]:
                errors.append(f"{d['document_id']}: {x['rx_id']} span의 방문 ID {x['visit_id']}가 "
                              f"처방 이력({rx_visit[x['rx_id']]})과 다름")
        errors += [f"{d['document_id']}: date_spans 방문 ID {x['visit_id']}가 환자 방문에 없음"
                   for x in d["date_spans"] if x["visit_id"] not in visit_ids]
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
        rx_text: dict[str, list[str]] = defaultdict(list)
        for x in d["spans"]:
            rx_text[x["rx_id"]].append(text[x["start"]:x["end"]])
        date_text: dict[str, list[str]] = defaultdict(list)
        for x in d["date_spans"]:
            date_text[x["visit_id"]].append(text[x["start"]:x["end"]])
        known = set()
        for v in visits.get(r["patient_id"], []):
            got = date_text[v["visit_id"]]
            if len(got) != 1 or date_or_none(got[0]) != v["date"]:
                errors.append(f"{did}: {v['visit_id']} 날짜 span이 없거나 여러 개이거나 방문 날짜와 다름")
            for rx in v["prescriptions"]:
                known.add(rx["rx_id"])
                if not any(rx["drug"] in t for t in rx_text[rx["rx_id"]]):
                    errors.append(f"{did}: {rx['rx_id']} span이 없거나 원문에 약 이름 {rx['drug']!r} 없음")
        errors += [f"{did}: {rid} 환자에 없는 처방의 span" for rid in sorted(set(rx_text) - known)]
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
    methods = evaluation_methods(config)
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

        for method in methods:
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
            if method == "simple_rule_date":
                metrics[f"{set_name}/{method}"]["date_link"] = date_link_scores(record_spans, by_doc)
                metrics[f"{set_name}/{method}"]["date_link_all_spans"] = date_link_scores(
                    record_spans, by_doc, all_spans=True)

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

    out_dir = PROJECT_ROOT / paths["generalization_results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, rows in (("ambiguous_pairs.jsonl", ambiguous_rows), ("a0_errors.jsonl", error_rows)):
        with open(out_dir / name, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"저장: {out_dir} (ambiguous {len(ambiguous_rows)}줄, A0 오류 {len(error_rows)}개)")
    print_summary(metrics)


def print_summary(metrics: dict[str, Any]) -> None:
    """세트·방법별 경계 F1, 처방 보존율, R1 날짜 연결 정확도를 한 줄씩 출력한다."""
    for key, m in metrics.items():
        for fmt in FORMATS:
            b, rx = m["boundary"].get(fmt, {}), m["rx"].get(fmt, {})
            line = (f"{key:32s} {fmt:9s} F1 {b.get('all', {}).get('f1', 0):.3f} "
                    f"(머리말 제외 {b.get('rx_only', {}).get('f1', 0):.3f}) "
                    f"처방 보존율 {rx.get('rx_intact_ratio', 0):.3f}")
            if "date_link" in m and fmt in m["date_link"]:
                d = m["date_link"][fmt]
                line += (f" | 날짜 연결 맞음 {d['correct_ratio']:.3f} 틀림 {d['wrong_ratio']:.3f} "
                         f"없음 {d['missing_ratio']:.3f}")
                a = m["date_link_all_spans"][fmt]
                line += (f" (전체 span 맞음 {a['correct_ratio']:.3f} 틀림 {a['wrong_ratio']:.3f} "
                         f"없음 {a['missing_ratio']:.3f})")
            print(line)


if __name__ == "__main__":
    main()
