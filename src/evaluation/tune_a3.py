"""
A3 튜닝: 기반 경계 모델(현재 A0)의 경계 확률로 임계값·최대 청크 크기를 Validation에서 고른다.

A3는 새 모델 학습이 아니라 추론 설정 최적화다 (docs/project_context.md 2장, 팀 결정 2026-12-02: A0 기반).
정답 위치 파일(record_spans)을 읽으므로 평가 코드(src/evaluation/)에 둔다.

데이터: data/splits/patient_split.json의 val 환자 문서만 쓴다. test 환자 문서는 읽지 않는다.
    (Test·일반화 세트 결과를 본 뒤에는 설정을 바꾸지 않는다)

처리:
    0. 튜닝 전 val 문서 완전성 검사 (환자마다 서술형·표형 하나씩, 문서 ID 중복 없음, 본문·gold 문서 집합 일치).
       하나라도 틀리면 평가·저장 없이 멈춘다
    1. val 문서마다 경계 확률을 한 번만 구해 캐시에 저장한다 (learned_chunker.predict_gap_probs)
       캐시는 체크포인트·문서·설정·입력 구성·입력 코드가 같고, 문장 위치·확률 개수·확률 범위 검사를 통과할 때만 재사용한다
    2. configs/default.yaml boundary_model.a3_grid의 (임계값 × 최대 청크 크기) 조합마다
       learned_chunker.chunks_from_probs로 청크를 만들고 경계 지표를 잰다
       (evaluate_chunk_boundaries.boundary_scores / rx_scores, ambiguous 제외)
    3. 조합 선택 (위에서부터 비교, 서술형이 주 실험이라 먼저 본다 — docs/project_context.md 7장)
       ① 서술형 Boundary F1 ② 서술형 처방 보존율 ③ 표형 Boundary F1 ④ 표형 처방 보존율
       ⑤ 그래도 같으면 단순한 설정: 크기 제한 없음 > 큰 한도, 임계값이 기본값(default_threshold)에 가까운 쪽
    선택한 값은 출력만 한다. configs/default.yaml의 threshold·max_chunk_tokens는 사람이 확인하고 고친다.

출력 ({paths.results_dir}/a3_tuning/, Git에 올리지 않음):
    val_probs.json   틈별 경계 확률 캐시
    val_grid.json    조합별 지표 + 선택 결과

실행 (저장소 최상위 폴더에서, 기반 모델 체크포인트가 있어야 함):
    python -m src.evaluation.tune_a3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.chunking import learned_chunker as lc
from src.chunking.sentence_splitter import split_sentence_spans
from src.evaluation.evaluate_chunk_boundaries import boundary_scores, rx_scores
from src.preprocess.make_boundary_labels import build_all_samples
from src.preprocess.split_dataset import load_splits

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHOD = "learned_a3"
FORMATS = ("narrative", "table")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _checkpoint_hash(path: Path) -> str:
    """체크포인트 폴더의 모든 파일 내용 해시 (캐시 재사용 판단용)."""
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(f.relative_to(path).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


# 경계 모델 입력을 만드는 코드 (바뀌면 캐시를 다시 계산한다)
INPUT_CODE_FILES = (
    "src/models/boundary_inputs.py",
    "src/chunking/sentence_splitter.py",
    "src/chunking/simple_rule_chunker.py",
    "src/chunking/learned_chunker.py",
)


def _cache_key(records: list[dict[str, Any]], config: dict[str, Any], ckpt_hash: str) -> str:
    bm = config["boundary_model"]
    variant = lc.parse_variant(METHOD)
    payload = {
        "checkpoint": ckpt_hash,
        "model_name": variant.model_name,
        "features": vars(variant.features),
        "input_code": {f: hashlib.sha256((PROJECT_ROOT / f).read_bytes()).hexdigest() for f in INPUT_CODE_FILES},
        "docs": {r["document_id"]: hashlib.sha256(r["text"].encode("utf-8")).hexdigest() for r in records},
        "sentence_splitter": config["chunking"]["sentence_splitter"],
        "context_sentences": bm["context_sentences"],
        "max_length": bm["max_length"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def compute_probs(records: list[dict[str, Any]], scorer: lc.GapScorer, config: dict[str, Any]) -> dict[str, Any]:
    """문서별 (문장 위치, 틈별 경계 확률)."""
    out = {}
    for r in records:
        spans, probs = lc.predict_gap_probs(scorer, r["text"], METHOD, config)
        out[r["document_id"]] = {"spans": [list(s) for s in spans], "probs": probs}
    return out


def load_or_compute_probs(records: list[dict[str, Any]], config: dict[str, Any], cache_path: Path) -> dict[str, Any]:
    """캐시가 같은 조건이면 재사용하고, 아니면 모델로 다시 구해서 저장한다."""
    ckpt = lc.checkpoint_dir(METHOD, config)
    if not ckpt.is_dir():
        raise FileNotFoundError(f"A3 기반 모델 체크포인트가 없습니다: {ckpt}")
    key = _cache_key(records, config, _checkpoint_hash(ckpt))
    if cache_path.exists():
        # 잘린 JSON·구조가 다른 파일도 오류로 멈추지 않고 유효하지 않은 캐시로 보고 다시 계산한다 (#19 2차 리뷰)
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            cached = None
            print(f"경계 확률 캐시를 읽을 수 없어 다시 계산합니다: {e}")
        if isinstance(cached, dict) and cached.get("key") == key:
            errors = validate_probs(records, cached.get("docs"), config)
            if not errors:
                print(f"경계 확률 캐시 재사용: {cache_path}")
                return cached["docs"]
            print(f"경계 확률 캐시가 올바르지 않아 다시 계산합니다 ({len(errors)}건): {errors[0]}")
    print(f"경계 확률 계산: 문서 {len(records)}개 ({ckpt})")
    docs = compute_probs(records, lc.load_boundary_model(METHOD, config), config)
    _raise_if(validate_probs(records, docs, config), "경계 확률")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"key": key, "checkpoint": str(ckpt), "docs": docs}, ensure_ascii=False),
                          encoding="utf-8")
    return docs


def _raise_if(errors: list[str], where: str) -> None:
    if errors:
        raise ValueError(f"[{where}] 검증 실패 {len(errors)}건 (평가·저장 안 함): " + " / ".join(errors[:5]))


def validate_val_documents(records: list[dict[str, Any]], record_spans: list[dict[str, Any]],
                           val_ids: set[str]) -> list[str]:
    """val 문서 완전성 검사 (#19 리뷰). 틀린 내용 목록을 돌려준다 (빈 목록 = 통과).

    문서가 빠지면 지표 분모만 줄고 F1·보존율은 그대로 1.0이 나올 수 있어서, 튜닝 전에 막는다.
    """
    errors = []
    for name, rows in (("본문", records), ("gold", record_spans)):
        ids = [r["document_id"] for r in rows]
        dup = sorted({d for d in ids if ids.count(d) > 1})
        if dup:
            errors.append(f"{name} 문서 ID 중복: {dup[:5]}")
    formats: dict[str, list[str]] = defaultdict(list)
    for r in records:
        formats[r["patient_id"]].append(r["format"])
    for pid in sorted(val_ids):
        if sorted(formats.get(pid, [])) != sorted(FORMATS):
            errors.append(f"{pid}: 문서 구성 {sorted(formats.get(pid, []))} (서술형·표형 하나씩이어야 함)")
    rec_ids = {r["document_id"] for r in records}
    gold_ids = {d["document_id"] for d in record_spans}
    if rec_ids != gold_ids:
        errors.append(f"본문과 gold 문서 집합이 다름: 본문에만 {sorted(rec_ids - gold_ids)[:5]}, "
                      f"gold에만 {sorted(gold_ids - rec_ids)[:5]}")
    # 같은 문서 ID의 환자·형식도 같아야 한다. 형식이 다르면 지표가 다른 형식 쪽으로 집계된다 (#19 2차 리뷰)
    gold_meta = {d["document_id"]: (d.get("patient_id"), d.get("format")) for d in record_spans}
    for r in records:
        doc = r["document_id"]
        if doc in gold_meta and gold_meta[doc] != (r["patient_id"], r["format"]):
            errors.append(f"{doc}: 본문과 gold의 (patient_id, format)이 다름 "
                          f"본문 {(r['patient_id'], r['format'])}, gold {gold_meta[doc]}")
    return errors


def validate_probs(records: list[dict[str, Any]], probs_by_doc: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """경계 확률(캐시 포함) 검사 (#19 리뷰). 틀린 내용 목록을 돌려준다 (빈 목록 = 통과).

    - 캐시 전체·문서별 항목이 객체(dict)인지
    - 문장 위치가 정수 [시작, 끝] 목록이고, 원문을 공통 문장 분리로 다시 나눈 결과와 같은지
      (범위 밖·빈 목록도 여기서 걸린다. 0.0 == 0이라 비교 전에 정수인지 먼저 본다)
    - 확률 개수 = 문장 수 - 1
    - 확률이 유한한 숫자이고 0~1 범위인지
    """
    backend = config["chunking"]["sentence_splitter"]
    if not isinstance(probs_by_doc, dict):
        return [f"경계 확률이 문서별 객체가 아님 ({type(probs_by_doc).__name__})"]
    errors = []
    for r in records:
        doc = r["document_id"]
        d = probs_by_doc.get(doc)
        if not isinstance(d, dict):
            errors.append(f"{doc}: 경계 확률 없음")
            continue
        spans = d.get("spans")
        if not isinstance(spans, list) or not all(
                isinstance(x, list) and len(x) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in x) for x in spans):
            errors.append(f"{doc}: 문장 위치가 정수 [시작, 끝] 목록이 아님")
            continue
        expected = [list(x) for x in split_sentence_spans(r["text"], backend=backend)]
        if spans != expected:
            errors.append(f"{doc}: 문장 위치가 원문 문장 분리 결과와 다름")
            continue
        probs = d.get("probs")
        if not isinstance(probs, list) or len(probs) != max(len(expected) - 1, 0):
            errors.append(f"{doc}: 확률 개수가 문장 수 - 1({max(len(expected) - 1, 0)})과 다름")
            continue
        bad = [p for p in probs if isinstance(p, bool) or not isinstance(p, (int, float))
               or not math.isfinite(p) or not 0.0 <= p <= 1.0]
        if bad:
            errors.append(f"{doc}: 0~1 범위의 유한한 확률이 아닌 값 {bad[:3]}")
    return errors


def evaluate_setting(
    records: list[dict[str, Any]],
    probs_by_doc: dict[str, Any],
    samples: list[dict[str, Any]],
    record_spans: list[dict[str, Any]],
    threshold: float,
    max_chunk_tokens: int | None,
    count_tokens: lc.TokenCounter | None = None,
) -> dict[str, Any]:
    """조합 하나로 val 문서를 청킹하고 경계 지표·청크 크기를 잰다."""
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        d = probs_by_doc[r["document_id"]]
        by_doc[r["document_id"]] = lc.chunks_from_probs(
            r["text"], r["document_id"], r["patient_id"], METHOD,
            [tuple(s) for s in d["spans"]], d["probs"], threshold, max_chunk_tokens, count_tokens)
    fmt_of = {r["document_id"]: r["format"] for r in records}
    size = {}
    for fmt in FORMATS:
        tokens = [c["token_count"] for doc, cs in by_doc.items() if fmt_of[doc] == fmt for c in cs]
        size[fmt] = {"n_chunks": len(tokens),
                     "mean_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0,
                     "max_tokens": max(tokens) if tokens else 0}
    rx = rx_scores(record_spans, by_doc)
    for agg in rx.values():
        agg.pop("broken_rx_ids", None)
    return {"boundary": boundary_scores(samples, by_doc), "rx": rx, "size": size}


def selection_key(row: dict[str, Any], default_threshold: float) -> tuple:
    """클수록 좋은 정렬 키 (모듈 설명의 ①~⑤ 순서)."""
    m = row["metrics"]
    cap = row["max_chunk_tokens"]
    return (
        m["boundary"]["narrative"]["all"]["f1"],
        m["rx"]["narrative"]["rx_intact_ratio"],
        m["boundary"]["table"]["all"]["f1"],
        m["rx"]["table"]["rx_intact_ratio"],
        float("inf") if cap is None else cap,          # 제한 없음 > 큰 한도
        -abs(row["threshold"] - default_threshold),    # 기본 임계값에 가까운 쪽
    )


def run_grid(
    records: list[dict[str, Any]],
    probs_by_doc: dict[str, Any],
    samples: list[dict[str, Any]],
    record_spans: list[dict[str, Any]],
    thresholds: list[float],
    max_tokens_list: list[int | None],
    default_threshold: float,
    count_tokens: lc.TokenCounter | None = None,
) -> dict[str, Any]:
    rows = []
    for th in thresholds:
        for cap in max_tokens_list:
            metrics = evaluate_setting(records, probs_by_doc, samples, record_spans, th, cap, count_tokens)
            rows.append({"threshold": th, "max_chunk_tokens": cap, "metrics": metrics})
            b, rx = metrics["boundary"]["narrative"]["all"], metrics["rx"]["narrative"]
            print(f"  threshold {th:.2f}, max {str(cap):>4}: 서술형 F1 {b['f1']:.4f}, "
                  f"처방 보존율 {rx['rx_intact_ratio']:.4f}, 표형 F1 {metrics['boundary']['table']['all']['f1']:.4f}")
    best = max(rows, key=lambda r: selection_key(r, default_threshold))
    return {"rows": rows, "selected": {"threshold": best["threshold"], "max_chunk_tokens": best["max_chunk_tokens"]}}


def probability_summary(probs_by_doc: dict[str, Any]) -> dict[str, Any]:
    """경계 확률 분포 요약 (확률이 0·1 근처에 몰려 있으면 임계값을 바꿔도 결과가 거의 같다)."""
    probs = [p for d in probs_by_doc.values() for p in d["probs"]]
    bins = [0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0000001]
    counts = {f"[{lo}, {min(hi, 1.0)})": sum(lo <= p < hi for p in probs) for lo, hi in zip(bins, bins[1:])}
    return {"n_gaps": len(probs), "histogram": counts}


def main() -> None:
    argparse.ArgumentParser(description="A3 임계값·최대 청크 크기 Validation 튜닝").parse_args()

    config = lc.load_config()
    paths, bm = config["paths"], config["boundary_model"]
    val_ids = set(load_splits(str(PROJECT_ROOT / paths["splits_dir"]))["val"])

    records = [r for r in _read_jsonl(PROJECT_ROOT / paths["records"]) if r["patient_id"] in val_ids]
    record_spans = [d for d in _read_jsonl(PROJECT_ROOT / paths["record_spans"]) if d["patient_id"] in val_ids]
    samples = [s for s in build_all_samples(PROJECT_ROOT / paths["records"], PROJECT_ROOT / paths["record_spans"],
                                            config["chunking"]["sentence_splitter"])
               if s["patient_id"] in val_ids]
    _raise_if(validate_val_documents(records, record_spans, val_ids), "val 문서")
    print(f"val: 환자 {len(val_ids)}명, 문서 {len(records)}개, 문장 쌍 {len(samples)}개")

    out_dir = PROJECT_ROOT / paths["results_dir"] / "a3_tuning"
    probs_by_doc = load_or_compute_probs(records, config, out_dir / "val_probs.json")
    dist = probability_summary(probs_by_doc)
    print(f"경계 확률 분포: {dist['histogram']}")

    grid = bm["a3_grid"]
    result = run_grid(records, probs_by_doc, samples, record_spans,
                      [float(t) for t in grid["thresholds"]], list(grid["max_chunk_tokens"]),
                      float(bm["default_threshold"]))
    result.update({
        "split": "val",
        "base_model": lc.parse_variant(METHOD).model_name,
        "checkpoint": str(lc.checkpoint_dir(METHOD, config)),
        "probability_summary": dist,
        "selection_rule": "서술형 F1 > 서술형 처방 보존율 > 표형 F1 > 표형 처방 보존율 > 크기 제한 없음·큰 한도 > 기본 임계값에 가까움",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "val_grid.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    sel = result["selected"]
    print(f"\n선택: threshold {sel['threshold']}, max_chunk_tokens {sel['max_chunk_tokens']}")
    print("확인 후 configs/default.yaml boundary_model의 threshold·max_chunk_tokens를 이 값으로 고친다.")
    print(f"저장: {out_dir / 'val_grid.json'}")


if __name__ == "__main__":
    main()
