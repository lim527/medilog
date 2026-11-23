"""
경계 분류 학습용 라벨 생성 모듈 (A안: KLUE-RoBERTa 경계 분류).

data/synthetic/records.jsonl의 문서(text)에서 인접한 문장 쌍마다
"두 문장 사이가 청크 경계인지(label=1) 아닌지(label=0)"를 라벨링해서
src/models/train_boundary.py의 학습 입력으로 쓸 데이터를 만든다.

라벨은 data/gold/record_spans.jsonl의 sentences(문장 위치, visit_id, rx_ids, kind, flags)를 보고 결정하지만,
학습 입력으로 쓰이는 sentence_1/sentence_2 문장 자체에는 정답 JSON 값을 넣지 않는다
(정답을 입력에 섞으면 학습이 아니라 정답 누출이 되기 때문 - CLAUDE.md 규칙 확장).
sentence_1/sentence_2는 records.jsonl 원문을 공통 문장 분리 함수(src/chunking/sentence_splitter.py)로
나눈 문자열 그대로다. 학습·추론도 같은 함수를 쓴다. gold 문장과의 일치율은
src/evaluation/evaluate_sentence_split.py로 잰다 (2026-11-23 기준 서술형·표형 모두 100%).

라벨 규칙 (팀 동의, docs/project_context.md 7장·docs/schemas.md 5장과 같은 내용):
    record_spans.jsonl의 sentences에서 이웃한 두 문장(앞 A, 뒤 B)을 비교하고, 위에서부터 처음 맞는 규칙 하나만 적용한다.
    1. 진료일이 바뀌는 곳(B가 새 방문의 날짜 문장) → 1
    2. 같은 진료일 안에서 처방 목록(rx_ids)이 빈 문장(날짜·진단·표형 "처방:" 줄)이 걸린 경계 → 0. 빈 문장은 집합 비교에 넣지 않는다
    3. B가 prior_reference이고 A와 rx_ids가 다름 → ambiguous (반드시 4번보다 먼저 확인: 집합 비교가 먼저 "안 겹침 → 1"로 끝내 버리지 않게)
    4. A와 B의 rx_ids를 집합으로 비교: 같으면 0 / 하나도 안 겹치면 1 / 일부만 겹치면 ambiguous
    - flags(shared_attribute, multi_rx_sentence, prior_reference)는 라벨 판단과 별개로 그대로 유지한다 (질문 hard 표시·오류 분석용). 다중 처방·공통 속성 문장도 위 집합 비교로 판단한다.
    - ambiguous는 이진 분류 학습에서 제외하고, 최종 평가에서는 빼지 않고 "어려운 평가 집합"으로 따로 보고한다.
    - 같은 방문의 두 번째 이후 청크에는 날짜 문장이 없다. 날짜 연결은 A2(날짜·약물 정보 추가)나 청크 메타데이터 머리말에서 다룬다.

구현 메모:
    - 규칙 1은 "A와 B의 visit_id가 다름"으로 판정한다. 현재 데이터에서는 방문이 바뀌는 곳의 B가
      항상 날짜 문장이라 같은 뜻이며, 날짜 문장이 빠진 데이터가 들어와도 방문 경계를 0으로 붙이지 않게 하려는 것이다.
    - 각 샘플의 rule 필드에 어떤 규칙으로 라벨이 정해졌는지 남긴다 (머리말 경계 제외 F1, 오류 분석용).
      rule·flags 같은 메타 필드는 학습 입력으로 쓰지 않는다 (train_boundary.py는 sentence_1/sentence_2만 입력으로 쓴다).

실행 (저장소 최상위 폴더에서):
    python -m src.preprocess.make_boundary_labels
    → data/interim/boundary_labels.jsonl, data/interim/boundary_labels_ambiguous.jsonl 저장 + 통계 출력

A안은 2026-11-18에 확정됐다 (docs/project_context.md 2장). compute_ambiguous_ratio()는
파일럿에서 ambiguous 빈도를 재는 데 쓴다. 한 문장 다중 처방은 위 규칙에서 ambiguous가 되지 않으므로
그 빈도는 이 비율이 아니라 record_spans.jsonl sentences의 multi_rx_sentence flag로 센다.
다중 처방 문장의 빈도·오류율이 크면 구절 단위 분할을 검토한다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

# 라벨 생성·학습·추론 공용 문장 분리 (split_sentences는 이 모듈에서 그대로 다시 내보낸다)
from src.chunking.sentence_splitter import DEFAULT_BACKEND, split_sentence_spans, split_sentences  # noqa: F401

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LABEL_NO_BOUNDARY = "0"
LABEL_BOUNDARY = "1"
LABEL_AMBIGUOUS = "ambiguous"

# rule 필드 값: 어떤 규칙으로 라벨이 정해졌는지
RULE_VISIT_CHANGE = "visit_change"            # 규칙 1 → 1
RULE_NON_RX = "non_rx_sentence"              # 규칙 2 → 0 (날짜·진단·머리말 경계)
RULE_PRIOR_REF_OTHER = "prior_reference_other_rx"  # 규칙 3 → ambiguous
RULE_SAME_RX = "same_rx"                     # 규칙 4 → 0
RULE_DISJOINT_RX = "disjoint_rx"             # 규칙 4 → 1
RULE_PARTIAL_RX = "partial_overlap_rx"       # 규칙 4 → ambiguous


def _align_to_gold(span: tuple[int, int], gold_sentences: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    """공통 문장 분리로 얻은 문장 하나에 gold 문장 정보(visit_id, rx_ids, kind, flags)를 붙인다.

    출력: (문장 정보, 정렬 상태)
        - "exact": gold 문장과 위치가 똑같음
        - "merged": gold 문장 여러 개와 겹침 → rx_ids·flags는 합집합, visit_id·kind는 첫 문장 기준
        - "partial": gold 문장 하나의 일부와만 겹침 (문장 분리가 gold보다 잘게 자른 경우)
        - "none": 겹치는 gold 문장이 없음 → 바로 앞 gold 문장의 방문, 처방 없음으로 본다
    """
    start, end = span
    overlaps = [g for g in gold_sentences if g["start"] < end and start < g["end"]]
    if len(overlaps) == 1:
        g = overlaps[0]
        status = "exact" if (g["start"], g["end"]) == (start, end) else "partial"
        return {**g, "start": start, "end": end}, status
    if overlaps:
        rx_ids: list[str] = []
        flags: list[str] = []
        for g in overlaps:
            rx_ids += [r for r in g.get("rx_ids") or [] if r not in rx_ids]
            flags += [f for f in g.get("flags") or [] if f not in flags]
        first = overlaps[0]
        return {"start": start, "end": end, "visit_id": first["visit_id"], "kind": first.get("kind"),
                "rx_ids": rx_ids, "flags": flags}, "merged"
    before = [g for g in gold_sentences if g["end"] <= start]
    visit = before[-1]["visit_id"] if before else gold_sentences[0]["visit_id"]
    return {"start": start, "end": end, "visit_id": visit, "kind": None, "rx_ids": [], "flags": []}, "none"


def _decide_label(sent1_info: dict[str, Any], sent2_info: dict[str, Any]) -> tuple[str, str]:
    """라벨 규칙 1~4번을 순서대로 적용해서 (label, rule)을 돌려준다."""
    # 규칙 1: 진료일(방문)이 바뀌는 곳
    if sent1_info["visit_id"] != sent2_info["visit_id"]:
        return LABEL_BOUNDARY, RULE_VISIT_CHANGE

    rx_a = set(sent1_info.get("rx_ids") or [])
    rx_b = set(sent2_info.get("rx_ids") or [])

    # 규칙 2: 같은 방문 안에서 처방 목록이 빈 문장(날짜·진단·머리말)이 걸린 경계
    if not rx_a or not rx_b:
        return LABEL_NO_BOUNDARY, RULE_NON_RX

    # 규칙 3: B가 이전 처방 참조 문장인데 A와 처방이 다름 (4번보다 먼저 확인)
    if "prior_reference" in (sent2_info.get("flags") or []) and rx_a != rx_b:
        return LABEL_AMBIGUOUS, RULE_PRIOR_REF_OTHER

    # 규칙 4: 처방 목록 집합 비교
    if rx_a == rx_b:
        return LABEL_NO_BOUNDARY, RULE_SAME_RX
    if rx_a.isdisjoint(rx_b):
        return LABEL_BOUNDARY, RULE_DISJOINT_RX
    return LABEL_AMBIGUOUS, RULE_PARTIAL_RX


def label_sentence_pair(sent1_info: dict[str, Any], sent2_info: dict[str, Any]) -> str:
    """인접 문장 쌍에 대해 경계 라벨을 결정.

    정답 JSON(data/gold/patients.jsonl)은 쓰지 않고 data/gold/record_spans.jsonl의 sentences만 쓴다.

    입력:
        sent1_info, sent2_info: record_spans.jsonl의 sentences 항목 (앞 문장, 뒤 문장)
            visit_id, rx_ids, flags를 본다.
    출력: "0", "1", "ambiguous" 중 하나 (문서 상단의 라벨 규칙 1~4번을 순서대로 적용)
    """
    return _decide_label(sent1_info, sent2_info)[0]


def build_sentence_pairs(document_text: str, document_id: str, patient_id: str,
                         sentences: list[dict[str, Any]], doc_format: str | None = None,
                         splitter_backend: str = DEFAULT_BACKEND,
                         align_counter: Counter | None = None) -> list[dict[str, Any]]:
    """문서 하나에서 인접 문장 쌍 샘플들을 생성.

    문장 위치는 공통 문장 분리 함수(src/chunking/sentence_splitter.py)로 원문에서 다시 구한다.
    학습·추론과 같은 문장 분리를 쓰기 위해서다. gold sentences는 각 문장에 라벨 재료
    (visit_id, rx_ids, flags)를 붙이는 데만 쓴다 (_align_to_gold).

    입력:
        document_text: 렌더링된 문서 전체 텍스트 (records.jsonl의 text)
        document_id, patient_id: 식별자
        sentences: 이 문서의 record_spans.jsonl sentences (라벨 판단에만 사용, 정답 JSON은 쓰지 않음)
        doc_format: "narrative" / "table" (없으면 document_id 끝부분에서 추정)
        splitter_backend: 공통 문장 분리 방법 ("rule" 기본)
        align_counter: 주면 문장별 gold 정렬 상태(exact/merged/partial/none) 개수를 더한다
    출력:
        docs/schemas.md 5장 "경계 학습 샘플" 스키마를 따르는 dict 리스트
        ({"sample_id", "patient_id", "sentence_1", "sentence_2", "label"} + 분석용 메타 필드)
        label이 "ambiguous"인 샘플도 포함해서 반환 (분리 저장은 save_boundary_samples에서 처리)
    """
    if doc_format is None:
        doc_format = document_id.rsplit("-", 1)[-1]

    gold_sorted = sorted(sentences, key=lambda s: s["start"])
    ordered = []
    for span in split_sentence_spans(document_text, backend=splitter_backend):
        info, status = _align_to_gold(span, gold_sorted)
        ordered.append(info)
        if align_counter is not None:
            align_counter[status] += 1

    samples: list[dict[str, Any]] = []
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        label, rule = _decide_label(a, b)
        samples.append({
            "sample_id": f"{document_id}-S{i + 1:02d}-S{i + 2:02d}",
            "patient_id": patient_id,
            "document_id": document_id,
            "format": doc_format,
            # 학습 입력: 원문을 문장 위치로 자른 문자열 그대로 (정답 값을 넣지 않음)
            "sentence_1": document_text[a["start"]:a["end"]],
            "sentence_2": document_text[b["start"]:b["end"]],
            "label": label,
            # 아래는 분석용 메타 필드 (학습 입력으로 쓰지 않음)
            "span_1": [a["start"], a["end"]],
            "span_2": [b["start"], b["end"]],
            "rule": rule,
            "kinds": [a.get("kind"), b.get("kind")],
            "flags_1": list(a.get("flags") or []),
            "flags_2": list(b.get("flags") or []),
        })
    return samples


def save_boundary_samples(samples: list[dict[str, Any]], out_dir: str) -> None:
    """생성된 샘플을 학습용(label 0/1)과 ambiguous용으로 나눠서 data/interim/에 저장.

    입력: samples (build_sentence_pairs 결과, label에 "ambiguous" 포함 가능), out_dir
    출력: 없음
        - label이 "0" 또는 "1"인 샘플 -> {out_dir}/boundary_labels.jsonl (학습 입력)
        - label이 "ambiguous"인 샘플 -> {out_dir}/boundary_labels_ambiguous.jsonl (어려운 평가 집합)
        ambiguous가 0개여도 빈 파일을 만든다 (다음 단계 코드가 파일 존재를 가정할 수 있게).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "boundary_labels.jsonl", "w", encoding="utf-8") as f_bin, \
            open(out / "boundary_labels_ambiguous.jsonl", "w", encoding="utf-8") as f_amb:
        for s in samples:
            target = f_amb if s["label"] == LABEL_AMBIGUOUS else f_bin
            target.write(json.dumps(s, ensure_ascii=False) + "\n")


def compute_ambiguous_ratio(samples: list[dict[str, Any]]) -> float:
    """전체 샘플 중 ambiguous 라벨 비율을 계산 (파일럿 ambiguous 빈도 측정용).

    한 문장 다중 처방의 빈도는 이 비율로 잴 수 없다 (multi_rx_sentence flag로 센다).

    입력: samples (build_sentence_pairs 결과, label 0/1/ambiguous 섞여 있음)
    출력: ambiguous 샘플 수 / 전체 샘플 수 (0.0 ~ 1.0, 샘플이 없으면 0.0)
    """
    if not samples:
        return 0.0
    return sum(s["label"] == LABEL_AMBIGUOUS for s in samples) / len(samples)


# ---------------------------------------------------------------------------
# 실행용 함수
# ---------------------------------------------------------------------------

def _load_config() -> dict[str, Any]:
    import yaml

    with open(PROJECT_ROOT / "configs" / "default.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_all_samples(records_path: Path, record_spans_path: Path,
                      splitter_backend: str = DEFAULT_BACKEND,
                      align_counter: Counter | None = None) -> list[dict[str, Any]]:
    """records.jsonl의 모든 문서에 대해 인접 문장 쌍 샘플을 만든다 (문서 순서는 records.jsonl 기준)."""
    spans_by_doc = {d["document_id"]: d for d in _read_jsonl(record_spans_path)}
    samples: list[dict[str, Any]] = []
    for rec in _read_jsonl(records_path):
        span_doc = spans_by_doc.get(rec["document_id"])
        if span_doc is None:
            raise ValueError(f"record_spans.jsonl에 {rec['document_id']} 문서가 없습니다.")
        samples.extend(build_sentence_pairs(
            rec["text"], rec["document_id"], rec["patient_id"],
            span_doc["sentences"], doc_format=rec.get("format"),
            splitter_backend=splitter_backend, align_counter=align_counter,
        ))
    return samples


def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """보고용 통계: 형식별 라벨 개수, ambiguous 비율, 규칙별 개수, flag별 경계 개수."""
    summary: dict[str, Any] = {"total": len(samples),
                               "ambiguous_ratio": compute_ambiguous_ratio(samples),
                               "by_format": {}}
    for fmt in sorted({s["format"] for s in samples}):
        sub = [s for s in samples if s["format"] == fmt]
        labels = Counter(s["label"] for s in sub)
        rules = Counter(s["rule"] for s in sub)
        # 머리말(날짜·진단·처방: 줄) 경계를 뺀 처방 문장끼리의 경계 (쉬운 라벨 제외 기준)
        rx_only = [s for s in sub if s["rule"] != RULE_NON_RX]
        flag_stats = {}
        for flag in ("prior_reference", "multi_rx_sentence", "shared_attribute"):
            # 뒤 문장(B)에 flag가 붙은 경계 / 앞뒤 어느 쪽이든 붙은 경계
            b_side = [s for s in sub if flag in s["flags_2"]]
            any_side = [s for s in sub if flag in s["flags_1"] or flag in s["flags_2"]]
            flag_stats[flag] = {
                "pairs_with_flag_on_sentence_2": dict(Counter(s["label"] for s in b_side)),
                "pairs_with_flag_on_either": dict(Counter(s["label"] for s in any_side)),
            }
        summary["by_format"][fmt] = {
            "total": len(sub),
            "labels": {k: labels.get(k, 0) for k in (LABEL_NO_BOUNDARY, LABEL_BOUNDARY, LABEL_AMBIGUOUS)},
            "ambiguous_ratio": compute_ambiguous_ratio(sub),
            "rules": dict(rules),
            "labels_excluding_non_rx": dict(Counter(s["label"] for s in rx_only)),
            "flags": flag_stats,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="A안 경계 라벨(0/1/ambiguous) 생성")
    parser.add_argument("--out-dir", default=None, help="저장 폴더 (기본: configs/default.yaml의 paths.interim_dir)")
    args = parser.parse_args()

    config = _load_config()
    paths = config["paths"]
    out_dir = args.out_dir or str(PROJECT_ROOT / paths["interim_dir"])

    backend = config.get("chunking", {}).get("sentence_splitter", DEFAULT_BACKEND)
    align = Counter()
    samples = build_all_samples(PROJECT_ROOT / paths["records"], PROJECT_ROOT / paths["record_spans"],
                                splitter_backend=backend, align_counter=align)
    save_boundary_samples(samples, out_dir)

    summary = summarize(samples)
    summary["sentence_splitter"] = backend
    # exact가 아닌 문장이 있으면 문장 분리가 gold와 어긋난 것 (src.evaluation.evaluate_sentence_split로 확인)
    summary["sentence_alignment"] = dict(align)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    n_amb = sum(s["label"] == LABEL_AMBIGUOUS for s in samples)
    print(f"\n저장 완료: {out_dir}/boundary_labels.jsonl ({len(samples) - n_amb}개), "
          f"boundary_labels_ambiguous.jsonl ({n_amb}개)")


if __name__ == "__main__":
    main()
