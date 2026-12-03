"""
일반화 검증용 문서 생성: test 환자 30명의 같은 처방 이력(data/gold/patients.jsonl)을 새 표현으로 다시 쓴다.

- 기존 render_records.py 출력(records.jsonl, record_spans.jsonl)은 건드리지 않는다. 이 파일은 render_records.py를
  수정하지 않고 필요한 함수(_Doc, _josa, _emit 등)만 가져다 쓴다.
- 대상: data/splits/patient_split.json의 test 환자 (load_splits)
- 기존 학습 데이터와 다르게 바꾼 것:
  - 날짜: 2024.01.05 / 2024/01/05 / 2024. 1. 5. (normalize_date가 읽는 형식만, 연도 없는 날짜 없음).
    문장 앞·문장 중간·진단 뒤에 놓는다
  - 횟수: 하루에 N번 / 하루에 한 번 / qd·bid·tid / N회/일 / prn (normalize_frequency가 읽는 것만, 시작할 때 검사)
  - 문장 구조: 용량·횟수 먼저 쓰기, 한 처방을 다르게 나누기(3문장 등), 서술형 안의 목록형 줄, 진단 먼저·날짜 나중,
    render_records.py의 held_out 템플릿 8개도 사용
  - 중단·교체 표현: "끊었다", "복용을 멈춤", "더 이상 처방하지 않음", "A 대신 B로"
  - 표형: 열 순서·구분 기호가 다른 두 형식 (| 와 ;)
- flag(multi_rx_sentence, shared_attribute, prior_reference)는 render_records.py와 같은 기준으로 붙인다
  (prior_reference = 문장에 이전 값 필드만 있고 현재 값 필드가 없음).
- 난수는 이 파일 전용 random.Random(seed) 하나만 쓴다 (seed는 configs/default.yaml).
- 출력 (configs/default.yaml의 paths):
  - paths.generalization_records: 문서 본문만 (document_id, patient_id, format, text). document_id는 기존 ID + "-gen"
  - paths.generalization_record_spans: 정답 위치 (spans, date_spans, sentences). 평가 코드만 읽는다.

주의: previous_rx_id는 이전 용량/이전 약 이름을 문장에 쓰기 위해서만 읽고, 출력에는 넣지 않는다.

실행: python -m src.preprocess.render_generalization
"""

from __future__ import annotations

import json
import random
import string
from collections import Counter
from datetime import date
from typing import Any

import yaml

from src.preprocess.generate_patients import ROOT, load_drugs, write_jsonl
from src.preprocess.normalize import normalize_frequency
from src.preprocess.render_records import (
    FREQ_COUNT, HARD_RATE, NEUTRAL_FIELDS, PAIR_VERB, PRIOR_FIELDS, TEMPLATES, TEXT_KEYS,
    _Doc, _dose_value, _emit, _josa, visit_diagnoses,
)
from src.preprocess.split_dataset import load_splits
from src.preprocess.validate_records import validate_rendered

SPAN_KEYS = ("document_id", "patient_id", "format", "spans", "date_spans", "sentences")
LIST_RATE = 0.25  # 서술형 방문 하나를 목록형 줄로 쓸 확률
# 횟수·복용 시점이 같은 짝이 있을 때 공통 속성 묶음을 만들 확률. render_records.py(HARD_RATE 0.11 × 0.5)보다 높게 잡아
# test 30명에서도 공통 속성 묶음이 10번 이상 나오게 한다 (다중 처방 묶음은 기존과 같이 HARD_RATE로 고른다)
SHARED_RATE = 0.3
DOC_SUFFIX = "-gen"  # 기존 문서와 document_id가 겹치지 않게 (예: P005-narrative-gen). patient_id는 그대로

# 중단 처방 근거에 들어가야 하는 표현 (validate_rendered에 넘김). held_out stop_4와 표형 상태 "중단"은 "중단"으로 잡힌다
STOP_WORDS = ("중단", "끊었다", "복용을 멈춤", "더 이상 처방하지 않음")

# 날짜 형식 (normalize_date가 읽는 것만)
DATE_FORMATS = {
    "dot": "{y}.{m:02d}.{d:02d}",
    "slash": "{y}/{m:02d}/{d:02d}",
    "dot_space": "{y}. {m}. {d}.",
}

# 횟수 표현. 같은 인덱스끼리 형식이 맞춰져 있어서 변경 문장의 전후에 같은 인덱스를 쓴다 (짧은 목록은 나머지로 순환)
FREQ_EXPRS = {
    "1일 1회": ["하루에 1번", "하루에 한 번", "qd", "1회/일"],
    "1일 2회": ["하루에 2번", "하루에 두 번", "bid", "2회/일"],
    "1일 3회": ["하루에 3번", "하루에 세 번", "tid", "3회/일"],
    "필요시": ["prn", "필요 시"],
}
for _k, _es in FREQ_EXPRS.items():  # 채점 정규화에서 해석 못 하는 표현이 들어가지 않게
    assert all(normalize_frequency(e) == normalize_frequency(_k) for e in _es), _k

# 서술형 템플릿: (template_id, 문장 리스트). 필드 이름은 render_records.py와 같다 (prior_reference 판별 기준 공유)
GEN_TEMPLATES = {
    "new": [
        ("gen_new_dose_first", ["{dose} {freq} {tm}복용으로 {drug}(을)를 새로 처방하였다."]),
        ("gen_new_split3", ["{drug}(을)를 시작하였다.", "용량 {dose}.", "{freq} {tm}복용."]),
        ("gen_new_dash", ["{drug} {dose} — {freq} {tm}복용, 신규."]),
    ],
    "maintain": [
        ("gen_maintain_dose_first", ["{dose} {freq} {tm}복용 중인 {drug}(은)는 그대로 유지."]),
        ("gen_maintain_split", ["{drug}: 기존 처방 유지.", "{dose}, {freq} {tm}복용."]),
        ("gen_maintain_continue", ["{drug} {dose}(을)를 {freq} {tm}계속 복용하도록 하였다."]),
    ],
    "dose_change": [
        ("gen_dose_arrow", ["{drug} {what} {verb_sino}: {frm} → {to}."]),
        ("gen_dose_split3", ["{drug}(은)는 {what}(을)를 조정하였다.", "기존 {frm}.", "변경 후 {to}."]),
        ("gen_dose_first", ["{frm}에서 {to}(으)로, {drug}의 {what}(을)를 {verb_past}."]),
    ],
    "drug_switch": [
        ("gen_switch_instead", ["{pdrug} 대신 {same}{drug}(으)로 바꾸었다.", "{dose}, {freq} {tm}복용."]),
        ("gen_switch_dose_first", ["{dose} {freq} {tm}복용하는 {same}{drug}(으)로 교체하였다.", "{pdrug}(은)는 끊었다."]),
        ("gen_switch_stop_first", ["{pdrug}(은)는 복용을 멈춤.", "대신 {same}{drug} {dose}(을)를 {freq} {tm}복용한다."]),
    ],
    "stop": [
        ("gen_stop_quit", ["{drug}(은)는 이번 방문에서 끊었다."]),
        ("gen_stop_halt", ["{drug}: 복용을 멈춤."]),
        ("gen_stop_no_more", ["{drug}(은)는 더 이상 처방하지 않음."]),
    ],
    "shared_attribute": [
        ("gen_shared_both", ["{drug1} {dose1}, {drug2} {dose2} 모두 {freq} {tm}복용하도록 {verb}."]),
        ("gen_shared_common", ["{drug1} {dose1}(과)와 {drug2} {dose2}(을)를 함께 {verb}.", "공통 복용법은 {freq} {tm}복용."]),
    ],
    "multi_rx_sentence": [
        ("gen_multi_dose_first",
         ["{dose1} {freq1} {tm1}복용의 {drug1}, {dose2} {freq2} {tm2}복용의 {drug2}(을)를 각각 {verb}."]),
        ("gen_multi_semicolon", ["{drug1} {dose1} {freq1} {tm1}복용; {drug2} {dose2} {freq2} {tm2}복용 — 각각 {verb}."]),
    ],
}
# render_records.py의 held_out 템플릿 8개도 후보에 넣는다 (기존 학습 데이터에는 한 번도 쓰이지 않음)
for _kind, _ts in TEMPLATES.items():
    GEN_TEMPLATES[_kind] += [(tid, sents) for tid, sents, held_out in _ts if held_out]

DOSE_ONLY_TAILS = ["횟수는 {cur_freq} 그대로.", "{cur_freq} 복용은 바꾸지 않았다."]  # 용량만 바뀐 경우 꼬리 문장
# 복용 시점 필드({tm})가 없는 템플릿(held_out maintain_4, 용량 변경 템플릿 전부)은 마지막 문장 끝(마침표 앞)에 붙인다.
# 처방에 복용 시점(예: "가슴 통증 시")이 있는데 문장에서 빠지지 않게 한다.
# 따로 문장을 만들면 문장 수가 늘어 경계 평가 난이도가 바뀌므로 기존 문장 안에 넣는다
TIMING_INLINE = " ({tm}복용)"
TIMING_LIST_TAIL = ", {tm}복용"

# 서술형 안의 목록형 줄 ("- " 뒤에 붙음)
LIST_TEMPLATES = {
    "new": "{drug} {dose} {freq} {tm}새로 시작",
    "maintain": "{drug} {dose} {freq} {tm}유지",
    "dose_change": "{drug} {what} {frm} → {to}{tail}",
    "drug_switch": "{pdrug} 대신 {same}{drug} {dose} {freq} {tm}복용",
    "stop": "{drug} 더 이상 처방하지 않음",
}

# 표형 두 형식: (방문 줄 앞, 방문 줄 뒤({dept}), 진단 줄({dx}), 머리줄, 열 순서, 구분 기호)
TABLE_STYLES = {
    "pipe": ("■ ", " / {dept}", "진단 / {dx}", "상태 | 약 | 용량 | 횟수 | 복용 시점",
             ("status", "drug", "dose", "freq", "timing"), " | "),
    "semicolon": ("방문일; ", "; {dept}", "진단; {dx}", "용량; 횟수; 복용 시점; 약; 상태",
                  ("dose", "freq", "timing", "drug", "status"), "; "),
}
TABLE_STATUS = {"new": "신규", "maintain": "유지", "dose_change": "용량 변경", "drug_switch": "약 교체", "stop": "중단"}


def format_date(iso: str, style: str) -> str:
    d = date.fromisoformat(iso)
    return DATE_FORMATS[style].format(y=d.year, m=d.month, d=d.day)


def _expr(freq: str, k: int) -> str:
    es = FREQ_EXPRS[freq]
    return es[k % len(es)]


def _names(template: str) -> set[str]:
    return {n for _, n, _, _ in string.Formatter().parse(template) if n}


def _fields(rng: random.Random, rx: dict, prev: dict | None, drugs: dict[str, dict]) -> tuple[dict[str, str], list]:
    """처방 하나짜리 템플릿(문장·목록형)에 넣을 값과 횟수 표현 후보.

    횟수 표현은 처방마다 형식 하나(k)를 골라 전후에 같이 쓴다."""
    k = rng.randrange(4)
    f = {"drug": rx["drug"], "dose": rx["dose"], "tm": f"{rx['timing']} " if rx["timing"] else "", "tail": ""}
    if rx["freq"]:
        f["freq"] = f["freq_n"] = _expr(rx["freq"], k)
    freqs = [f.get("freq")]  # 이 처방 문장에 들어갈 수 있는 횟수 표현 (span의 freq_expr 후보)
    if rx["status"] == "drug_switch":
        f["pdrug"] = prev["drug"]
        same = drugs[prev["drug_id"]]["drug_class"] == drugs[rx["drug_id"]]["drug_class"]
        f["same"] = "같은 계열인 " if same else ""
    elif rx["status"] == "dose_change":
        dose_ch, freq_ch = prev["dose"] != rx["dose"], prev["freq"] != rx["freq"]
        pf, cf = _expr(prev["freq"], k), _expr(rx["freq"], k)
        if dose_ch and freq_ch:
            f.update(what="용량과 복용 횟수", frm=f"{prev['dose']} {pf}", to=f"{rx['dose']} {cf}")
            direction, freqs = 0, [pf, cf]
        elif dose_ch:
            f.update(what="용량", frm=prev["dose"], to=rx["dose"], cur_freq=cf, tail=f" ({cf} 유지)")
            direction, freqs = _dose_value(rx["dose"]) - _dose_value(prev["dose"]), [cf]
        else:
            f.update(what="복용 횟수", frm=pf, to=cf)
            direction, freqs = FREQ_COUNT[rx["freq"]] - FREQ_COUNT[prev["freq"]], [pf, cf]
        f["verb_past"], f["verb_sino"] = (("늘렸다", "증량") if direction > 0 else
                                          ("줄였다", "감량") if direction < 0 else ("조정하였다", "조정"))
    return f, freqs


def _used_freqs(filled: str, *exprs: str | None) -> list[str]:
    """실제 문장에 들어간 횟수 표현 (span의 freq_expr)."""
    return list(dict.fromkeys(e for e in exprs if e and e in filled))


def _pair_fields(rng: random.Random, sents: list[str], a: dict, b: dict, status: str) -> dict[str, str]:
    f = {"verb": PAIR_VERB[status]}
    for i, rx in ((1, a), (2, b)):
        f.update({f"drug{i}": rx["drug"], f"dose{i}": rx["dose"], f"tm{i}": f"{rx['timing']} " if rx["timing"] else ""})
    if "{freq}" in " ".join(sents):  # 공통 속성: 두 처방의 freq/timing이 같을 때만 옴
        f["freq"], f["tm"] = _expr(a["freq"], rng.randrange(4)), f["tm1"]
    else:
        f["freq1"], f["freq2"] = _expr(a["freq"], rng.randrange(4)), _expr(b["freq"], rng.randrange(4))
    return f


# ===== 서술형 =====

def _date_sentence(doc: _Doc, vid: str, before: str, date_text: str, after: str) -> None:
    start = doc.add(before)[0]
    doc.date(vid, date_text)
    doc.add(after)
    doc.sentence(start, vid, [], "date")


def _diagnosis_sentence(doc: _Doc, vid: str, text: str) -> None:
    start, _ = doc.add(text)
    doc.sentence(start, vid, [], "diagnosis")


def _opener(doc: _Doc, rng: random.Random, v: dict, dx: list[str]) -> None:
    """방문 머리말: 날짜 먼저 / 날짜를 문장 중간에 / 진단 먼저·날짜 나중 중 하나."""
    vid, dept = v["visit_id"], v["department"]
    dtext = format_date(v["date"], rng.choice(list(DATE_FORMATS)))
    dxs = ", ".join(dx)
    style = rng.choice(["date_first", "date_mid", "dx_first"] if dx else ["date_first", "date_mid"])
    if style == "dx_first":
        _diagnosis_sentence(doc, vid, f"{dxs} 진단으로 내원.")
        doc.add(" ")
        _date_sentence(doc, vid, "진료일은 ", dtext, f"이며 {dept} 진료.")
        return
    if style == "date_first":
        _date_sentence(doc, vid, "", dtext, f" {dept} 진료.")
    else:
        _date_sentence(doc, vid, f"{dept}에서 ", dtext, "에 진료를 보았다.")
    if dx:
        doc.add(" ")
        _diagnosis_sentence(doc, vid, rng.choice([f"진단: {dxs}.", f"{dxs} 진단 하에 진료함."]))


def _list_block(doc: _Doc, rng: random.Random, v: dict, rx_by_id: dict, drugs: dict) -> None:
    """서술형 안의 목록형 줄: "처방 내용:" 다음 줄부터 처방 하나당 "- ..." 한 줄."""
    vid = v["visit_id"]
    doc.add("\n")
    start = doc.add("처방 내용:")[0]
    doc.sentence(start, vid, [], "header")
    for rx in v["prescriptions"]:
        tpl = LIST_TEMPLATES[rx["status"]]
        if rx["timing"] and "tm" not in _names(tpl):
            tpl += TIMING_LIST_TAIL
        f, freqs = _fields(rng, rx, rx_by_id.get(rx["previous_rx_id"]), drugs)
        names = _names(tpl)  # render_records._emit과 같은 prior_reference 기준
        flags = ["prior_reference"] if names & PRIOR_FIELDS and names <= PRIOR_FIELDS | NEUTRAL_FIELDS else []
        doc.add("\n")
        line_start = doc.add("- ")[0]
        filled = _josa(tpl.format(**f))
        start, end = doc.add(filled)
        doc.span(rx["rx_id"], vid, start, end, f"list_{rx['status']}", list(flags),
                 _used_freqs(filled, *freqs))
        doc.sentence(line_start, vid, [rx["rx_id"]], "prescription", flags)


def _sentence_block(doc: _Doc, rng: random.Random, v: dict, rx_by_id: dict, drugs: dict) -> None:
    """처방 문장들. 두 처방 묶음(다중 처방·공통 속성)은 render_records.py와 같은 방식으로 고른다."""
    vid = v["visit_id"]
    remaining = list(v["prescriptions"])
    while remaining:
        rx = remaining.pop(0)
        st = rx["status"]
        if st in PAIR_VERB:
            partners = [r for r in remaining if r["status"] == st]
            same = [r for r in partners if (r["freq"], r["timing"]) == (rx["freq"], rx["timing"])]
            shared = bool(same) and rng.random() < SHARED_RATE
            if shared or (partners and rng.random() < HARD_RATE):
                other = same[0] if shared else partners[0]
                remaining.remove(other)
                kind = "shared_attribute" if shared else "multi_rx_sentence"
                tid, sents = rng.choice(GEN_TEMPLATES[kind])
                f = _pair_fields(rng, sents, rx, other, st)
                used = _used_freqs(" ".join(sents).format(**f), f.get("freq"), f.get("freq1"), f.get("freq2"))
                _emit(doc, [rx, other], vid, tid, sents, f, [kind], used)
                continue
        tid, sents = rng.choice(GEN_TEMPLATES[st])
        f, freqs = _fields(rng, rx, rx_by_id.get(rx["previous_rx_id"]), drugs)
        if "cur_freq" in f and not any("{cur_freq}" in s for s in sents):
            sents = sents + [rng.choice(DOSE_ONLY_TAILS)]
        if rx["timing"] and not any("tm" in _names(s) for s in sents):
            assert sents[-1].endswith("."), f"{tid}: 마지막 문장이 마침표로 끝나야 복용 시점을 넣을 수 있음"
            sents = sents[:-1] + [sents[-1][:-1] + TIMING_INLINE + sents[-1][-1]]
        used = _used_freqs(" ".join(sents).format(**f), *freqs)
        _emit(doc, [rx], vid, tid, sents, f, [], used)


def render_narrative(patient: dict, drugs: dict, rx_by_id: dict, rng: random.Random) -> dict[str, Any]:
    doc = _Doc()
    for vi, v in enumerate(patient["visits"]):
        if vi:
            doc.add("\n")
        _opener(doc, rng, v, visit_diagnoses(v, drugs))
        if rng.random() < LIST_RATE:
            _list_block(doc, rng, v, rx_by_id, drugs)
        else:
            _sentence_block(doc, rng, v, rx_by_id, drugs)
    return doc.record(patient["patient_id"], "narrative")


# ===== 표형 =====

def render_table(patient: dict, drugs: dict, rx_by_id: dict, rng: random.Random) -> dict[str, Any]:
    """열 순서·구분 기호가 다른 새 표 형식. 문서 하나 안에서는 형식·날짜 형식·횟수 표현 형식을 하나로 맞춘다."""
    style = rng.choice(list(TABLE_STYLES))
    before, after, dx_line, header, columns, sep = TABLE_STYLES[style]
    date_style, k = rng.choice(list(DATE_FORMATS)), rng.randrange(4)
    doc = _Doc()
    for vi, v in enumerate(patient["visits"]):
        vid = v["visit_id"]
        if vi:
            doc.add("\n\n")
        _date_sentence(doc, vid, before, format_date(v["date"], date_style), after.format(dept=v["department"]))
        dx = visit_diagnoses(v, drugs)
        if dx:
            doc.add("\n")
            _diagnosis_sentence(doc, vid, dx_line.format(dx=", ".join(dx)))
        doc.add("\n")
        start = doc.add(header)[0]
        doc.sentence(start, vid, [], "header")
        for rx in v["prescriptions"]:
            st, prev = rx["status"], rx_by_id.get(rx["previous_rx_id"])
            col = {"status": TABLE_STATUS[st], "drug": rx["drug"], "dose": "-", "freq": "-", "timing": "-"}
            used = []
            if st != "stop":
                cf = _expr(rx["freq"], k)
                col.update(dose=rx["dose"], freq=cf, timing=rx["timing"] or "-")
                used = [cf]
                if st == "dose_change":
                    if prev["dose"] != rx["dose"]:
                        col["dose"] = f"{prev['dose']}→{rx['dose']}"
                    if prev["freq"] != rx["freq"]:
                        pf = _expr(prev["freq"], k)
                        col["freq"], used = f"{pf}→{cf}", [pf, cf]
                elif st == "drug_switch":
                    col["drug"] = f"{rx['drug']} ({prev['drug']} 대신)"
            doc.add("\n")
            start, end = doc.add(sep.join(col[c] for c in columns))
            doc.span(rx["rx_id"], vid, start, end, f"table_{style}", [], used)
            doc.sentence(start, vid, [rx["rx_id"]], "prescription")
    return doc.record(patient["patient_id"], "table")


def render_all(patients: list[dict], drugs: dict[str, dict], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)  # 이 파일 전용 난수
    records = []
    for p in patients:
        rx_by_id = {rx["rx_id"]: rx for v in p["visits"] for rx in v["prescriptions"]}
        for r in (render_table(p, drugs, rx_by_id, rng), render_narrative(p, drugs, rx_by_id, rng)):
            r["document_id"] += DOC_SUFFIX
            # _emit은 여러 문장 템플릿의 모든 문장 span에 같은 횟수 표현 목록을 붙인다.
            # 일반화 gold에는 그 span 원문에 실제로 들어간 표현만 남긴다 (예: "용량 25mg." → [])
            for s in r["spans"]:
                s["freq_expr"] = _used_freqs(r["text"][s["start"]:s["end"]], *s["freq_expr"])
            records.append(r)
    return records


# ===== 출력 =====

def _date_style(text: str) -> str:
    return "slash" if "/" in text else "dot_space" if ". " in text else "dot"


def summarize(records: list[dict]) -> str:
    lines = [f"문서 수: {len(records)} (" + ", ".join(
        f"{fmt} {sum(r['format'] == fmt for r in records)}" for fmt in ("table", "narrative")) + ")"]
    first, rx_freqs = {}, {}
    for r in records:
        for s in r["spans"]:
            key = (r["document_id"], s["rx_id"])
            first[key] = min(first.get(key, (s["start"], s["template_id"])), (s["start"], s["template_id"]))
            rx_freqs.setdefault(key, set()).update(s["freq_expr"])  # 처방 하나당 한 번만 센다 (span마다 다를 수 있음)
    freqs = Counter(e for es in rx_freqs.values() for e in es)
    tc = Counter(t for _, _, t in {(k[0], st, t) for k, (st, t) in first.items()})
    lines.append("template_id별 사용 횟수 (템플릿 적용 기준):")
    lines += [f"  - {t}: {tc[t]}" for t in sorted(tc)]
    held = [t for ts in TEMPLATES.values() for t, _, h in ts if h]
    lines.append("held_out 템플릿 사용: " + ", ".join(f"{t}={tc[t]}" for t in held))
    dates = Counter((r["format"], _date_style(r["text"][d["start"]:d["end"]])) for r in records for d in r["date_spans"])
    lines.append("날짜 형식별 개수: " + ", ".join(f"{f}/{s}={n}" for (f, s), n in sorted(dates.items())))
    lines.append("횟수 표현별 개수 (처방 기준): " + ", ".join(f"{e}={n}" for e, n in freqs.most_common()))
    narr = [s for r in records if r["format"] == "narrative" for s in r["sentences"]]
    fc = Counter(f for s in narr for f in s["flags"])
    lines.append("flag별 문장 수 (서술형): " + ", ".join(f"{f}={fc[f]}" for f in sorted(fc)))
    visits = Counter()
    for r in records:
        if r["format"] != "narrative":
            continue
        by_visit = {}
        for s in r["sentences"]:
            by_visit.setdefault(s["visit_id"], []).append(s["kind"])
        for kinds in by_visit.values():
            visits["진단 먼저" if kinds[0] == "diagnosis" else "날짜 먼저/중간"] += 1
            visits["목록형 줄" if "header" in kinds else "문장형"] += 1
    lines.append("서술형 방문 구조: " + ", ".join(f"{k}={n}" for k, n in sorted(visits.items())))
    return "\n".join(lines)


def main() -> None:
    with open(ROOT / "configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = cfg["paths"]
    drugs = load_drugs(ROOT / paths["drug_list"])
    test_ids = set(load_splits(str(ROOT / paths["splits_dir"]))["test"])
    with open(ROOT / paths["patients"], encoding="utf-8") as f:
        patients = [p for p in map(json.loads, filter(str.strip, f)) if p["patient_id"] in test_ids]

    records = render_all(patients, drugs, cfg["seed"])
    validate_rendered(records, patients, stop_words=STOP_WORDS, exact_dates=False)  # 날짜는 normalize_date로 비교

    write_jsonl(ROOT / paths["generalization_records"], ({k: r[k] for k in TEXT_KEYS} for r in records))
    write_jsonl(ROOT / paths["generalization_record_spans"], ({k: r[k] for k in SPAN_KEYS} for r in records))
    print(f"저장: {paths['generalization_records']}, {paths['generalization_record_spans']} "
          f"(test {len(patients)}명, 검사 통과)\n")
    print(summarize(records))


if __name__ == "__main__":
    main()
