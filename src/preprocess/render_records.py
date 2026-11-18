"""
가상 환자 정답 JSON(data/gold/patients.jsonl)을 검색 대상이 되는 진료 기록 문서로 바꾸는 모듈.

- LLM 없이 템플릿과 난수(configs/default.yaml의 seed)만 사용한다.
- 환자 한 명당 문서 2개: 표형(table), 서술형(narrative). 방문은 날짜순으로 이어 붙인다.
- 문장을 만들면서 각 처방(rx_id)이 들어간 글자 위치(span)를 바로 기록한다 (문자열 검색 금지).
  start/end는 파이썬 문자열 인덱스(유니코드 코드포인트) 기준이며 end는 포함하지 않는다.
- 출력 (경로는 configs/default.yaml의 paths):
  - paths.records: 문서 본문만 (document_id, patient_id, format, text). 청킹·검색 코드는 이것만 읽는다.
  - paths.record_spans: 정답 위치 (spans, date_spans, sentences). 평가 코드와 A안 경계 라벨 생성만 읽는다.

주의: previous_rx_id는 이전 용량/이전 약 이름을 문장에 쓰기 위해서만 읽고, 출력에는 넣지 않는다.

실행: python -m src.preprocess.render_records [--show-spans P001]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
from collections import Counter
from datetime import date
from typing import Any

import yaml

from src.preprocess.generate_patients import ROOT, load_drugs, write_jsonl
from src.preprocess.validate_records import validate_rendered

TEXT_KEYS = ("document_id", "patient_id", "format", "text")
HARD_RATE = 0.11  # 처방 하나가 어려운 사례(두 처방 묶음)의 시작점이 될 확률 (짝이 없으면 실제 비율은 더 낮음)
STATUS_LABELS = {"new": "신규", "maintain": "유지", "dose_change": "용량 변경",
                 "drug_switch": "약 변경", "stop": "중단"}
FREQ_COUNT = {"1일 1회": 1, "1일 2회": 2, "1일 3회": 3, "필요시": 0}

# 횟수 표현: (문구, 명사형 여부). 명사형만 뒤에 조사("에서", "(으)로")를 붙일 수 있다.
# 앞의 두 개는 횟수끼리 형식이 맞춰져 있어서(1일 N회 / 하루 N번) 변경 문장의 전후에 같은 인덱스를 쓴다.
FREQ_EXPRS = {
    "1일 1회": [("1일 1회", True), ("하루 한 번", True), ("하루 1번", True)],
    "1일 2회": [("1일 2회", True), ("하루 두 번", True), ("아침저녁으로", False)],
    "1일 3회": [("1일 3회", True), ("하루 세 번", True), ("하루 3번", True)],
    "필요시": [("필요시", True), ("필요 시", True), ("필요할 때", False)],
}

# status별 템플릿: (template_id, 문장 리스트, held_out). 문장마다 span이 하나씩 생긴다.
# {freq}는 아무 횟수 표현, {freq_n}은 명사형 횟수 표현만 들어간다. "(을)를" 같은 조사는 _josa()가 고른다.
TEMPLATES = {
    "new": [
        ("new_1", ["{drug} {dose}(을)를 {freq} {tm}복용하도록 처방하였다."], False),
        ("new_2", ["{drug} {dose}, {freq} {tm}복용으로 새로 시작하였다."], False),
        ("new_3", ["{drug}(을)를 새로 추가하였다.", "용량은 {dose}이며 {freq} {tm}복용한다."], False),
        ("new_4", ["{dose} 용량의 {drug}(을)를 {freq} {tm}복용하도록 신규 처방하였다."], True),
    ],
    "maintain": [
        ("maintain_1", ["{drug}(은)는 기존과 같이 {dose} {freq_n}(으)로 유지하였다."], False),
        ("maintain_2", ["{drug}(은)는 이전 처방대로 {dose} {freq} {tm}복용을 계속하기로 하였다."], False),
        ("maintain_3", ["{drug}(은)는 변경 없이 {dose} {freq} {tm}복용을 유지하였다."], False),
        ("maintain_4", ["{drug} {dose}(은)는 효과가 안정적이어서 {freq} 그대로 계속 복용하도록 하였다."], True),
    ],
    "dose_change": [
        ("dose_change_1", ["{drug} {what}(을)를 {frm}에서 {to}(으)로 {verb_past}."], False),
        ("dose_change_2", ["{drug}(은)는 {frm}에서 {to}(으)로 {verb_sino}하였다."], False),
        ("dose_change_3", ["{drug}(은)는 {to}(으)로 {verb_sino}하였다.", "이전에는 {frm} 복용하였다."], False),
        ("dose_change_4", ["{drug}의 {what}(을)를 {to}(으)로 변경하였다(기존 {frm})."], True),
    ],
    "drug_switch": [
        ("drug_switch_1", ["{pdrug}(을)를 중단하고 {same}{drug} {dose} {freq_n}(으)로 변경하였다."], False),
        ("drug_switch_2", ["{pdrug} 대신 {same}{drug}(으)로 변경하였다.",
                           "{drug}(은)는 {dose}(을)를 {freq} {tm}복용한다."], False),
        ("drug_switch_3", ["{pdrug}에서 {same}{drug} {dose}(으)로 변경하였다.",
                           "{freq} {tm}복용하도록 안내하였다."], False),
        ("drug_switch_4", ["{pdrug} 복용을 끝내고 {same}{drug} {dose}(을)를 {freq} {tm}복용하도록 변경하였다."], True),
    ],
    # 중단 문장에는 반드시 "중단" 또는 "처방하지 않았다"가 들어간다 (validate_rendered가 검사)
    "stop": [
        ("stop_1", ["{drug}(은)는 중단하였다."], False),
        ("stop_2", ["{drug} 복용을 중단하도록 하였다."], False),
        ("stop_3", ["{drug}(은)는 이번 방문부터 처방하지 않았다."], False),
        ("stop_4", ["{drug}(은)는 이번 방문에서 복용을 중단하기로 하였다."], True),
    ],
    # 어려운 사례: 같은 status(new/maintain) 두 처방을 묶는다. 모든 문장이 두 처방의 span이 된다.
    "shared_attribute": [
        ("shared_1", ["{drug1} {dose1}(과)와 {drug2} {dose2}(을)를 {verb}.", "두 약 모두 {freq} {tm}복용한다."], False),
        ("shared_2", ["{drug1} {dose1}, {drug2} {dose2}(을)를 함께 {verb}.",
                      "두 약은 모두 {freq} {tm}복용하도록 하였다."], False),
        ("shared_3", ["{drug1}(과)와 {drug2}(을)를 {verb}.",
                      "용량은 각각 {dose1}, {dose2}이며 둘 다 {freq} {tm}복용한다."], True),
    ],
    "multi_rx_sentence": [
        ("multi_1", ["{drug1} {dose1}(을)를 {freq1} {tm1}복용, {drug2} {dose2}(을)를 {freq2} {tm2}복용하도록 각각 {verb}."], False),
        ("multi_2", ["{drug1} {dose1} {freq1} {tm1}복용과 {drug2} {dose2} {freq2} {tm2}복용을 각각 {verb}."], False),
        ("multi_3", ["{drug1}(은)는 {dose1} {freq1} {tm1}복용으로, {drug2}(은)는 {dose2} {freq2} {tm2}복용으로 {verb}."], True),
    ],
}
PAIR_VERB = {"new": "처방하였다", "maintain": "유지하였다"}
PAIR_FLAGS = {"shared_attribute", "multi_rx_sentence"}  # 두 처방 묶음 템플릿의 flag
# 문장 종류 판별용 필드. 이전 값 필드가 하나 이상 있고, 나머지는 모두 중립 필드인 문장 = prior_reference
# (템플릿 이름이 아니라 문장에 들어간 필드로 판별하므로 held_out 템플릿에도 똑같이 붙는다)
# 이전+현재 값을 한 문장에 쓰면 일반 처방 문장으로 둔다 (팀 결정). 새 필드는 기본적으로 현재 값 취급
PRIOR_FIELDS = {"frm", "pdrug"}
NEUTRAL_FIELDS = {"what"}  # "용량", "복용 횟수" 같은 항목 이름만 들어가는 필드
DOSE_ONLY_TAIL = "{cur_freq} 복용은 그대로 유지한다."  # 용량만 바뀐 경우 현재 횟수를 알려 주는 꼬리 문장


def _jong(ch: str) -> int:
    """마지막 글자의 받침 번호 (없으면 0). mg/mcg처럼 'g'로 끝나면 '그램'의 ㅁ 받침(16)으로 본다."""
    if "가" <= ch <= "힣":
        return (ord(ch) - 0xAC00) % 28
    return 16 if ch in "gG" else 0


def _josa(s: str) -> str:
    """'(을)를', '(은)는', '(으)로', '(과)와', '(이)가'를 앞 글자 받침에 맞게 하나로 고른다."""
    def pick(m):
        ch, a, b = m.groups()
        j = _jong(ch)
        if a == "으":  # ㄹ 받침 뒤에는 '로'
            return ch + ("으로" if j and j != 8 else "로")
        return ch + (a if j else b)
    return re.sub(r"(\S)\((을|은|으|과|이)\)(를|는|로|와|가)", pick, s)


def korean_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.year}년 {d.month}월 {d.day}일"


def _dose_value(dose: str) -> float:
    return float(re.match(r"[\d.]+", dose).group())


def visit_diagnoses(visit: dict, drugs: dict[str, dict]) -> list[str]:
    """방문 진단 필드가 있으면 그대로, 없으면 처방약(중단 제외) disease의 '·' 앞 첫 값을 중복 없이."""
    if visit.get("diagnoses"):
        return visit["diagnoses"]
    return list(dict.fromkeys(drugs[rx["drug_id"]]["disease"].split("·")[0]
                              for rx in visit["prescriptions"] if rx["status"] != "stop"))


class _Doc:
    """텍스트를 이어 붙이면서 span·문장 위치를 바로 기록하는 버퍼."""

    def __init__(self):
        self.parts, self.pos = [], 0
        self.spans, self.date_spans, self.sentences = [], [], []

    def add(self, text: str) -> tuple[int, int]:
        start = self.pos
        self.parts.append(text)
        self.pos += len(text)
        return start, self.pos

    def sentence(self, start: int, visit_id: str, rx_ids: list[str], kind: str, flags=()) -> None:
        """start부터 현재 위치까지를 문장(표형은 줄) 하나로 기록. kind: date/diagnosis/header/prescription"""
        self.sentences.append({"start": start, "end": self.pos, "visit_id": visit_id,
                               "rx_ids": rx_ids, "kind": kind, "flags": list(flags)})

    def date(self, visit_id: str, text: str) -> None:
        start, end = self.add(text)
        self.date_spans.append({"visit_id": visit_id, "start": start, "end": end})

    def span(self, rx_id, visit_id, start, end, template_id, flags, freq_expr):
        self.spans.append({"rx_id": rx_id, "visit_id": visit_id, "start": start, "end": end,
                           "template_id": template_id, "flags": flags, "freq_expr": freq_expr})

    def record(self, patient_id: str, fmt: str) -> dict[str, Any]:
        return {"document_id": f"{patient_id}-{fmt}", "patient_id": patient_id, "format": fmt,
                "text": "".join(self.parts), "spans": self.spans, "date_spans": self.date_spans,
                "sentences": self.sentences}


# ===== 표형 =====

def render_table(patient: dict, drugs: dict[str, dict], rx_by_id: dict[str, dict]) -> dict[str, Any]:
    doc = _Doc()
    for vi, v in enumerate(patient["visits"]):
        vid = v["visit_id"]
        if vi:
            doc.add("\n\n")
        start = doc.add("진료일: ")[0]
        doc.date(vid, v["date"])
        doc.add(f" ({v['department']})")
        doc.sentence(start, vid, [], "date")
        dx = visit_diagnoses(v, drugs)
        if dx:  # 진단이 없으면 진단 줄을 쓰지 않는다
            doc.add("\n")
            start = doc.add(f"진단: {', '.join(dx)}")[0]
            doc.sentence(start, vid, [], "diagnosis")
        doc.add("\n")
        start = doc.add("처방:")[0]
        doc.sentence(start, vid, [], "header")
        for rx in v["prescriptions"]:
            st = rx["status"]
            prev = rx_by_id.get(rx["previous_rx_id"])
            freq_expr = []
            if st == "stop":
                body = rx["drug"]
            else:
                dose, freq = rx["dose"], rx["freq"]
                freq_expr = [freq]
                name = rx["drug"]
                if st == "dose_change":
                    if prev["dose"] != dose:
                        dose = f"{prev['dose']} → {dose}"
                    if prev["freq"] != freq:
                        freq, freq_expr = f"{prev['freq']} → {freq}", [prev["freq"], freq]
                elif st == "drug_switch":
                    name = f"{prev['drug']} → {name}"
                body = ", ".join(x for x in (f"{name} {dose}", freq, rx["timing"]) if x)
            doc.add("\n")
            line_start = doc.add("- ")[0]
            start, end = doc.add(f"{body} [{STATUS_LABELS[st]}]")
            doc.span(rx["rx_id"], vid, start, end, "table", [], freq_expr)
            doc.sentence(line_start, vid, [rx["rx_id"]], "prescription")
    return doc.record(patient["patient_id"], "table")


# ===== 서술형 =====

def _pick_freq(rng: random.Random, freq: str, nominal: bool) -> str:
    return rng.choice([t for t, n in FREQ_EXPRS[freq] if n or not nominal])


def _choose(rng: random.Random, kind: str, include_held_out: bool):
    return rng.choice([t for t in TEMPLATES[kind] if include_held_out or not t[2]])


def _single_fields(rng, sents, rx, prev, drugs) -> tuple[dict, list[str], list[str]]:
    """처방 하나짜리 템플릿에 넣을 값, 실제로 쓴 횟수 표현 목록, (꼬리 문장이 붙었을 수 있는) 문장 리스트."""
    text = " ".join(sents)
    f = {"drug": rx["drug"], "dose": rx["dose"], "tm": f"{rx['timing']} " if rx["timing"] else ""}
    used = []
    if "{freq" in text:
        f["freq"] = f["freq_n"] = _pick_freq(rng, rx["freq"], "{freq_n}" in text)
        used = [f["freq"]]
    if rx["status"] == "drug_switch":
        f["pdrug"] = prev["drug"]
        same = drugs[prev["drug_id"]]["drug_class"] == drugs[rx["drug_id"]]["drug_class"]
        f["same"] = "같은 계열인 " if same else ""
    elif rx["status"] == "dose_change":
        dose_ch, freq_ch = prev["dose"] != rx["dose"], prev["freq"] != rx["freq"]
        k = rng.choice([0, 1])  # 전후 횟수 표현 형식을 맞춤 (1일 N회 / 하루 N번)
        pf, cf = FREQ_EXPRS[prev["freq"]][k][0], FREQ_EXPRS[rx["freq"]][k][0]
        if dose_ch and freq_ch:
            f.update(what="용량과 복용 횟수", frm=f"{prev['dose']} {pf}", to=f"{rx['dose']} {cf}")
            direction, used = 0, [pf, cf]
        elif dose_ch:
            f.update(what="용량", frm=prev["dose"], to=rx["dose"], cur_freq=cf)
            direction, used = _dose_value(rx["dose"]) - _dose_value(prev["dose"]), [cf]
            sents = sents + [DOSE_ONLY_TAIL]
        else:
            f.update(what="복용 횟수", frm=pf, to=cf)
            direction, used = FREQ_COUNT[rx["freq"]] - FREQ_COUNT[prev["freq"]], [pf, cf]
        f["verb_past"], f["verb_sino"] = (("늘렸다", "증량") if direction > 0 else
                                          ("줄였다", "감량") if direction < 0 else ("조정하였다", "조정"))
    return f, used, sents


def _pair_fields(rng, sents, a, b, status) -> tuple[dict, list[str]]:
    f = {"verb": PAIR_VERB[status]}
    for i, rx in ((1, a), (2, b)):
        f.update({f"drug{i}": rx["drug"], f"dose{i}": rx["dose"], f"tm{i}": f"{rx['timing']} " if rx["timing"] else ""})
    if "{freq}" in " ".join(sents):  # 공통 속성: 두 처방의 freq/timing이 같다는 것이 보장된 경우에만 옴
        f["freq"], f["tm"] = _pick_freq(rng, a["freq"], False), f["tm1"]
        return f, [f["freq"]]
    f["freq1"], f["freq2"] = _pick_freq(rng, a["freq"], False), _pick_freq(rng, b["freq"], False)
    return f, [f["freq1"], f["freq2"]]


def _emit(doc: _Doc, rxs: list[dict], visit_id: str, tid: str, sents: list[str], fields: dict,
          flags: list[str], used: list[str]) -> None:
    """문장을 하나씩 붙이면서 문장마다 묶인 모든 처방의 span과 문장 위치를 기록."""
    rx_ids = [rx["rx_id"] for rx in rxs]
    for s in sents:
        names = {n for _, n, _, _ in string.Formatter().parse(s) if n}
        fl = flags + (["prior_reference"] if names & PRIOR_FIELDS and names <= PRIOR_FIELDS | NEUTRAL_FIELDS else [])
        doc.add(" ")
        start, end = doc.add(_josa(s.format(**fields)))
        doc.sentence(start, visit_id, rx_ids, "prescription", fl)
        for rid in rx_ids:
            doc.span(rid, visit_id, start, end, tid, list(fl), list(used))


def render_narrative(patient: dict, drugs: dict[str, dict], rx_by_id: dict[str, dict],
                     rng: random.Random, include_held_out: bool = False) -> dict[str, Any]:
    """include_held_out=False면 held_out 템플릿은 쓰지 않는다 (나중에 Test 전용으로 켬)."""
    doc = _Doc()
    for vi, v in enumerate(patient["visits"]):
        vid = v["visit_id"]
        if vi:
            doc.add("\n")
        start = doc.pos
        doc.date(vid, korean_date(v["date"]))
        doc.add(f" {v['department']} 진료.")
        doc.sentence(start, vid, [], "date")
        dx = visit_diagnoses(v, drugs)
        if dx:  # 진단이 없으면 "진단은 이다." 같은 빈 문장을 만들지 않는다
            doc.add(" ")
            start = doc.add(f"진단은 {', '.join(dx)}이다.")[0]
            doc.sentence(start, vid, [], "diagnosis")

        remaining = list(v["prescriptions"])
        while remaining:
            rx = remaining.pop(0)
            st = rx["status"]
            if st in PAIR_VERB and rng.random() < HARD_RATE:
                partners = [r for r in remaining if r["status"] == st]
                if partners:
                    # 횟수·복용 시점이 실제로 같은 짝이 있으면 절반은 공통 속성 문장으로 만든다
                    same = [r for r in partners if (r["freq"], r["timing"]) == (rx["freq"], rx["timing"])]
                    shared = bool(same) and rng.random() < 0.5
                    other = same[0] if shared else partners[0]
                    remaining.remove(other)
                    kind = "shared_attribute" if shared else "multi_rx_sentence"
                    tid, sents, _ = _choose(rng, kind, include_held_out)
                    fields, used = _pair_fields(rng, sents, rx, other, st)
                    _emit(doc, [rx, other], vid, tid, sents, fields, [kind], used)
                    continue
            tid, sents, _ = _choose(rng, st, include_held_out)
            fields, used, sents = _single_fields(rng, sents, rx, rx_by_id.get(rx["previous_rx_id"]), drugs)
            _emit(doc, [rx], vid, tid, sents, fields, [], used)
    return doc.record(patient["patient_id"], "narrative")


def render_all(patients: list[dict], drugs: dict[str, dict], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records = []
    for p in patients:
        rx_by_id = {rx["rx_id"]: rx for v in p["visits"] for rx in v["prescriptions"]}
        records.append(render_table(p, drugs, rx_by_id))
        records.append(render_narrative(p, drugs, rx_by_id, rng))
    return records


# ===== 출력 =====

def mark_spans(record: dict) -> str:
    """span 구간을 [[ ]]로 감싼 텍스트 (같은 구간은 한 번만 감쌈)."""
    text = record["text"]
    inserts = []
    for s, e in sorted({(s["start"], s["end"]) for s in record["spans"]}):
        inserts += [(s, 1, "[["), (e, 0, "]]")]
    out, last = [], 0
    for pos, _, mark in sorted(inserts):
        out += [text[last:pos], mark]
        last = pos
    return "".join(out + [text[last:]])


def summarize(records: list[dict]) -> str:
    lines = [f"문서 수: {len(records)}"]
    for fmt in ("table", "narrative"):
        rs = [r for r in records if r["format"] == fmt]
        avg = sum(len(r["text"]) for r in rs) / len(rs) if rs else 0.0
        lines.append(f"{fmt} 평균 길이: {avg:.1f}자 ({len(rs)}개)")
    # template_id 사용 횟수 = 템플릿 적용 횟수 (여러 문장·두 처방 묶음도 1번). 처방의 첫 span 위치로 묶는다
    first = {}
    for r in records:
        for s in r["spans"]:
            key = (r["document_id"], s["rx_id"])
            first[key] = min(first.get(key, (s["start"], s["template_id"])), (s["start"], s["template_id"]))
    tc = Counter(t for _, _, t in {(k[0], st, t) for k, (st, t) in first.items()})
    lines.append("template_id별 사용 횟수:")
    lines += [f"  - {t}: {tc[t]}" for t in sorted(tc)]
    narr = [r for r in records if r["format"] == "narrative"]
    rx_flags = {}  # 처방 하나의 여러 문장 span flags를 합친다 (문장마다 다를 수 있음)
    for r in narr:
        for s in r["spans"]:
            rx_flags.setdefault((r["document_id"], s["rx_id"]), set()).update(s["flags"])
    fc = Counter(f for flags in rx_flags.values() for f in flags)
    lines.append("flags별 개수 (처방 기준): " + (", ".join(f"{f}={fc[f]}" for f in sorted(fc)) or "없음"))
    hard = sum(1 for f in rx_flags.values() if f & PAIR_FLAGS)  # 두 처방 묶음에 들어간 처방 비율 (묶음 하나 = 처방 2개, HARD_RATE와 직접 비교 불가)
    ratio = hard / len(rx_flags) if rx_flags else 0.0
    lines.append(f"서술형 처방 중 두 처방 묶음 비율: {hard}/{len(rx_flags)} = {ratio:.1%}")
    held = [t for ts in TEMPLATES.values() for t, _, h in ts if h]
    lines.append(f"held_out 템플릿(미사용): {', '.join(held)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="정답 JSON을 진료 기록 문서로 변환")
    parser.add_argument("--show-spans", metavar="PATIENT_ID", action="append", default=[],
                        help="이 환자의 표형·서술형 문서를 span을 [[ ]]로 감싸 출력 (여러 번 지정 가능)")
    args = parser.parse_args()

    with open(ROOT / "configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = cfg["paths"]
    drugs = load_drugs(ROOT / paths["drug_list"])
    with open(ROOT / paths["patients"], encoding="utf-8") as f:
        patients = [json.loads(line) for line in f if line.strip()]

    records = render_all(patients, drugs, cfg["seed"])
    validate_rendered(records, patients)

    write_jsonl(ROOT / paths["records"], ({k: r[k] for k in TEXT_KEYS} for r in records))
    write_jsonl(ROOT / paths["record_spans"],
                ({k: r[k] for k in ("document_id", "patient_id", "format", "spans", "date_spans", "sentences")}
                 for r in records))
    print(f"저장: {paths['records']}, {paths['record_spans']} (검사 통과)\n")
    for r in records:
        if r["patient_id"] in args.show_spans:
            print(f"===== {r['document_id']} =====\n{mark_spans(r)}\n")
    missing = set(args.show_spans) - {r["patient_id"] for r in records}
    if missing:
        print(f"--show-spans: 없는 환자 {sorted(missing)}\n")
    print(summarize(records))


if __name__ == "__main__":
    main()
