"""
생성된 가상 환자 데이터(data/gold/, data/synthetic/)의 무결성을 검증하는 모듈.

- validate_patients(): 정답 JSON(docs/schemas.md 1장)이 생성 규칙과 제약을 지키는지 검사.
  generate_patients.py가 생성 직후 자동으로 호출하며, 하나라도 어기면 ValueError를 낸다.
- hard_cases(): 환자 한 명이 어떤 "어려운 사례"에 해당하는지 계산 (생성기와 요약에서 공통 사용).
- validate_rendered(): render_records.py·render_generalization.py가 만든 문서와 정답 위치(spans/date_spans/sentences)를 검사.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date
from typing import Any

from src.preprocess.normalize import normalize_date

STATUSES = {"new", "maintain", "dose_change", "drug_switch", "stop"}
THYROID_GROUPS = {"thyroid_hypo", "thyroid_hyper"}
HARD_CASES = ["dose_change", "drug_switch", "stop", "stop_or_switch", "poly4", "confusable", "freq_only"]
HARD_CASE_NAMES = {
    "dose_change": "dose_change 있음",
    "drug_switch": "drug_switch 있음",
    "stop": "stop 있음",
    "stop_or_switch": "stop 또는 drug_switch 있음 (모든 환자 필수)",
    "poly4": "한 방문 약 4개 이상",
    "confusable": "혼동 쌍(confusable_with)을 같은 방문에 함께 복용",
    "freq_only": "횟수만 바뀐 dose_change",
}


def _rx_index(patient: dict[str, Any]) -> dict[str, dict]:
    return {rx["rx_id"]: rx for v in patient["visits"] for rx in v["prescriptions"]}


def hard_cases(patient: dict[str, Any], drugs: dict[str, dict]) -> set[str]:
    """환자가 해당하는 어려운 사례 이름 집합 (HARD_CASES + "any_change")."""
    found = set()
    rx_by_id = _rx_index(patient)
    for v in patient["visits"]:
        active = [rx for rx in v["prescriptions"] if rx["status"] != "stop"]
        if len(active) >= 4:
            found.add("poly4")
        # 혼동 쌍은 같은 방문에 함께 복용 중(중단 제외)일 때만 센다
        names = {rx["drug"] for rx in active}
        if any(drugs[rx["drug_id"]]["confusable_with"] in names for rx in active):
            found.add("confusable")
        for rx in v["prescriptions"]:
            if rx["status"] in ("dose_change", "drug_switch", "stop"):
                found.update([rx["status"], "any_change"])
            if rx["status"] in ("drug_switch", "stop"):
                found.add("stop_or_switch")
            if rx["status"] == "dose_change":
                # previous_rx_id가 잘못된 경우는 validate_patient가 오류로 모으므로 여기서는 건너뛴다
                prev = rx_by_id.get(rx["previous_rx_id"])
                if prev and rx["dose"] == prev["dose"] and rx["freq"] != prev["freq"]:
                    found.add("freq_only")
    return found


def validate_patient(patient: dict[str, Any], drugs: dict[str, dict], end_date: date) -> list[str]:
    """환자 한 명을 검사해서 오류 메시지 리스트를 돌려준다 (문제 없으면 빈 리스트).

    end_date: 방문 날짜 상한 (configs/default.yaml의 data_end_date)
    """
    pid = patient["patient_id"]
    errors = []
    err = errors.append
    visits = patient["visits"]

    dates = [date.fromisoformat(v["date"]) for v in visits]
    if any(a >= b for a, b in zip(dates, dates[1:])):
        err(f"{pid}: 방문 날짜가 오름차순이 아님 {[v['date'] for v in visits]}")
    if any(d > end_date for d in dates):
        err(f"{pid}: data_end_date({end_date}) 이후 방문이 있음 {[v['date'] for v in visits]}")

    groups_ever = set()
    removed = set()
    prev_rx = {}  # 직전 방문의 rx_id -> rx
    for v in visits:
        vid = v["visit_id"]
        rxs = v["prescriptions"]
        ids = [rx["drug_id"] for rx in rxs]
        if len(ids) != len(set(ids)):
            err(f"{vid}: 같은 drug_id가 한 방문에 중복 {ids}")
        groups = [drugs[i]["exclusive_group"] for i in ids if drugs[i]["exclusive_group"]]
        if len(groups) != len(set(groups)):
            err(f"{vid}: 같은 exclusive_group 약이 한 방문에 동시 처방 {groups}")
        groups_ever.update(groups)

        for rx in rxs:
            rid, st, did = rx["rx_id"], rx["status"], rx["drug_id"]
            if rx["drug"] != drugs[did]["name"]:
                err(f"{rid}: drug 이름이 drug_id와 다름")
            if did in removed:
                err(f"{rid}: stop 또는 drug_switch로 빠진 약 {did}가 다시 등장")
            if st not in STATUSES:
                err(f"{rid}: 알 수 없는 status {st}")
                continue
            if st == "new":
                if rx["previous_rx_id"] is not None:
                    err(f"{rid}: new인데 previous_rx_id가 있음")
                continue
            prev = prev_rx.get(rx["previous_rx_id"])
            if prev is None or prev["status"] == "stop":
                err(f"{rid}: previous_rx_id {rx['previous_rx_id']}가 직전 방문의 유효한 처방이 아님")
                continue
            if st == "drug_switch":
                g = drugs[did]["exclusive_group"]
                if did == prev["drug_id"] or not g or g != drugs[prev["drug_id"]]["exclusive_group"]:
                    err(f"{rid}: drug_switch가 같은 그룹의 다른 약이 아님")
                removed.add(prev["drug_id"])  # 바꾸기 전 약은 이후 방문에 다시 나오면 안 됨
                continue
            if did != prev["drug_id"]:
                err(f"{rid}: {st}인데 이전 처방과 약이 다름")
            if st == "stop":
                if any(rx[k] is not None for k in ("dose", "freq", "timing", "days")):
                    err(f"{rid}: stop인데 dose/freq/timing/days가 null이 아님")
                removed.add(did)
            elif st == "dose_change" and (rx["dose"], rx["freq"]) == (prev["dose"], prev["freq"]):
                err(f"{rid}: dose_change인데 용량·횟수가 그대로")
            elif st == "maintain" and (rx["dose"], rx["freq"]) != (prev["dose"], prev["freq"]):
                err(f"{rid}: maintain인데 용량·횟수가 바뀜")
        # 직전 방문에서 복용 중이던 처방은 이번 방문에 후속 처방(maintain/dose_change/drug_switch/stop)이
        # 정확히 하나 있어야 한다 (기록 없이 사라지거나 이력이 두 갈래로 나뉘면 안 됨)
        refs = Counter(rx["previous_rx_id"] for rx in rxs if rx["previous_rx_id"] is not None)
        for prid, prx in prev_rx.items():
            if prx["status"] != "stop" and refs[prid] != 1:
                err(f"{vid}: 직전 처방 {prid}의 후속 처방이 {refs[prid]}개 (정확히 1개여야 함)")
        prev_rx = {rx["rx_id"]: rx for rx in rxs}

    if THYROID_GROUPS <= groups_ever:
        err(f"{pid}: thyroid_hypo와 thyroid_hyper 약이 같이 처방됨")
    cases = hard_cases(patient, drugs)
    if "any_change" not in cases:
        err(f"{pid}: maintain이 아닌 변화(dose_change/drug_switch/stop)가 한 번도 없음")
    if "stop_or_switch" not in cases:
        err(f"{pid}: stop 또는 drug_switch가 한 번도 없음")
    return errors


def validate_patients(patients: list[dict[str, Any]], drugs: dict[str, dict], end_date: date,
                      groups: list[dict] | None = None) -> None:
    """전체 환자를 검사하고, 오류가 하나라도 있으면 ValueError를 낸다.

    groups: configs/default.yaml의 patient_generation.groups. 주면 그룹 이름·인원·방문 횟수 범위도 검사한다.
    """
    errors = []
    if groups is not None:
        spec = {g["name"]: g for g in groups}
        n_by_group = Counter(p.get("group") for p in patients)
        for name, g in spec.items():
            if n_by_group[name] != g["n"]:
                errors.append(f"그룹 {name} 환자가 {n_by_group[name]}명 (설정 {g['n']}명)")
        for p in patients:
            g = spec.get(p.get("group"))
            if g is None:
                errors.append(f"{p['patient_id']}: 알 수 없는 그룹 {p.get('group')}")
            elif not g["visits"][0] <= len(p["visits"]) <= g["visits"][1]:
                errors.append(f"{p['patient_id']}: 방문 {len(p['visits'])}회가 그룹 {g['name']} 범위 {g['visits']} 밖")
    rx_ids = [rx["rx_id"] for p in patients for v in p["visits"] for rx in v["prescriptions"]]
    dup = [r for r, c in Counter(rx_ids).items() if c > 1]
    if dup:
        errors.append(f"rx_id 중복: {dup}")
    for p in patients:
        errors += validate_patient(p, drugs, end_date)
    need = min(2, len(patients))
    counts = Counter(c for p in patients for c in hard_cases(p, drugs))
    for c in HARD_CASES:
        if counts[c] < need:
            errors.append(f"어려운 사례 '{HARD_CASE_NAMES[c]}' 환자가 {counts[c]}명 (최소 {need}명)")
    if errors:
        raise ValueError("가상 환자 검사 실패:\n" + "\n".join(errors))


def summarize(patients: list[dict[str, Any]], drugs: dict[str, dict]) -> str:
    """환자 수, 방문 수, status별 개수, 방문당 약 개수 분포, 어려운 사례별 환자 수."""
    visits = [v for p in patients for v in p["visits"]]
    status = Counter(rx["status"] for v in visits for rx in v["prescriptions"])
    per_visit = Counter(sum(rx["status"] != "stop" for rx in v["prescriptions"]) for v in visits)
    hard = Counter(c for p in patients for c in hard_cases(p, drugs))
    by_group = {}
    for p in patients:
        by_group.setdefault(p.get("group"), []).append(len(p["visits"]))
    lines = [
        f"환자 수: {len(patients)}",
        "그룹별 환자 수(방문 횟수 최소~최대): " + ", ".join(
            f"{g}={len(v)}명({min(v)}~{max(v)}회)" for g, v in sorted(by_group.items(), key=lambda x: str(x[0]))),
        f"방문 수: {len(visits)}",
        "status별 개수: " + ", ".join(f"{s}={status[s]}" for s in
                                     ["new", "maintain", "dose_change", "drug_switch", "stop"]),
        "방문당 약 개수(stop 제외) 분포: " + ", ".join(f"{k}개={per_visit[k]}" for k in sorted(per_visit)),
        "어려운 사례별 환자 수:",
    ]
    lines += [f"  - {HARD_CASE_NAMES[c]}: {hard[c]}명" for c in HARD_CASES]
    return "\n".join(lines)


STOP_WORDS = ("중단", "처방하지 않았다")  # 중단 처방의 근거 문장에 들어가야 하는 표현 (기본값, 둘 중 하나)
SENTENCE_KINDS = {"date", "diagnosis", "header", "prescription"}
FLAGS = {"shared_attribute", "multi_rx_sentence", "prior_reference"}  # spans·sentences의 flags 값


def date_or_none(s: str) -> str | None:
    """날짜 span 문자열을 normalize_date로 'YYYY-MM-DD'로 바꾼다 (해석 못 하면 None). 일반화 생성·평가 검사가 같이 쓴다."""
    try:
        return normalize_date(s)
    except ValueError:
        return None


def _expected_date(iso: str, fmt: str) -> str:
    """render_records.py가 쓰는 날짜 형식 (표형 ISO, 서술형 "2024년 1월 5일"). 렌더러와 독립적으로 만든다."""
    d = date.fromisoformat(iso)
    return iso if fmt == "table" else f"{d.year}년 {d.month}월 {d.day}일"


def validate_rendered(records: list[dict[str, Any]], patients: list[dict[str, Any]],
                      stop_words: tuple[str, ...] = STOP_WORDS, exact_dates: bool = True) -> None:
    """render_records.py·render_generalization.py가 만든 문서와 정답 위치(spans/date_spans/sentences)를 검사.

    하나라도 어기면 ValueError를 낸다. 검사 항목:
    - 치환되지 않은 템플릿 조각("{", "(을)를" 등)이 남아 있지 않음
    - 모든 span/문장이 문서 범위 안에 있고, 문장은 겹치지 않고 순서대로 놓임
    - 모든 처방이 문서마다 span을 하나 이상 가지며, 그중 하나에 약 이름이 들어 있음
    - 중단(stop) 처방의 span에 stop_words 중 하나가 들어 있음 (기본: "중단" 또는 "처방하지 않았다")
    - 방문마다 날짜 span이 하나이고 정답 날짜를 가리킴. exact_dates=True(기본, render_records.py)면 정해진 형식
      (표형 ISO, 서술형 "2024년 1월 5일")과 정확히 같아야 하고, False(render_generalization.py)면 normalize_date로
      바꾼 값만 비교한다 (표기 형식은 따지지 않음)
    - 모든 처방 span이 같은 rx_id를 가진 prescription 문장 안에 들어 있음
    """
    errors = []
    err = errors.append
    by_pid = {p["patient_id"]: p for p in patients}
    for r in records:
        doc, text, p = r["document_id"], r["text"], by_pid[r["patient_id"]]
        if re.search(r"[{}]|\((을|은|으|과|이)\)", text):
            err(f"{doc}: 치환되지 않은 템플릿 조각이 남음")
        for s in r["spans"] + r["date_spans"] + r["sentences"]:
            if not 0 <= s["start"] < s["end"] <= len(text):
                err(f"{doc}: 범위 오류 {s}")
        sents = r["sentences"]
        if any(a["end"] > b["start"] for a, b in zip(sents, sents[1:])):
            err(f"{doc}: 문장이 겹치거나 순서가 어긋남")
        if any(s["kind"] not in SENTENCE_KINDS for s in sents):
            err(f"{doc}: 알 수 없는 문장 kind")
        if any(set(s["flags"]) - FLAGS for s in sents + r["spans"]):
            err(f"{doc}: 알 수 없는 flag")
        for s in r["spans"]:
            if not any(t["kind"] == "prescription" and s["rx_id"] in t["rx_ids"]
                       and t["start"] <= s["start"] and s["end"] <= t["end"] for t in sents):
                err(f"{doc}: {s['rx_id']} span이 해당 처방 문장 안에 없음")
        for v in p["visits"]:
            ds = [s for s in r["date_spans"] if s["visit_id"] == v["visit_id"]]
            got = text[ds[0]["start"]:ds[0]["end"]] if len(ds) == 1 else None
            ok = (got == _expected_date(v["date"], r["format"]) if exact_dates
                  else got is not None and date_or_none(got) == v["date"])
            if not ok:
                err(f"{doc}: {v['visit_id']} 날짜 span 오류")
            for rx in v["prescriptions"]:
                slices = [text[s["start"]:s["end"]] for s in r["spans"] if s["rx_id"] == rx["rx_id"]]
                if not any(rx["drug"] in t for t in slices):
                    err(f"{doc}: {rx['rx_id']}({rx['drug']}) span이 없거나 약 이름이 없음")
                if rx["status"] == "stop" and not any(w in t for t in slices for w in stop_words):
                    err(f"{doc}: {rx['rx_id']} 중단 표현({'/'.join(stop_words)})이 없음")
    if errors:
        raise ValueError("문서 검사 실패:\n" + "\n".join(errors))
