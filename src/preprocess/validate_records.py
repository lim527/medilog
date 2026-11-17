"""
생성된 가상 환자 데이터(data/gold/, data/synthetic/)의 무결성을 검증하는 모듈.

- validate_patients(): 정답 JSON(docs/schemas.md 1장)이 생성 규칙과 제약을 지키는지 검사.
  generate_patients.py가 생성 직후 자동으로 호출하며, 하나라도 어기면 ValueError를 낸다.
- hard_cases(): 환자 한 명이 어떤 "어려운 사례"에 해당하는지 계산 (생성기와 요약에서 공통 사용).
"""

from __future__ import annotations

from collections import Counter
from datetime import date
from typing import Any

STATUSES = {"new", "maintain", "dose_change", "drug_switch", "stop"}
THYROID_GROUPS = {"thyroid_hypo", "thyroid_hyper"}
HARD_CASES = ["dose_change", "drug_switch", "stop", "poly4", "confusable", "freq_only"]
HARD_CASE_NAMES = {
    "dose_change": "dose_change 있음",
    "drug_switch": "drug_switch 있음",
    "stop": "stop 있음",
    "poly4": "한 방문 약 4개 이상",
    "confusable": "혼동 쌍(confusable_with) 동시 보유",
    "freq_only": "횟수만 바뀐 dose_change",
}


def _rx_index(patient: dict[str, Any]) -> dict[str, dict]:
    return {rx["rx_id"]: rx for v in patient["visits"] for rx in v["prescriptions"]}


def hard_cases(patient: dict[str, Any], drugs: dict[str, dict]) -> set[str]:
    """환자가 해당하는 어려운 사례 이름 집합 (HARD_CASES + "any_change")."""
    found = set()
    rx_by_id = _rx_index(patient)
    names = set()
    for v in patient["visits"]:
        active = [rx for rx in v["prescriptions"] if rx["status"] != "stop"]
        if len(active) >= 4:
            found.add("poly4")
        for rx in v["prescriptions"]:
            names.add(rx["drug"])
            if rx["status"] in ("dose_change", "drug_switch", "stop"):
                found.update([rx["status"], "any_change"])
            if rx["status"] == "dose_change":
                prev = rx_by_id[rx["previous_rx_id"]]
                if rx["dose"] == prev["dose"] and rx["freq"] != prev["freq"]:
                    found.add("freq_only")
    if any(drugs[d]["confusable_with"] in names for d in drugs if drugs[d]["name"] in names):
        found.add("confusable")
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
    stopped = set()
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
            if did in stopped:
                err(f"{rid}: stop한 약 {did}가 다시 등장")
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
                continue
            if did != prev["drug_id"]:
                err(f"{rid}: {st}인데 이전 처방과 약이 다름")
            if st == "stop":
                if any(rx[k] is not None for k in ("dose", "freq", "timing", "days")):
                    err(f"{rid}: stop인데 dose/freq/timing/days가 null이 아님")
                stopped.add(did)
            elif st == "dose_change" and (rx["dose"], rx["freq"]) == (prev["dose"], prev["freq"]):
                err(f"{rid}: dose_change인데 용량·횟수가 그대로")
            elif st == "maintain" and (rx["dose"], rx["freq"]) != (prev["dose"], prev["freq"]):
                err(f"{rid}: maintain인데 용량·횟수가 바뀜")
        prev_rx = {rx["rx_id"]: rx for rx in rxs}

    if THYROID_GROUPS <= groups_ever:
        err(f"{pid}: thyroid_hypo와 thyroid_hyper 약이 같이 처방됨")
    if "any_change" not in hard_cases(patient, drugs):
        err(f"{pid}: maintain이 아닌 변화(dose_change/drug_switch/stop)가 한 번도 없음")
    return errors


def validate_patients(patients: list[dict[str, Any]], drugs: dict[str, dict], end_date: date) -> None:
    """전체 환자를 검사하고, 오류가 하나라도 있으면 ValueError를 낸다."""
    errors = []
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
    lines = [
        f"환자 수: {len(patients)}",
        f"방문 수: {len(visits)}",
        "status별 개수: " + ", ".join(f"{s}={status[s]}" for s in
                                     ["new", "maintain", "dose_change", "drug_switch", "stop"]),
        "방문당 약 개수(stop 제외) 분포: " + ", ".join(f"{k}개={per_visit[k]}" for k in sorted(per_visit)),
        "어려운 사례별 환자 수:",
    ]
    lines += [f"  - {HARD_CASE_NAMES[c]}: {hard[c]}명" for c in HARD_CASES]
    return "\n".join(lines)


def validate_document_offsets(document_text: str, offsets: dict[str, Any]) -> list[str]:
    """render_records.py가 만든 오프셋이 실제 문서 텍스트와 일치하는지 검증.

    입력:
        document_text: 렌더링된 문서 전체 텍스트
        offsets: {rx_id: {"start": int, "end": int}} 형태의 매핑
    출력: 오류 메시지 리스트 (예: "start/end가 문서 범위를 벗어남")
    """
    raise NotImplementedError  # TODO: document_text[start:end]가 기대값과 일치하는지 확인


def validate_all(gold_dir: str, synthetic_dir: str) -> dict[str, list[str]]:
    """data/gold/, data/synthetic/ 전체에 대해 위 검증 함수들을 일괄 실행.

    입력: gold_dir, synthetic_dir 경로 (configs/default.yaml 참조)
    출력: {patient_id: [오류 메시지, ...]} 형태의 dict (오류 없는 환자는 포함 안 함)
    """
    raise NotImplementedError  # TODO: 파일 목록 순회 + 위 검증 함수 호출 + 결과 집계
