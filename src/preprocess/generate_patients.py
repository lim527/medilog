"""
가상 환자 정답 JSON 생성 모듈.

LLM 없이 규칙과 난수만으로 가상 환자의 방문/처방 이력을 만든다.
- 약 정보: configs/drug_list.csv (paths.drug_list)만 사용
- 생성 설정: configs/default.yaml의 patient_generation (그룹별 인원·방문 횟수, 방문 간격, 상태 전이 확률 등)
- 시드: configs/default.yaml의 seed(42)
- 출력: docs/schemas.md 1장 스키마 + 환자별 group, data/gold/patients.jsonl (한 줄에 환자 한 명)
  group은 정답 파일에만 남는다 (render_records.py는 문서 본문에 넣지 않음).
생성 직후 validate_records.validate_patients()로 자동 검사하고 요약을 출력한다.

실행: python -m src.preprocess.generate_patients
"""

from __future__ import annotations

import csv
import json
import random
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml

from src.preprocess.validate_records import hard_cases, summarize, validate_patients

ROOT = Path(__file__).resolve().parents[2]
FREQ_LABELS = {"1": "1일 1회", "2": "1일 2회", "3": "1일 3회", "PRN": "필요시"}
DAYS = [28, 30, 56, 90]
THYROID_OTHER = {"thyroid_hypo": "thyroid_hyper", "thyroid_hyper": "thyroid_hypo"}
MAX_TRIES = 10000


def write_jsonl(path: Path, rows) -> None:
    """한 줄에 JSON 하나씩 저장. 상위 폴더를 만들고, OS와 상관없이 줄바꿈은 LF로 통일한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_drugs(path: Path) -> dict[str, dict]:
    """drug_list.csv를 {drug_id: 행} 으로 읽는다. doses/freq_options는 리스트로 바꾼다."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["doses"] = r["doses"].split("|")
        r["freq_options"] = r["freq_options"].split("|")
    return {r["drug_id"]: r for r in rows}


def generate_patient(pid: str, group: dict, rng: random.Random, drugs: dict[str, dict],
                     forced: list[str], poly: bool, end_date, gen: dict) -> dict[str, Any]:
    """환자 한 명의 전체 방문 기록을 만든다.

    group: patient_generation.groups의 한 항목 (name, visits=[최소, 최대])
    forced: 첫 방문에 반드시 넣을 drug_id 목록, poly: 첫 방문을 다제 처방(gen["poly_rx"])으로 만들지 여부
    end_date: 마지막 방문일의 상한 (configs/default.yaml의 data_end_date)
    gen: configs/default.yaml의 patient_generation
    """
    first_day, last_day = gen["first_visit_range"]
    n_visits = rng.randint(*group["visits"])
    gaps = [rng.randint(*gen["visit_gap_days"]) for _ in range(n_visits - 1)]
    # 마지막 방문이 end_date를 넘지 않도록 첫 진료일 상한을 당긴다 (필요하면 하한도 같이 당김)
    latest = min(last_day, end_date - timedelta(days=sum(gaps)))
    earliest = min(first_day, latest)
    day = earliest + timedelta(days=rng.randint(0, (latest - earliest).days))
    banned = set()      # stop 또는 drug_switch로 빠진 약 (다시 쓰지 않음)
    groups_ever = set()  # 이 환자에게 나온 exclusive_group (갑상선 제약용)
    visits, prev = [], []

    for vi in range(1, n_visits + 1):
        vid = f"{pid}-V{vi}"
        rxs = []

        def ok(d):
            g = d["exclusive_group"]
            return (d["drug_id"] not in banned
                    and all(rx["drug_id"] != d["drug_id"] for rx in rxs)
                    and not (g and any(drugs[rx["drug_id"]]["exclusive_group"] == g for rx in rxs))
                    and THYROID_OTHER.get(g) not in groups_ever)

        def add(d, status, prev_rx=None, dose=None, freq=None, days=None):
            stop = status == "stop"
            prn = d["freq_options"] == ["PRN"]
            rxs.append({
                "rx_id": f"{vid}-R{len(rxs) + 1}",
                "drug_id": d["drug_id"],
                "drug": d["name"],
                "dose": None if stop else dose or rng.choice(d["doses"]),
                "freq": None if stop else freq or FREQ_LABELS[rng.choice(d["freq_options"])],
                "timing": None if stop else d["timing"] or None,
                "days": None if stop or prn else days or rng.choice(DAYS),
                "status": status,
                "previous_rx_id": prev_rx["rx_id"] if prev_rx else None,
            })
            if d["exclusive_group"]:
                groups_ever.add(d["exclusive_group"])

        def add_random_new() -> bool:
            cands = [d for d in drugs.values() if ok(d)]
            if cands:
                add(rng.choice(cands), "new")
            return bool(cands)

        if vi == 1:
            k = rng.randint(*gen["poly_rx"]) if poly else rng.randint(*gen["first_visit_rx"])
            for i in forced:
                if ok(drugs[i]):
                    add(drugs[i], "new")
            while len(rxs) < k:
                if not add_random_new():
                    raise RuntimeError(f"{vid}: 첫 방문 약 {k}개를 채울 수 없음 (현재 {len(rxs)}개). "
                                       "drug_list.csv의 약 수나 exclusive_group 제약을 확인할 것")
        else:
            for p in prev:
                d = drugs[p["drug_id"]]
                # 이 처방에서 가능한 상태만 남긴다 (maintain·stop은 항상 가능)
                combos = [(ds, FREQ_LABELS[f]) for ds in d["doses"] for f in d["freq_options"]
                          if (ds, FREQ_LABELS[f]) != (p["dose"], p["freq"])]
                g = d["exclusive_group"]
                alts = [a for a in drugs.values()
                        if g and a["exclusive_group"] == g and a["drug_id"] != d["drug_id"] and ok(a)]
                feasible = {"maintain": True, "dose_change": bool(combos), "drug_switch": bool(alts), "stop": True}
                sts = [s for s, w in gen["transitions"].items() if feasible[s] and w > 0]
                st = rng.choices(sts, weights=[gen["transitions"][s] for s in sts])[0]
                if st == "dose_change":
                    dose, freq = rng.choice(combos)
                    add(d, st, p, dose, freq, p["days"])
                elif st == "drug_switch":
                    banned.add(d["drug_id"])
                    add(rng.choice(alts), st, p)
                elif st == "stop":
                    banned.add(d["drug_id"])
                    add(d, st, p)
                else:
                    add(d, "maintain", p, p["dose"], p["freq"], p["days"])
            # 긴 기록에서 약이 계속 줄지 않도록, 복용 중인 약이 목표보다 적으면 신규 약으로 채운다 (후보가 없으면 있는 만큼만)
            target = rng.randint(*gen["target_active"])
            while sum(rx["status"] != "stop" for rx in rxs) < target and add_random_new():
                pass

        active = [rx for rx in rxs if rx["status"] != "stop"]
        diagnoses = list(dict.fromkeys(
            dz for rx in active for dz in drugs[rx["drug_id"]]["disease"].split("·")))
        visits.append({"visit_id": vid, "date": day.isoformat(), "department": "내과",
                       "diagnoses": diagnoses, "prescriptions": rxs})
        prev = active
        if vi < n_visits:
            day += timedelta(days=gaps[vi - 1])

    return {"patient_id": pid, "group": group["name"], "visits": visits}


def generate_patient_cohort(seed: int, drugs: dict[str, dict], end_date, gen: dict) -> list[dict[str, Any]]:
    """설정의 그룹 인원대로 환자를 만든다.

    - 그룹은 환자 ID와 무관하게 섞어서 배정한다 (ID만 보고 그룹을 알 수 없게).
    - 모든 환자는 stop 또는 drug_switch를 한 번 이상 가진다.
    - 어려운 사례는 사례마다 환자 2명에게 목표를 나눠 주고(두 그룹에 번갈아), 목표를 만족할 때까지 다시 뽑는다.
    """
    rng = random.Random(seed)
    groups = gen["groups"]
    assigned = [g for g in groups for _ in range(g["n"])]
    rng.shuffle(assigned)
    n = len(assigned)
    poly_ids = set(rng.sample(range(n), min(n, max(2, round(gen["poly_ratio"] * n)))))
    # 목표 배정 순서: 그룹별 환자 index를 번갈아 늘어놓는다 (한 그룹에 몰리지 않게)
    members = [[i for i, a in enumerate(assigned) if a is g] for g in groups]
    order = [m[k] for k in range(max(len(m) for m in members)) for m in members if k < len(m)]
    goals = [{"any_change", "stop_or_switch"} for _ in range(n)]
    j = 0
    for case in ["confusable", "freq_only", "dose_change", "drug_switch", "stop"]:
        for _ in range(2):
            goals[order[j % n]].add(case)
            j += 1
    # 서로 다른 그룹이라 한 방문에 같이 넣을 수 있는 혼동 쌍, 횟수 선택지가 여러 개인 약
    name_to_id = {d["name"]: i for i, d in drugs.items()}
    pairs = [(i, name_to_id[d["confusable_with"]]) for i, d in drugs.items()
             if d["confusable_with"] and (not d["exclusive_group"] or d["exclusive_group"]
                                          != drugs[name_to_id[d["confusable_with"]]]["exclusive_group"])]
    multi_freq = [i for i, d in drugs.items() if len(d["freq_options"]) > 1]

    patients = []
    for idx in range(n):
        pid = f"P{idx + 1:03d}"
        forced = []
        if "confusable" in goals[idx]:
            forced += rng.choice(pairs)
        if "freq_only" in goals[idx]:
            forced.append(rng.choice(multi_freq))
        # ponytail: 목표를 만족할 때까지 재추첨(rejection sampling). 목표가 많아져 느려지면 강제 전이로 바꿀 것
        for _ in range(MAX_TRIES):
            p = generate_patient(pid, assigned[idx], rng, drugs, forced, idx in poly_ids, end_date, gen)
            if goals[idx] <= hard_cases(p, drugs):
                break
        else:
            raise RuntimeError(f"{pid}: {MAX_TRIES}번 안에 목표 {goals[idx]}를 만족하지 못함")
        patients.append(p)
    return patients


def main() -> None:
    with open(ROOT / "configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    gen = cfg["patient_generation"]
    drugs = load_drugs(ROOT / cfg["paths"]["drug_list"])
    end_date = cfg["data_end_date"]  # YAML이 date로 읽음 (first_visit_range도 마찬가지)
    patients = generate_patient_cohort(cfg["seed"], drugs, end_date, gen)
    validate_patients(patients, drugs, end_date, gen["groups"])

    out = ROOT / cfg["paths"]["patients"]
    write_jsonl(out, patients)
    print(f"저장: {out.relative_to(ROOT)}")
    print(summarize(patients, drugs))


if __name__ == "__main__":
    main()
