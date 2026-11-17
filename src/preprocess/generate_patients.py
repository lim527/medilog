"""
가상 환자 정답 JSON 생성 모듈.

LLM 없이 규칙과 난수만으로 가상 환자의 방문/처방 이력을 만든다.
- 약 정보: configs/drug_list.csv (paths.drug_list)만 사용
- 시드: configs/default.yaml의 seed(42)
- 출력: docs/schemas.md 1장 스키마, data/gold/patients.jsonl (한 줄에 환자 한 명)
생성 직후 validate_records.validate_patients()로 자동 검사하고 요약을 출력한다.

실행: python -m src.preprocess.generate_patients --n 30
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

from src.preprocess.validate_records import hard_cases, summarize, validate_patients

ROOT = Path(__file__).resolve().parents[2]
FREQ_LABELS = {"1": "1일 1회", "2": "1일 2회", "3": "1일 3회", "PRN": "필요시"}
DAYS = [28, 30, 56, 90]
TRANSITIONS = {"maintain": 0.55, "dose_change": 0.20, "drug_switch": 0.10, "stop": 0.15}
NEW_DRUG_PROB = 0.30
POLY_RATIO = 0.30
THYROID_OTHER = {"thyroid_hypo": "thyroid_hyper", "thyroid_hyper": "thyroid_hypo"}
FIRST_DAY, LAST_DAY = date(2026, 3, 1), date(2026, 9, 30)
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


def generate_patient(pid: str, rng: random.Random, drugs: dict[str, dict],
                     forced: list[str], poly: bool, end_date: date) -> dict[str, Any]:
    """환자 한 명의 전체 방문 기록을 만든다.

    forced: 첫 방문에 반드시 넣을 drug_id 목록, poly: 첫 방문을 4~6개 다제 처방으로 만들지 여부
    end_date: 마지막 방문일의 상한 (configs/default.yaml의 data_end_date)
    """
    n_visits = rng.randint(2, 4)
    gaps = [rng.randint(28, 90) for _ in range(n_visits - 1)]
    # 마지막 방문이 end_date를 넘지 않도록 첫 진료일 상한을 당긴다 (필요하면 하한도 같이 당김)
    latest = min(LAST_DAY, end_date - timedelta(days=sum(gaps)))
    earliest = min(FIRST_DAY, latest)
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
            k = rng.randint(4, 6) if poly else rng.randint(2, 3)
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
                st = rng.choices(list(TRANSITIONS), weights=list(TRANSITIONS.values()))[0]
                if st == "dose_change":
                    combos = [(ds, FREQ_LABELS[f]) for ds in d["doses"] for f in d["freq_options"]
                              if (ds, FREQ_LABELS[f]) != (p["dose"], p["freq"])]
                    if combos:
                        dose, freq = rng.choice(combos)
                        add(d, st, p, dose, freq, p["days"])
                        continue
                elif st == "drug_switch":
                    g = d["exclusive_group"]
                    alts = [a for a in drugs.values()
                            if g and a["exclusive_group"] == g and a["drug_id"] != d["drug_id"] and ok(a)]
                    if alts:
                        banned.add(d["drug_id"])
                        add(rng.choice(alts), st, p)
                        continue
                elif st == "stop":
                    banned.add(d["drug_id"])
                    add(d, st, p)
                    continue
                # maintain (또는 dose_change/drug_switch가 불가능한 경우)
                add(d, "maintain", p, p["dose"], p["freq"], p["days"])
            if rng.random() < NEW_DRUG_PROB or all(rx["status"] == "stop" for rx in rxs):
                add_random_new()

        active = [rx for rx in rxs if rx["status"] != "stop"]
        diagnoses = list(dict.fromkeys(
            dz for rx in active for dz in drugs[rx["drug_id"]]["disease"].split("·")))
        visits.append({"visit_id": vid, "date": day.isoformat(), "department": "내과",
                       "diagnoses": diagnoses, "prescriptions": rxs})
        prev = active
        if vi < n_visits:
            day += timedelta(days=gaps[vi - 1])

    return {"patient_id": pid, "visits": visits}


def generate_patient_cohort(n: int, seed: int, drugs: dict[str, dict],
                            end_date: date) -> list[dict[str, Any]]:
    """환자 n명을 만든다. 어려운 사례는 환자마다 목표를 나눠 주고, 목표를 만족할 때까지 다시 뽑는다."""
    rng = random.Random(seed)
    poly_ids = set(rng.sample(range(n), min(n, max(2, round(POLY_RATIO * n)))))
    # 어려운 사례마다 서로 다른 환자 2명에게 목표를 배정 (poly4는 poly_ids로 보장)
    goals = [{"any_change"} for _ in range(n)]
    j = 0
    for case in ["confusable", "freq_only", "dose_change", "drug_switch", "stop"]:
        for _ in range(2):
            goals[j % n].add(case)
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
            p = generate_patient(pid, rng, drugs, forced, idx in poly_ids, end_date)
            if goals[idx] <= hard_cases(p, drugs):
                break
        else:
            raise RuntimeError(f"{pid}: {MAX_TRIES}번 안에 목표 {goals[idx]}를 만족하지 못함")
        patients.append(p)
    return patients


def main() -> None:
    parser = argparse.ArgumentParser(description="가상 환자 정답 JSON 생성")
    parser.add_argument("--n", type=int, default=30, help="생성할 환자 수 (기본 30)")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n은 1 이상이어야 합니다")
    if args.n < 10:
        print(f"경고: --n {args.n}은 10 미만이라 어려운 사례 목표(5종 x 2명)가 한 환자에게 겹쳐 배정됩니다. "
              "생성이 느리거나 실패할 수 있습니다.")

    with open(ROOT / "configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    drugs = load_drugs(ROOT / cfg["paths"]["drug_list"])
    end_date = cfg["data_end_date"]  # YAML이 date로 읽음
    patients = generate_patient_cohort(args.n, cfg["seed"], drugs, end_date)
    validate_patients(patients, drugs, end_date)

    out = ROOT / cfg["paths"]["patients"]
    write_jsonl(out, patients)
    print(f"저장: {out.relative_to(ROOT)}")
    print(summarize(patients, drugs))


if __name__ == "__main__":
    main()
