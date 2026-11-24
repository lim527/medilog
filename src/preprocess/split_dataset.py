"""
환자 단위 train/val/test 분할 모듈.

CLAUDE.md 규칙: 분할은 patient_id 단위로 하며, 같은 환자의 데이터가 서로 다른
split에 나뉘어 들어가면 안 된다. 분할 결과는 data/splits/에 저장하고, 이후 모든
실험(청킹/검색/평가)은 이 파일을 공통으로 읽어서 사용한다 (각자 다시 분할하지 않음).

비율은 configs/default.yaml의 split.ratios (70/15/15)와 seed(42)를 사용한다.
- 입력: paths.patients(data/gold/patients.jsonl)의 patient_id와 group만 읽는다 (CLAUDE.md의 예외 규칙).
  다른 정답 필드(visits, previous_rx_id 등)는 읽지 않는다.
- 층화: group마다 따로 섞고 같은 비율로 나눈 뒤 합친다 (그룹별 100명 → 70/15/15, 전체 140/30/30).
- 인원(그룹마다): train = round(n*train비율), val = round(n*val비율), 나머지는 test
- 출력: paths.splits_dir 아래 patient_split.json 하나 (train/val/test 환자 id 목록 + seed, ratios).
  group은 분할 파일에 넣지 않는다 (청킹·검색 쪽도 이 파일을 읽으므로).

실행: python -m src.preprocess.split_dataset
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SPLIT_FILE = "patient_split.json"  # ponytail: 파일 이름은 여기 고정. 다른 곳에서도 쓰면 configs의 paths로 옮길 것
SPLITS = ("train", "val", "test")


def split_patient_ids(groups: dict[str, str], ratios: dict[str, float], seed: int) -> dict[str, list[str]]:
    """환자 id를 그룹별로 층화해서 train/val/test로 분할.

    입력:
        groups: {patient_id: group 이름}
        ratios: {"train": 0.70, "val": 0.15, "test": 0.15} (configs/default.yaml 참조)
        seed: 난수 시드 (재현성 보장, configs/default.yaml의 seed 사용)
    출력:
        {"train": [...], "val": [...], "test": [...]} 형태의 dict (각 목록은 정렬된 환자 id)
    """
    rng = random.Random(seed)
    splits = {k: [] for k in SPLITS}
    for g in sorted(set(groups.values())):  # 그룹 순서·입력 순서와 상관없이 같은 결과가 나오게
        ids = sorted(pid for pid, pg in groups.items() if pg == g)
        rng.shuffle(ids)
        n_train = round(len(ids) * ratios["train"])
        n_val = round(len(ids) * ratios["val"])
        splits["train"] += ids[:n_train]
        splits["val"] += ids[n_train:n_train + n_val]
        splits["test"] += ids[n_train + n_val:]
    return {k: sorted(v) for k, v in splits.items()}


def check_splits(splits: dict[str, list[str]], patient_ids: list[str]) -> None:
    """split끼리 겹치지 않고, 합치면 전체 환자와 같은지 검사."""
    sets = [set(splits[k]) for k in SPLITS]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert not sets[i] & sets[j], f"{SPLITS[i]}와 {SPLITS[j]}에 같은 환자: {sets[i] & sets[j]}"
    assert set().union(*sets) == set(patient_ids), "분할 결과가 전체 환자 목록과 다름"


def save_splits(splits: dict[str, list[str]], out_dir: str, seed: int, ratios: dict[str, float]) -> Path:
    """분할 결과를 out_dir/patient_split.json 하나로 저장하고 경로를 돌려준다."""
    out = Path(out_dir) / SPLIT_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"seed": seed, "ratios": ratios, **{k: splits[k] for k in SPLITS}}
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return out


def load_splits(splits_dir: str) -> dict[str, list[str]]:
    """저장된 분할 결과를 읽어온다.

    입력: splits_dir 경로 (configs/default.yaml의 paths.splits_dir)
    출력: {"train": [...], "val": [...], "test": [...]} dict
    """
    with open(Path(splits_dir) / SPLIT_FILE, encoding="utf-8") as f:
        data = json.load(f)
    return {k: data[k] for k in SPLITS}


def load_patient_groups(path: Path) -> dict[str, str]:
    """patients.jsonl에서 {patient_id: group}만 꺼낸다. group이 없는 옛 데이터면 에러."""
    groups = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                if "group" not in p:
                    raise ValueError(f"{p['patient_id']}: group 필드가 없음. generate_patients.py로 데이터를 다시 만들 것")
                groups[p["patient_id"]] = p["group"]
    return groups


def main() -> None:
    with open(ROOT / "configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    groups = load_patient_groups(ROOT / cfg["paths"]["patients"])
    patient_ids = sorted(groups)

    ratios, seed = cfg["split"]["ratios"], cfg["seed"]
    splits = split_patient_ids(groups, ratios, seed)
    check_splits(splits, patient_ids)
    # 같은 시드로 다시 나눠도 같은 결과인지 (입력 순서를 뒤집어도) 확인
    assert splits == split_patient_ids(dict(reversed(groups.items())), ratios, seed), "같은 시드인데 분할 결과가 다름"

    out = save_splits(splits, ROOT / cfg["paths"]["splits_dir"], seed, ratios)
    assert load_splits(out.parent) == splits, "저장한 파일을 다시 읽은 결과가 다름"
    print(f"저장: {out.relative_to(ROOT)}")
    for k in SPLITS:
        per_group = {g: sum(groups[pid] == g for pid in splits[k]) for g in sorted(set(groups.values()))}
        print(f"  {k}: {len(splits[k])}명 (그룹별 {per_group})")


if __name__ == "__main__":
    main()
