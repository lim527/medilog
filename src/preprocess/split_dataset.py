"""
환자 단위 train/val/test 분할 모듈.

CLAUDE.md 규칙: 분할은 patient_id 단위로 하며, 같은 환자의 데이터가 서로 다른
split에 나뉘어 들어가면 안 된다. 분할 결과는 data/splits/에 저장하고, 이후 모든
실험(청킹/검색/평가)은 이 파일을 공통으로 읽어서 사용한다 (각자 다시 분할하지 않음).

비율은 configs/default.yaml의 split.ratios (70/15/15)와 seed(42)를 사용한다.
"""

from __future__ import annotations


def split_patient_ids(patient_ids: list[str], ratios: dict[str, float], seed: int) -> dict[str, list[str]]:
    """환자 id 목록을 train/val/test로 분할.

    입력:
        patient_ids: 전체 환자 id 리스트
        ratios: {"train": 0.70, "val": 0.15, "test": 0.15} (configs/default.yaml 참조)
        seed: 난수 시드 (재현성 보장, configs/default.yaml의 seed 사용)
    출력:
        {"train": [...], "val": [...], "test": [...]} 형태의 dict (환자 id 리스트)
    """
    raise NotImplementedError  # TODO: seed로 셔플 후 비율대로 분할


def save_splits(splits: dict[str, list[str]], out_dir: str) -> None:
    """분할 결과를 data/splits/에 저장.

    입력: splits (split_patient_ids 결과), out_dir (저장 경로)
    출력: 없음 (train.json, val.json, test.json 등으로 저장)
    """
    raise NotImplementedError  # TODO: split별로 json 파일 저장


def load_splits(splits_dir: str) -> dict[str, list[str]]:
    """저장된 분할 결과를 읽어온다.

    입력: splits_dir 경로
    출력: {"train": [...], "val": [...], "test": [...]} dict
    """
    raise NotImplementedError  # TODO: json 파일들 로드해서 합치기
