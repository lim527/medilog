"""
GPU 환경 확인 + A안 경계 모델 학습 1 epoch 예상 시간 측정 (역할 4).

- 사용할 수 있는 가속기(CUDA / Apple MPS / CPU)와 이름·메모리를 보여 준다.
- configs/default.yaml의 boundary_model 설정(KLUE-RoBERTa-base, lr, batch_size)으로
  실제 경계 학습 샘플(data/interim/boundary_labels.jsonl, A0 입력 = 인접 두 문장)을 학습해 보며
  step당 시간을 재고 1 epoch 시간을 추정한다. 체크포인트는 저장하지 않는다.
- --full-epoch를 주면 가장 빠른 장치에서 1 epoch를 끝까지 돌려 실제 시간도 잰다.

먼저 경계 라벨을 만든다:  python -m src.preprocess.make_boundary_labels
실행 (저장소 최상위 폴더에서):
    python -m src.models.check_gpu
    python -m src.models.check_gpu --full-epoch --devices mps
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def device_report() -> dict[str, Any]:
    """사용 가능한 가속기 정보."""
    import torch

    info: dict[str, Any] = {
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda_devices"] = [
            {"name": torch.cuda.get_device_name(i),
             "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024 ** 3, 1)}
            for i in range(torch.cuda.device_count())
        ]
    try:
        import subprocess

        mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
        info["system_memory_gb"] = round(mem / 1024 ** 3, 1)  # Apple 칩은 GPU와 메모리를 함께 쓴다
    except Exception:
        pass
    return info


def available_devices() -> list[str]:
    import torch

    devices = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    devices.append("cpu")
    return devices


def _sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _batches(samples, tokenizer, batch_size: int, max_length: int):
    import torch

    for i in range(0, len(samples), batch_size):
        chunk = samples[i:i + batch_size]
        # klue/roberta-base 토크나이저(BertTokenizer)는 문장 쌍의 두 번째 문장에 token_type_ids=1을 주지만
        # 모델은 type_vocab_size=1이라 1번 임베딩이 없다 → token_type_ids를 넘기지 않는다
        # (train_boundary.py도 같은 처리가 필요하다)
        enc = tokenizer([s["sentence_1"] for s in chunk], [s["sentence_2"] for s in chunk],
                        truncation=True, max_length=max_length, padding=True, return_tensors="pt",
                        return_token_type_ids=False)
        enc["labels"] = torch.tensor([int(s["label"]) for s in chunk])
        yield enc


def time_training(device: str, samples: list[dict[str, Any]], backbone: str, lr: float,
                  batch_size: int, max_length: int, measure_steps: int, warmup_steps: int,
                  full_epoch: bool, seed: int) -> dict[str, Any]:
    """장치 하나에서 학습 step 시간을 잰다 (warmup 뒤 measure_steps step 평균)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = AutoModelForSequenceClassification.from_pretrained(backbone, num_labels=2).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    batches = list(_batches(samples, tokenizer, batch_size, max_length))
    steps_per_epoch = len(batches)

    def step(batch):
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        return loss.item()

    # warmup (첫 step은 커널 준비 때문에 느리다)
    for b in batches[:warmup_steps]:
        step(b)
    _sync(device)

    if full_epoch:
        measure = batches
    else:
        measure = (batches * ((measure_steps // max(len(batches), 1)) + 1))[:measure_steps]
    t0 = time.perf_counter()
    last_loss = None
    for b in measure:
        last_loss = step(b)
    _sync(device)
    elapsed = time.perf_counter() - t0

    sec_per_step = elapsed / len(measure)
    result = {
        "device": device,
        "batch_size": batch_size,
        "steps_measured": len(measure),
        "sec_per_step": round(sec_per_step, 4),
        "steps_per_epoch": steps_per_epoch,
        "est_epoch_sec": round(sec_per_step * steps_per_epoch, 1),
        "last_loss": round(last_loss, 4) if last_loss is not None else None,
    }
    if full_epoch:
        result["measured_epoch_sec"] = round(elapsed, 1)
    if device == "mps":
        result["mps_allocated_gb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 3, 2)
    if device == "cuda":
        result["cuda_max_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
    del model, optimizer
    return result


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description="GPU 확인 + 경계 모델 1 epoch 시간 측정")
    parser.add_argument("--devices", nargs="+", default=None, help="측정할 장치 (기본: 사용 가능한 전부)")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=None, help="기본: 설정의 batch_size 후보")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--measure-steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--full-epoch", action="store_true", help="1 epoch를 끝까지 돌려 실제 시간 측정")
    parser.add_argument("--train-ratio", type=float, default=None,
                        help="epoch 추정에 쓸 학습 비율 (기본: 설정의 split.ratios.train)")
    args = parser.parse_args()

    with open(PROJECT_ROOT / "configs" / "default.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    bm = config["boundary_model"]
    seed = config["seed"]
    lr = float(bm["lr"][0] if isinstance(bm["lr"], list) else bm["lr"])
    batch_sizes = args.batch_sizes or (bm["batch_size"] if isinstance(bm["batch_size"], list) else [bm["batch_size"]])
    train_ratio = args.train_ratio or config["split"]["ratios"]["train"]

    labels_path = PROJECT_ROOT / config["paths"]["interim_dir"] / "boundary_labels.jsonl"
    if not labels_path.exists():
        raise FileNotFoundError(f"{labels_path}가 없습니다. 먼저 python -m src.preprocess.make_boundary_labels 를 실행하세요.")
    with open(labels_path, encoding="utf-8") as f:
        all_samples = [json.loads(line) for line in f if line.strip()]

    # 아직 환자 단위 분할 파일이 없으므로 시간 추정용으로 학습 비율만큼만 쓴다 (모델 선택에는 쓰지 않음)
    random.Random(seed).shuffle(all_samples)
    samples = all_samples[:int(len(all_samples) * train_ratio)]

    print(json.dumps({"device_report": device_report()}, ensure_ascii=False, indent=2))
    print(f"\n학습 샘플 {len(samples)}개 (전체 {len(all_samples)}개 × train {train_ratio}), "
          f"backbone={bm['backbone']}, lr={lr}, max_length={args.max_length}")

    devices = args.devices or available_devices()
    results = []
    for device in devices:
        for bs in batch_sizes:
            r = time_training(device, samples, bm["backbone"], lr, bs, args.max_length,
                              args.measure_steps, args.warmup_steps, args.full_epoch, seed)
            results.append(r)
            print(json.dumps(r, ensure_ascii=False))
    epochs = bm["epochs"]
    print(f"\n최대 {epochs} epoch 기준 예상 시간 (초):")
    for r in results:
        print(f"  {r['device']:>4} batch {r['batch_size']:>2}: epoch {r['est_epoch_sec']}s → {epochs} epoch {r['est_epoch_sec'] * epochs:.0f}s")


if __name__ == "__main__":
    main()
