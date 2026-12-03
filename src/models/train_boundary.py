"""
경계 분류 모델 학습 (A안: KLUE-RoBERTa 경계 분류).

이웃한 두 문장 사이(틈)가 청크 경계인지(label 1) 아닌지(label 0) 이진 분류하는 모델을 학습해서
src/chunking/learned_chunker.py가 바로 불러 쓰는 경로에 저장한다.

추론(learned_chunker.py)과 맞춘 약속:
    - 모델 입력은 src/models/boundary_inputs.py의 build_gap_inputs()로 만든다 (청킹 때와 같은 함수·같은 설정).
      원문은 공통 문장 분리 함수(split_sentence_spans)로 나눈다.
    - 토큰화는 boundary_inputs.encode_pairs() (klue/roberta-base라 token_type_ids를 넘기지 않음)
    - AutoModelForSequenceClassification(num_labels=2, label 1 = 경계)을 학습하고,
      save_pretrained로 모델과 토크나이저를 {paths.boundary_models_dir}/{모델 이름}/ 에 함께 저장한다
      (예: results/boundary_models/learned_a0/. A3는 따로 학습하지 않고 기반 모델(현재 learned_a0)을 쓴다)

데이터:
    - 라벨: data/interim/boundary_labels.jsonl (make_boundary_labels.py 출력, 0/1만. ambiguous는 다른 파일)
      정답 파일(data/gold/)은 직접 읽지 않는다. 라벨 파일의 rule은 지표(머리말 경계 제외)에만 쓴다.
    - 틈 i(문장 i와 i+1 사이)의 입력 = build_gap_inputs(...)[i], 라벨 = sample_id가 "...-S{i+1}-S{i+2}"인 줄
    - 분할: data/splits/의 환자 단위 분할(load_splits). train으로 학습, val로 epoch 선택. test는 읽지 않는다.
    - 서술형·표형을 같이 학습하고, 지표는 형식별로 따로 낸다.

모델 선택: val 서술형 Boundary F1(전체)이 가장 높은 epoch (같으면 앞 epoch)
지표 파일: {paths.results_dir}/boundary/{variant}_metrics.json (epoch별 val F1, 형식별 전체·머리말 제외)
--limit 시험 학습: 모델은 {paths.boundary_models_dir}/trial/learned_{variant}/,
    지표는 {paths.results_dir}/boundary/trial/{variant}_metrics.json 에 저장한다 (정식 결과 덮어쓰기 방지, Git 무시)

실행 (저장소 최상위 폴더에서, 먼저 python -m src.preprocess.make_boundary_labels):
    python -m src.models.train_boundary --variant a0 --limit 200 --epochs 1   # CPU 빠른 시험
    python -m src.models.train_boundary --variant a0                          # 전체 (Colab도 같은 명령)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from src.chunking.learned_chunker import _pick_device, load_config
from src.chunking.sentence_splitter import DEFAULT_BACKEND, split_sentence_spans
from src.models.boundary_inputs import InputFeatures, build_gap_inputs, encode_pairs, parse_variant
from src.preprocess.split_dataset import load_splits

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LABELS_FILE = "boundary_labels.jsonl"
RULE_NON_RX = "non_rx_sentence"  # make_boundary_labels.RULE_NON_RX (머리말 경계)
FORMATS = ("narrative", "table")
TRAIN_VARIANTS = ("a0", "a1", "a2")  # A3는 기반 모델(현재 A0) + 추론 설정이라 학습하지 않는다


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _gap_index(sample_id: str) -> int:
    """"P001-narrative-S03-S04" → 틈 번호 2 (문장 3과 4 사이, 0부터)."""
    first = sample_id.rsplit("-", 2)[1]
    return int(first[1:]) - 1


def load_labeled_gaps(
    records: list[dict[str, Any]],
    label_rows: list[dict[str, Any]],
    patient_ids: set[str],
    features: InputFeatures,
    context_sentences: int,
    splitter_backend: str = DEFAULT_BACKEND,
) -> list[dict[str, Any]]:
    """원문 + 경계 라벨 → 틈별 학습 샘플 [{"pair", "label", "format", "rule", "sample_id"}, ...].

    입력 쌍은 청킹 때와 같은 build_gap_inputs()로 만들고, 라벨은 sample_id의 문장 번호로 짝짓는다.
    ambiguous 틈은 라벨이 없으므로 빠진다. 라벨 파일의 문장과 공통 문장 분리 결과가 다르면 에러.
    """
    rows_by_doc: dict[str, list[dict[str, Any]]] = {}
    for row in label_rows:
        if row["patient_id"] in patient_ids and row["label"] in ("0", "1"):
            rows_by_doc.setdefault(row["document_id"], []).append(row)

    gaps = []
    for rec in records:
        rows = rows_by_doc.get(rec["document_id"])
        if not rows:
            continue
        text = rec["text"]
        sentences = [text[s:e] for s, e in split_sentence_spans(text, backend=splitter_backend)]
        pairs = build_gap_inputs(sentences, features, context_sentences=context_sentences)
        for row in rows:
            i = _gap_index(row["sample_id"])
            if i >= len(pairs) or (sentences[i], sentences[i + 1]) != (row["sentence_1"], row["sentence_2"]):
                raise ValueError(f"{row['sample_id']}: 라벨 파일의 문장이 공통 문장 분리 결과와 다릅니다. "
                                 "make_boundary_labels를 다시 실행해 주세요.")
            gaps.append({"pair": pairs[i], "label": int(row["label"]), "format": rec["format"],
                         "rule": row["rule"], "sample_id": row["sample_id"]})
    return gaps


def boundary_f1(labels: list[int], preds: list[int]) -> dict[str, Any]:
    """경계(label 1) 기준 precision / recall / F1."""
    from sklearn.metrics import precision_recall_fscore_support

    if not labels:
        return {"n": 0, "precision": None, "recall": None, "f1": None}
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average="binary", pos_label=1, zero_division=0)
    return {"n": len(labels), "precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f), 4)}


def summarize_f1(gaps: list[dict[str, Any]], probs: list[float], threshold: float) -> dict[str, Any]:
    """형식별(+합계) × (전체 / 머리말 경계 제외) Boundary F1."""
    preds = [int(p >= threshold) for p in probs]
    result = {}
    for fmt in (*FORMATS, "all"):
        idx = [i for i, g in enumerate(gaps) if fmt == "all" or g["format"] == fmt]
        rx = [i for i in idx if gaps[i]["rule"] != RULE_NON_RX]
        result[fmt] = {
            "all": boundary_f1([gaps[i]["label"] for i in idx], [preds[i] for i in idx]),
            "excluding_non_rx": boundary_f1([gaps[i]["label"] for i in rx], [preds[i] for i in rx]),
        }
    return result


def predict_probs(model, tokenizer, gaps: list[dict[str, Any]], max_length: int,
                  batch_size: int, device: str) -> list[float]:
    import torch

    model.eval()
    probs: list[float] = []
    with torch.inference_mode():
        for i in range(0, len(gaps), batch_size):
            enc = encode_pairs(tokenizer, [g["pair"] for g in gaps[i:i + batch_size]], max_length).to(device)
            probs.extend(torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].tolist())
    return probs


def output_paths(paths: dict[str, Any], variant: str, limit: int | None) -> tuple[Path, Path]:
    """(모델 저장 폴더, 지표 파일) 경로. --limit 시험 학습은 trial/ 아래에 따로 저장해서 정식 모델·지표를 덮어쓰지 않는다."""
    trial = ("trial",) if limit is not None else ()
    model_dir = PROJECT_ROOT.joinpath(paths["boundary_models_dir"], *trial, f"learned_{variant}")
    metrics_path = PROJECT_ROOT.joinpath(paths["results_dir"], "boundary", *trial, f"{variant}_metrics.json")
    return model_dir, metrics_path


def train(variant: str, limit: int | None = None, lr: float | None = None, batch_size: int | None = None,
          epochs: int | None = None, device: str | None = None) -> dict[str, Any]:
    """경계 모델을 학습해서 learned_chunker 경로에 저장하고 지표 dict를 돌려준다 (지표 파일도 저장)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    if variant not in TRAIN_VARIANTS:
        raise ValueError(f"학습할 수 있는 버전: {TRAIN_VARIANTS} (A3는 기반 모델(현재 A0)을 쓴다)")
    for name, value in (("limit", limit), ("batch_size", batch_size), ("epochs", epochs)):
        if value is not None and value < 1:
            raise ValueError(f"{name}는 1 이상이어야 합니다: {value}")
    config = load_config()
    paths, bm = config["paths"], config["boundary_model"]
    seed = config["seed"]
    lr = float(lr if lr is not None else (bm["lr"][0] if isinstance(bm["lr"], list) else bm["lr"]))
    batch_size = int(batch_size if batch_size is not None else (bm["batch_size"][0] if isinstance(bm["batch_size"], list) else bm["batch_size"]))
    epochs = int(epochs if epochs is not None else bm["epochs"])
    threshold = float(bm["default_threshold"])
    device = device or _pick_device()
    spec = parse_variant(f"learned_{variant}")

    # 데이터: 원문 + 0/1 라벨 → 틈별 입력 (청킹 때와 같은 build_gap_inputs)
    labels_path = PROJECT_ROOT / paths["interim_dir"] / LABELS_FILE
    if not labels_path.exists():
        raise FileNotFoundError(f"{labels_path}가 없습니다. 먼저 python -m src.preprocess.make_boundary_labels 를 실행하세요.")
    records = _read_jsonl(PROJECT_ROOT / paths["records"])
    label_rows = _read_jsonl(labels_path)
    splits = load_splits(str(PROJECT_ROOT / paths["splits_dir"]))
    backend = config["chunking"].get("sentence_splitter", DEFAULT_BACKEND)
    data = {name: load_labeled_gaps(records, label_rows, set(splits[name]), spec.features,
                                    bm["context_sentences"], backend)
            for name in ("train", "val")}
    if limit is not None:
        # 빠른 시험용: 시드 고정으로 섞어서 앞 limit개 (형식이 고루 섞이게)
        for name in data:
            random.Random(seed).shuffle(data[name])
            data[name] = data[name][:limit]

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(bm["backbone"])
    model = AutoModelForSequenceClassification.from_pretrained(bm["backbone"], num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    out_dir, metrics_path = output_paths(paths, variant, limit)

    print(f"{spec.model_name}: device={device}, train {len(data['train'])}개, val {len(data['val'])}개, "
          f"lr={lr}, batch={batch_size}, epochs={epochs}, max_length={bm['max_length']}")
    history = []
    best_f1, best_epoch = -1.0, None
    t0 = time.perf_counter()
    order = list(range(len(data["train"])))
    for epoch in range(1, epochs + 1):
        model.train()
        random.Random(seed + epoch).shuffle(order)
        losses = []
        for i in range(0, len(order), batch_size):
            batch = [data["train"][j] for j in order[i:i + batch_size]]
            enc = encode_pairs(tokenizer, [g["pair"] for g in batch], bm["max_length"]).to(device)
            loss = model(**enc, labels=torch.tensor([g["label"] for g in batch], device=device)).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())

        probs = predict_probs(model, tokenizer, data["val"], bm["max_length"], bm["inference_batch_size"], device)
        val = summarize_f1(data["val"], probs, threshold)
        train_loss = sum(losses) / len(losses) if losses else None
        history.append({"epoch": epoch, "train_loss": train_loss, "val": val})
        narrative_f1 = val["narrative"]["all"]["f1"] or 0.0
        print(f"epoch {epoch}: loss {train_loss:.4f}, val F1 서술형 {val['narrative']['all']['f1']} "
              f"/ 표형 {val['table']['all']['f1']} ({time.perf_counter() - t0:.0f}s)")

        # 모델 선택: val 서술형 Boundary F1 최고 epoch만 저장
        if narrative_f1 > best_f1:
            best_f1, best_epoch = narrative_f1, epoch
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    metrics = {
        "variant": variant, "model_name": spec.model_name, "model_dir": str(out_dir.relative_to(PROJECT_ROOT)),
        "backbone": bm["backbone"], "seed": seed, "device": device, "lr": lr, "batch_size": batch_size,
        "epochs": epochs, "max_length": bm["max_length"], "context_sentences": bm["context_sentences"],
        "threshold": threshold, "limit": limit, "n_train": len(data["train"]), "n_val": len(data["val"]),
        "selection": "val narrative boundary F1 (all)", "best_epoch": best_epoch,
        "best_val": history[best_epoch - 1]["val"] if best_epoch else None,
        "history": history, "seconds": round(time.perf_counter() - t0, 1),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out_dir} (epoch {best_epoch}), 지표: {metrics_path}")
    return metrics


def _positive_int(value: str) -> int:
    """argparse용: 1 이상의 정수만 받는다 (0·음수는 오류)."""
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"1 이상의 정수여야 합니다: {value}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A안 경계 분류 모델 학습")
    parser.add_argument("--variant", choices=TRAIN_VARIANTS, default="a0")
    parser.add_argument("--limit", type=_positive_int, default=None, help="train·val 각각 이 개수만 사용 (빠른 시험)")
    parser.add_argument("--lr", type=float, default=None, help="기본: boundary_model.lr 첫 후보")
    parser.add_argument("--batch-size", type=_positive_int, default=None, help="기본: boundary_model.batch_size 첫 후보")
    parser.add_argument("--epochs", type=_positive_int, default=None, help="기본: boundary_model.epochs")
    parser.add_argument("--device", default=None, help="기본: cuda → mps → cpu 자동 선택")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train(args.variant, args.limit, args.lr, args.batch_size, args.epochs, args.device)


if __name__ == "__main__":
    main()
