"""
청크 임베딩 모듈.

src/chunking/*.py가 만든 청크(docs/schemas.md "청크" 스키마)들을
configs/default.yaml의 retrieval.embedding_model(KURE-v1 등)로 임베딩하고,
검색에 쓸 수 있도록 벡터 인덱스(FAISS)를 만든다.

주의: 정답 JSON(data/gold/)의 내용을 참고해서 임베딩하지 않는다 (CLAUDE.md 규칙).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def load_embedding_model(model_name: str):
    """임베딩 모델을 로드.

    입력: model_name (configs/default.yaml의 retrieval.embedding_model)
    출력: sentence-transformers 모델 객체
    """

    # 지정한 이름의 임베딩 모델을 불러온다.
    model = SentenceTransformer(model_name)

    return model


def embed_chunks(chunks: list[dict[str, Any]], model) -> np.ndarray:
    """청크 텍스트들을 벡터로 임베딩.

    입력: chunks (docs/schemas.md "청크" 스키마 dict 리스트), model (load_embedding_model 결과)
    출력: 청크 개수 x 임베딩 차원 크기의 numpy 배열
    """

    # 청크가 없으면 빈 임베딩 배열을 반환한다.
    if not chunks:
        return np.empty(
            (0, model.get_embedding_dimension()),
            dtype=np.float32,
        )

    # 각 청크에서 원본 텍스트만 추출한다.
    texts = [chunk["text"] for chunk in chunks]

    # 청크 텍스트를 임베딩 벡터로 변환한다.
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # FAISS에서 사용할 수 있도록 float32 형식으로 변환한다.
    embeddings = np.asarray(embeddings, dtype=np.float32)

    return embeddings


def build_faiss_index(embeddings: np.ndarray):
    """임베딩 벡터로부터 FAISS 인덱스를 생성한다."""

    # 임베딩 배열이 2차원인지 확인한다.
    if embeddings.ndim != 2:
        raise ValueError("embeddings는 2차원 배열이어야 합니다.")

    # 임베딩 차원이 유효한지 확인한다.
    embedding_dim = embeddings.shape[1]

    if embedding_dim <= 0:
        raise ValueError("임베딩 벡터의 차원은 1 이상이어야 합니다.")

    # NaN 또는 무한대 값이 포함되어 있는지 확인한다.
    if not np.isfinite(embeddings).all():
        raise ValueError("임베딩 벡터에 NaN 또는 무한대 값이 포함되어 있습니다.")

    # FAISS에서 사용할 수 있도록 float32 형식으로 변환한다.
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    # 정규화된 벡터의 내적을 이용해 코사인 유사도를 계산한다.
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(embeddings)

    return index


def save_index(index: Any, chunks: list[dict[str, Any]], out_dir: str) -> None:
    """인덱스와 청크 메타데이터를 results/ 또는 data/interim/에 저장.

    입력: index (FAISS 인덱스), chunks (메타데이터 보관용), out_dir
    출력: 없음 (파일로 저장)
    """
    
    # 인덱스의 벡터 개수와 청크 개수가 일치하는지 확인한다.
    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS 인덱스의 벡터 개수와 청크 개수가 일치하지 않습니다."
        )

    # 저장할 디렉터리를 생성한다.
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # FAISS 인덱스를 파일로 저장한다.
    index_path = output_path / "index.faiss"
    faiss.write_index(index, str(index_path))

    # 청크 정보는 원래 순서를 유지한 채 JSON 파일로 저장한다.
    chunks_path = output_path / "chunks.json"

    with chunks_path.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
