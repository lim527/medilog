"""
청크 임베딩 모듈.

src/chunking/*.py가 만든 청크(docs/schemas.md "청크" 스키마)들을
configs/default.yaml의 retrieval.embedding_model(KURE-v1 등)로 임베딩하고,
검색에 쓸 수 있도록 벡터 인덱스(FAISS)를 만든다.

주의: 정답 JSON(data/gold/)의 내용을 참고해서 임베딩하지 않는다 (CLAUDE.md 규칙).
"""

from __future__ import annotations

from typing import Any


def load_embedding_model(model_name: str):
    """임베딩 모델을 로드.

    입력: model_name (configs/default.yaml의 retrieval.embedding_model)
    출력: sentence-transformers 모델 객체
    """
    raise NotImplementedError  # TODO: SentenceTransformer(model_name) 로드


def embed_chunks(chunks: list[dict[str, Any]], model) -> Any:
    """청크 텍스트들을 벡터로 임베딩.

    입력: chunks (docs/schemas.md "청크" 스키마 dict 리스트), model (load_embedding_model 결과)
    출력: 청크 개수 x 임베딩 차원 크기의 numpy 배열
    """
    raise NotImplementedError  # TODO: chunk["text"]들을 모델에 통과시켜 임베딩 생성


def build_faiss_index(embeddings: Any) -> Any:
    """임베딩 벡터로부터 FAISS 인덱스를 생성.

    입력: embeddings (embed_chunks 결과)
    출력: 검색에 사용할 FAISS 인덱스 객체
    """
    raise NotImplementedError  # TODO: faiss.IndexFlatIP 등으로 인덱스 구성


def save_index(index: Any, chunks: list[dict[str, Any]], out_dir: str) -> None:
    """인덱스와 청크 메타데이터를 results/ 또는 data/interim/에 저장.

    입력: index (FAISS 인덱스), chunks (메타데이터 보관용), out_dir
    출력: 없음 (파일로 저장)
    """
    raise NotImplementedError  # TODO: faiss.write_index + 청크 메타데이터 json 저장
