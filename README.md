# MediLog

의료 처방 기록 RAG에서 약물명·용량·복용 횟수·진료 날짜의 관계가 끊기지 않게 청킹하는 방법을 연구하는 팀 프로젝트.

## 설치

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux
pip install -r requirements.txt
```

## 데이터 준비

이 저장소에는 AI-Hub 원본 데이터가 포함되어 있지 않다 (재배포 금지). 각자 AI-Hub에서 직접 받아서 아래 경로에 넣는다.

- `data/raw/71874` — 국문 원천 (공식 자료 검색용)
- `data/raw/71762` — 질문 말투 참고용
- `data/raw/71875` — 서술형 QA

## 폴더 구조

```
medilog/
├── configs/        설정 파일 (경로, 시드, 청크 크기, Top-K 등)
├── docs/           데이터 스키마 등 문서
├── data/
│   ├── raw/        AI-Hub 원본 (git에 올리지 않음)
│   ├── interim/    전처리 중간 산물 (git에 올리지 않음)
│   ├── synthetic/  생성한 가상 환자 진료 기록
│   ├── gold/       정답 JSON (평가 전용)
│   ├── splits/     환자 단위 train/val/test 분할
│   └── evaluation/ 평가 질문셋, 평가 결과
├── src/
│   ├── preprocess/ 정규화, 가상 환자/기록 생성, 검증, 질문 생성, 데이터 분할
│   ├── chunking/   Fixed-size / Structure-aware / 규칙 기반(rule_chunker.py, B안, 보류) / 학습 기반 청킹
│   ├── models/     경계 분류 모델 학습 (A안)
│   ├── retrieval/  임베딩, 검색, 답변 생성
│   └── evaluation/ 검색/답변 평가, 오류 분석
└── results/        실험 결과
```

## 브랜치 규칙

- `main`에 직접 푸시하지 않는다.
- `feat/작업명` 브랜치에서 작업한다.
- PR을 올리고, 팀원 1명 이상 확인 후 merge한다.

## 역할 분담

| 역할 | 담당 영역 | 담당자 |
| --- | --- | --- |
| 역할1 | 데이터 생성 (가상 환자/진료 기록) | |
| 역할2 | 질문·평가 데이터 생성 | |
| 역할3 | 검색·기본 RAG | |
| 역할4 | R0 기준선 + 경계 라벨 생성 + ambiguous 비율 측정 + GPU 확인 | |
