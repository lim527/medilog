# MediLog: 처방 기록 RAG의 관계 보존 청킹

환자의 진료 기록을 RAG로 검색할 때, **약물명·용량·복용 횟수·진료 날짜의 관계가 끊기지 않게 자르면 답이 더 정확해지는지** 확인한 팀 프로젝트입니다. (성신여대 심층학습프로젝트, 2026-2학기)

> 이 저장소의 환자 데이터는 규칙과 난수로 만든 **연구용 가상 데이터**입니다. 임상적 타당성을 검증하지 않았으므로 실제 진료·복약 판단에 사용하지 마세요.

## 한눈에 보기

- **문제**: 고정 길이(예: 256토큰)로 자르면 "실로스타졸 100→50mg"과 "1일 2회", 진료 날짜가 서로 다른 청크로 갈라져, 검색된 조각만으로는 "지금 얼마나 먹는지" 답할 수 없습니다.
- **방법**: 처방 1건 = 청크 1개로 자르고(R0), 각 처방 청크에 그 방문의 진료 날짜를 붙이는(R1) 청킹을 제안하고, 학습 기반 경계 분류(A0)와 비교했습니다.
- **결과**: 같은 256토큰 예산에서 R1의 정답률은 97.22%(고정 길이 78.89%), 관계 완전성은 98.89%입니다. 전체 문서를 넣을 때보다 API 입력 토큰을 35.95% 적게 쓰면서 정답률 차이는 확인되지 않았습니다.

## 비교한 청킹 방법

| 방법 | 설명 | 코드 |
| --- | --- | --- |
| Fixed256 | 256토큰(KURE-v1 기준)마다 고정 길이로 자름. 기준선 | `src/chunking/fixed_chunker.py` |
| R0 | 규칙으로 처방 1건 = 청크 1개. 진료일이 바뀌거나 다른 약이 나오면 나눔 | `src/chunking/simple_rule_chunker.py` |
| A0 (= A3) | KLUE-RoBERTa가 인접한 두 문장 사이가 경계인지 학습해 자름 | `src/models/train_boundary.py`, `src/chunking/learned_chunker.py` |
| **R1** | R0 경계는 그대로, 모든 처방 청크 앞에 그 방문의 진료 날짜를 붙임 | `src/chunking/date_rule_chunker.py` |
| Full-document | 청킹·검색 없이 환자 문서 전체를 LLM에 전달 (참고 기준) | `src/evaluation/run_full_document.py` |

A3(임계값·최대 청크 크기 튜닝)는 Validation 결과 A0와 같은 설정이 최적이라 A0와 같습니다 (`src/evaluation/tune_a3.py`).

## 주요 결과 (Test, 환자 30명 · 조건당 180문항)

동일 토큰 예산 B256(검색 컨텍스트 최대 256토큰) 기준입니다.

| 방법 | 정답률 (Strict) | 관계 완전성 |
| --- | ---: | ---: |
| Full-document | 96.67% | 100% |
| Fixed256 | 78.89% | 52.78% |
| R0 | 97.22% | 11.67% |
| A0 | 96.11% | 45.00% |
| **R1** | **97.22%** | **98.89%** |

- 환자 단위 paired bootstrap(1만 회) 기준, R1은 Fixed256보다 정답률이 +18.33%p 높습니다 (95% CI [11.67, 25.56]).
- 전체 문서 대비 차이는 +0.56%p (95% CI [−2.22, 3.33])로, 차이가 확인되지 않았습니다 (동등성을 입증한 것은 아님).
- 관계 완전성: 답에 필요한 약·용량·횟수·진료 날짜가 검색된 청크 안에 모두 들어왔는지를 봅니다.

## 설치

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux
pip install -r requirements.txt
```

답변 생성에는 Gemini API를 사용합니다. API 키는 환경변수로만 설정하고 코드·설정 파일에 넣지 않습니다.

```bash
set GEMINI_API_KEY=발급받은_키        # Windows
# export GEMINI_API_KEY=발급받은_키   # macOS/Linux
```

## 실행 순서

모든 명령은 저장소 최상위 폴더에서 실행합니다. 경로, 시드(42), 실험 조건은 모두 `configs/default.yaml`에서 읽습니다.

### 1. 가상 환자 데이터 만들기

```
configs/drug_list.csv → generate_patients → render_records → split_dataset → generate_questions
```

| 단계 | 실행 명령 | 출력 |
| --- | --- | --- |
| 약물 목록 | (직접 편집) | `configs/drug_list.csv` (내과 30종) |
| 가상 환자 생성 | `python -m src.preprocess.generate_patients` | `data/gold/patients.jsonl` |
| 문서 변환 | `python -m src.preprocess.render_records` | `data/synthetic/records.jsonl`, `data/gold/record_spans.jsonl` |
| 환자 단위 분할 | `python -m src.preprocess.split_dataset` | `data/splits/patient_split.json` |
| 평가 질문 생성 | `python -m src.preprocess.generate_questions` | `data/evaluation/questions.jsonl` |

- 200명 = `standard` 100명(방문 3~6회) + `long` 100명(방문 8~12회), 문서 400개(환자당 서술형·표형 1개씩), 질문 600개(환자당 3개).
- 분할은 그룹별로 층화한 70/15/15입니다 (train 140 / val 30 / test 30). 같은 환자가 두 분할에 들어가지 않습니다.
- 생성 단계마다 검사(`validate_records`)가 자동으로 실행되고, 같은 입력으로 다시 실행하면 출력이 완전히 같습니다.

### 2. A0 경계 모델 학습

```bash
python -m src.preprocess.make_boundary_labels     # 경계 라벨 (0 / 1 / ambiguous)
python -m src.models.train_boundary --variant a0   # KLUE-RoBERTa 학습 (GPU 권장)
```

체크포인트는 `results/boundary_models/learned_a0/`에 저장되며 Git에 올리지 않습니다.

### 3. 인덱스와 검색

```bash
python -m src.retrieval.build_indexes --methods fixed_256 simple_rule simple_rule_date learned_a0
python -m src.evaluation.run_evaluation   --methods fixed_256 simple_rule simple_rule_date learned_a0 --split test
python -m src.evaluation.run_token_budget --methods fixed_256 simple_rule simple_rule_date learned_a0 --split test
python -m src.evaluation.run_full_document --split test
```

### 4. 답변 생성과 평가 (최종 Test 9개 조건)

```bash
python -m src.evaluation.run_rag_comparison --final --doc-format narrative --dry-run   # 사전 확인
python -m src.evaluation.run_rag_comparison --final --doc-format narrative            # 답변 생성 (중단 시 --resume)
python -m src.evaluation.run_rag_comparison --final --doc-format table
python -m src.evaluation.run_rag_comparison --final --doc-format narrative --evaluate-only
python -m src.evaluation.run_rag_comparison --final --doc-format table --evaluate-only
python -m src.evaluation.analyze_rag_statistics --experiments final                  # paired bootstrap
```

## 데이터와 파일 규칙

| 파일 | 내용 | 읽어도 되는 코드 |
| --- | --- | --- |
| `data/gold/patients.jsonl` | 정답 JSON (환자·그룹·방문·처방, `previous_rx_id` 포함) | 평가, 경계 라벨 생성, 분할(`patient_id`·`group`만) |
| `data/synthetic/records.jsonl` | 청킹 입력. 문서 본문만 (`document_id`, `patient_id`, `format`, `text`) | 모두 (청킹·임베딩·검색은 이것만) |
| `data/gold/record_spans.jsonl` | 정답 위치: 처방 근거 `spans`, 날짜 `date_spans`, 문장 기록 `sentences` | 평가, 경계 라벨 생성 |
| `data/splits/patient_split.json` | 환자 단위 train/val/test 목록 | 모두 |

- 청킹·임베딩·검색·답변 생성 코드는 정답 파일(`data/gold/`)을 읽지 않습니다.
- Test 결과를 확인한 뒤에는 실험 조건(청크 크기, K, 토큰 예산, 임계값)을 바꾸지 않습니다.
- AI-Hub 원본 데이터(71762, 71874, 71875)는 재배포가 금지되어 저장소에 포함하지 않습니다. 최종 실험은 가상 데이터만으로 재현할 수 있고, AI-Hub 데이터는 질문 말투 참고와 향후 공식 자료 검색 확장용입니다.

## 문서

- `docs/project_context.md`: 연구 결정 사항, 실험 기록, 상세 결과
- `docs/schemas.md`: 데이터·청크·결과 파일 스키마
- `docs/sample_patients.md`: 샘플 환자 5명의 처방 표와 문서 원문

## 폴더 구조

```
medilog/
├── configs/        설정 파일 (경로, 시드, 청크 크기, 실험 조건)
├── docs/           연구 맥락, 스키마, 샘플 데이터
├── data/
│   ├── raw/        AI-Hub 원본 (Git에 올리지 않음)
│   ├── interim/    전처리 중간 산물, 경계 라벨
│   ├── synthetic/  가상 환자 진료 기록 (청킹 입력)
│   ├── gold/       정답 JSON (평가 전용)
│   ├── splits/     환자 단위 train/val/test 분할
│   └── evaluation/ 평가 질문셋
├── src/
│   ├── preprocess/ 가상 환자·문서·질문 생성, 검증, 분할, 경계 라벨
│   ├── chunking/   Fixed / R0 / R1 / A0 청킹, 방법 등록(registry.py)
│   ├── models/     A0 경계 분류 모델 학습
│   ├── retrieval/  임베딩(KURE-v1), FAISS 검색, 토큰 예산, Gemini 답변 생성
│   └── evaluation/ 검색·답변 평가, RAG 비교 실험, 통계 분석, 일반화 검증
├── tests/          단위·통합 테스트 (pytest)
└── results/        실험 결과 (인덱스·모델 체크포인트는 Git에 올리지 않음)
```

## 팀

| 역할 | 담당 영역 | 담당자 |
| --- | --- | --- |
| 역할1 | 가상 환자·진료 기록 데이터 생성 | 임서영 |
| 역할2 | 평가 질문·정답 생성, 답변 평가 | 김예원 |
| 역할3 | 검색·기본 RAG, 추가 비교 실험 | 최수안 |
| 역할4 | R0 기준선, A0 경계 라벨 | 이서진 |

## 브랜치 규칙

- `main`에 직접 푸시하지 않고 `feat/작업명` 브랜치에서 작업합니다.
- PR을 올리고 팀원 1명 이상 확인 후 merge합니다.
