# 프로젝트 맥락 (MediLog)

팀원과 Claude Code가 작업을 시작하기 전에 먼저 읽는 문서. 결정 사항이 바뀌면 이 문서를 같이 고친다.

## 1. 연구 주제: 처방 관계 보존 청킹

의료 처방 기록 RAG에서 문서를 청크로 나눌 때 **약물명·용량·복용 횟수·진료 날짜의 관계가 끊기지 않게** 하는 청킹 방법을 연구한다.

- 문제: 고정 길이로 자르면 "암로디핀"과 "10mg", "2026-09-03"이 서로 다른 청크로 갈라져서, 검색된 청크만으로는 "지금 몇 mg을 먹는지"에 답할 수 없거나 다른 약·다른 날짜의 값을 잘못 연결한다(오연결).
- 데이터: 실제 환자 정보 대신 규칙과 난수로 만든 가상 환자 기록을 쓴다 (`README.md`의 "데이터 파이프라인" 참고). 현재 200명(일반 100명 + 긴 기록 100명), 문서 400개.

## 2. A안 확정 (2026-11-18)

학습 기반 청킹(A안)을 진행하기로 확정했다.

- 모델: KLUE-RoBERTa(`klue/roberta-base`, `configs/default.yaml`의 `boundary_model.backbone`)로 **경계 분류**를 학습한다. 문서의 각 위치가 청크 경계인지 분류한다.
- 실험 단계: A0~A3 (청킹 계획서 6.5절)
  - A0: 인접한 두 문장만 입력으로 경계 분류 (기본 모델)
  - A1: 앞뒤 주변 문맥 문장을 입력에 추가 (문맥 이해 효과 확인)
  - A2: 원문에서 추출한 날짜·약물 정보를 입력에 추가 (관계 정보 활용 효과 확인)
    - 정답 JSON의 처방 ID나 속성은 모델 입력에 절대 넣지 않는다
  - A3: 새 모델 학습이 아니라, A2 모델의 경계 확률로 청크를 만드는 추론 단계 최적화
    - 경계 임계값과 최대 청크 크기를 Validation에서 고른다
    - Test 결과를 본 뒤에는 임계값과 크기를 다시 바꾸지 않는다
- 학습 설정 (6.4절): KLUE-RoBERTa-base, 이진 분류, Cross-Entropy, AdamW, lr 2e-5/3e-5, 최대 5 epoch, batch 8/16, 모델 선택 기준은 Validation Boundary F1
- 경계 라벨: `0` / `1` / `ambiguous`
  - `1`: 경계, `0`: 경계 아님
  - `ambiguous` (6.3절 ④, 6.8절, 14.2절)
    - 대상: 앞 문장과 다른 처방을 가리키는 이전 처방 참조 문장, 앞뒤 문장의 처방 목록이 일부만 겹치는 경계 (판단 순서는 7장)
    - 0이나 1로 억지로 라벨링하지 않고 ambiguous로 따로 관리한다
    - 이진 분류 학습에서는 제외한다
    - 최종 평가에서는 제외하지 않고 "어려운 평가 집합"으로 따로 보고한다
    - 문장 경계 분류는 한 문장 안의 여러 처방을 나눌 수 없다는 한계가 있다. 파일럿에서 빈도(`multi_rx_sentence` flag가 붙은 문장 수, ambiguous 비율로는 잴 수 없음)와 오류율을 재고, 영향이 크면 구절 단위 분할을 검토한다 (처음부터 필수 범위는 아님)
- Ablation (6.6절): 주변 문맥 제거 / 날짜 정보 제거 / 약물 정보 제거 / 임계값 조정 제거 → Boundary F1, 관계 완전성, 최종 답변 정확도 변화 분석
- 라벨 재료: `data/gold/record_spans.jsonl`의 `sentences`(문장 위치, 방문, rx_ids, kind, flags). 경계 라벨 생성 코드만 이 파일을 읽는다.
  - flags (`docs/schemas.md` 1장): `shared_attribute`(공통 속성), `multi_rx_sentence`(한 문장 다중 처방), `prior_reference`(이전 처방 참조 문장)

## 3. 비교 기준 (청킹 방법)

`configs/default.yaml`의 `chunking.methods`와 `src/chunking/`의 모듈이 1:1로 대응한다.

| 방법 | 모듈 | 설명 |
| --- | --- | --- |
| Fixed-size | `fixed_chunker.py` | 토큰 길이 고정. 크기 후보 64/128/256/512/1024 |
| Structure-aware | `structure_chunker.py` | 문서 구조(방문, 줄, 문장) 기준 |
| Simple Rule (R0) | `simple_rule_chunker.py` | 처방 1건 = 청크 1개 |
| 규칙 기반 (B안) | `rule_chunker.py` | R1 약+속성 / R2 날짜 연결 / R3 과거-현재 연결 |
| 학습 기반 (A안) | `learned_chunker.py` | KLUE-RoBERTa 경계 분류 |

### 추가 비교 기준 (역할3, 2026-11-29)

- Full-document: 청킹 및 유사도 기반 검색 없이 해당 환자의 해당 형식 문서 전체를 LLM에 전달한다. 전체 근거를 제공하는 비교 기준이며, 답변 정확도의 이론적 상한을 의미하지는 않는다.
- Top-K 비교: 동일한 검색 청크 개수(K=1/3/5)를 기준으로 비교한다.
- Token-budget 비교: 청킹 방법마다 청크 길이가 달라 동일한 K에서도 검색 정보량이 다르므로, 동일한 토큰 예산 상한에서 추가 비교한다.
  - 예산 후보: 256/512/768/1024/1536 토큰
  - 검색 순위대로 청크를 추가하고, 다음 청크를 추가하면 예산을 초과하는 경우 종료한다(prefix 방식).
  - 청크를 자르거나 건너뛰지 않는다.
  - 첫 번째 청크가 예산을 초과하면 빈 검색 결과로 처리하고 평가에서 제외하지 않는다.
  - 토큰 예산은 상한이며, 실제 검색 토큰 수가 방법마다 정확히 같다는 의미는 아니다.
- 토큰 수는 모든 청킹 방법에서 KURE-v1 토크나이저 기준으로 계산한다(특수 토큰 제외).
- Full-document 및 Token-budget 비교는 역할3의 추가 Validation 실험이며, 최종 Test 비교 조건은 팀 논의 후 확정한다.

## 4. 지표

질문(`qid`) 단위로 계산하고 청킹 방법별로 모은다 (`docs/schemas.md` 4장).

| 지표 | 의미 |
| --- | --- |
| Evidence Recall@K | 정답 값 문장이 Top-K(1/3/5) 검색 결과에 하나라도 들어 있는가 |
| 관계 완전성 (relation_complete) | 질문별 필수 근거(정답 값·약 이름·이전/현재 관계·날짜)가 **전부** 검색 결과에 들어 있는가 |
| 날짜 제외 관계 완전성 (relation_complete_no_date, 보조) | 날짜 문장만 빼고 나머지 필수 근거가 전부 들어 있는가. 모든 방법에 계산하고 관계 완전성 옆에 함께 보고 (2026-11-27) |
| 혼입 (distractor_contamination) | 정답처럼 보이는 오답 처방(`distractor_rx_ids`)이 섞였는가 |
| 검색 토큰 수 (retrieved_token_count) | 검색된 전체 청크의 토큰 수 합. Top-K·Token-budget·Full-document 비교에 공통 적용 (KURE-v1 토크나이저 기준) |
| 답변 정확도 (answer_correct) | 생성 답변이 정답과 일치하는가 (엄격·관대 정확도 함께 보고) |
| 오연결 (mislink_error) | 오답이면서 같은 약의 다른 시점 처방(`distractor_rx_ids`) 값을 답했는가. distractor가 있는 질문만 분모 |

### 추가 비교 실험의 지표 해석 (2026-11-29)

- Evidence Recall은 정답 값의 검색 여부를 평가하고, 관계 완전성은 질문에 필요한 전체 근거의 확보 여부를 평가한다. 두 지표를 구분해서 해석한다.
- 날짜 제외 관계 완전성은 날짜 분리의 영향을 분석하는 보조 지표이며, 공식 관계 완전성을 대체하지 않는다.
- 혼입률은 distractor가 존재하는 질문만 분모로 계산한다. 오답 처방이 검색되었다고 해서 실제 답변에서 오연결이 발생했다고 판단하지 않는다.
- 검색 토큰 수는 검색 문맥의 크기를 나타내는 비용 지표다. Gemini API의 실제 입력·출력 토큰 수와 구분한다.
- Full-document 대비 검색 토큰 절감률을 추가 분석한다.
- 실제 LLM 비교에서는 기존 답변 평가 지표를 그대로 사용하고, 답변 보류율과 API 토큰 사용량·응답 시간도 함께 기록한다.
- API 토큰 사용량이 제공되지 않은 경우 미산출로 처리하며, 0으로 간주하지 않는다.

## 5. 역할

| 역할 | 담당 영역 |
| --- | --- |
| 역할1 | 데이터 생성 (가상 환자/진료 기록) |
| 역할2 | 질문·평가 데이터 생성 |
| 역할3 | 검색·기본 RAG |
| 역할4 | R0 기준선 + A안 경계 라벨 생성(record_spans.jsonl의 sentences 사용) + ambiguous 비율 측정 + GPU 확인 |

담당자 이름은 `README.md`의 역할 분담 표에 적는다.

## 6. 현재 진행 상황 (2026-11-27 기준)

- 데이터 규모 (`feat/data-200` 브랜치, main 머지 전)

  | 그룹 | 환자 | 방문 | 처방 | 서술형 평균 토큰 | 표형 평균 토큰 |
  | --- | --- | --- | --- | --- | --- |
  | `standard` (방문 3~6회) | 100 | 448 | 1,756 | 521 | 471 |
  | `long` (방문 8~12회) | 100 | 974 | 3,898 | 1,137 | 1,030 |
  | 합계 | 200 | 1,422 | 5,654 | | |

  - 토큰 수는 KURE-v1 토크나이저 기준 (특수 토큰 제외). `long` 서술형 100개 중 76개가 1000토큰 초과.
  - 실제 상태 비율 (이전 처방 기준, 설정 0.40/0.20/0.20/0.20): maintain 0.47 / dose_change 0.18 / drug_switch 0.12 / stop 0.23. drug_switch는 같은 계열 약이 2~3개뿐이라 설정보다 낮다.
  - 서술형 flag 문장: `multi_rx_sentence` 165 / `shared_attribute` 30 / `prior_reference` 221 (예전 30명: 14/6/20). 처방 대비 비율은 예전보다 낮다.
  - 분할: 그룹별 층화 70/15/15 → train 140 / val 30 / test 30 (각 split에 두 그룹이 반씩)
- 완료 (main 머지됨)
  - 약물 목록 30종, 가상 환자·문서 생성과 검사 (`generate_patients.py`, `render_records.py`, `validate_records.py`)
  - 평가 질문 생성 (`generate_questions.py`) — 현재 `questions.jsonl`은 예전 30명 기준 90개
  - 정규화 중 날짜·용량·횟수 (`normalize.py`)
  - Fixed-size 청킹, 임베딩·인덱스·검색, RAG 답변 생성, 검색·답변 평가 (`src/retrieval/`, `src/evaluation/`)
- 브랜치에서 진행 중 (main 머지 전)
  - 환자 단위 분할 (`feat/split-dataset` → `feat/data-200`에서 그룹별 층화로 변경)
  - 가상 환자 200명·2그룹 (`feat/data-200`)
  - A안 경계 라벨 생성, R0 (`feat/boundary-labels`)
- 아직 안 함 (뼈대만 있음)
  - 텍스트 정규화 중 `normalize_text`
  - Structure-aware·규칙 기반(B안)·학습 기반(A안) 청킹, A안 학습 (`train_boundary.py`), 오류 분석 (`analyze_errors.py`)
- 200명 데이터로 바꾼 뒤 해야 할 일
  - 평가 질문 다시 생성 (환자당 3개 → 600개) — `feat/questions-200`에서 완료 (분할별 배분, 2026-11-27)
  - 인덱스 다시 생성 (전체 토큰 약 13배)
  - 데이터 개수를 숫자로 박아 둔 테스트 갱신 (`tests/test_full_index.py`, `feat/boundary-labels`의 `tests/test_make_boundary_labels.py`)
- A안 진행 (2026-12-02)
  - A0 학습 완료: val 경계 F1 서술형·표형 모두 1.0 (1 epoch부터 1.0, 템플릿 단서가 뚜렷해서). 모델은 공용 드라이브 `learned_a0`, 학습 코드는 PR #17 (`feat/train-boundary`)
  - A1·A2·Ablation은 보류 (팀 합의). A3는 A0 기반으로 진행
- A3 val 튜닝 (2026-12-03, `src/evaluation/tune_a3.py`, val 환자 30명 문서 60개)
  - 후보: 임계값 0.1~0.9 (9개) × 최대 청크 크기 제한 없음/32/48/64/128/256 (KURE-v1 토큰)
  - 선택 기준: 서술형 경계 F1 → 서술형 처방 보존율 → 표형 경계 F1 → 표형 처방 보존율 → 단순한 설정 (크기 제한 없음, 기본 임계값 0.5에 가까움)
  - 결과: **임계값 0.5, 최대 크기 제한 없음 → A3 = A0** (`configs/default.yaml` boundary_model.threshold·max_chunk_tokens 고정)
    - A0 경계 확률이 틈 2,712개 모두 0.01 미만(1,279) 또는 0.99 이상(1,433) → 임계값을 바꿔도 청크가 같다
    - 크기 제한은 처방만 쪼갠다: 서술형 F1 64 → 0.988, 48 → 0.905, 32 → 0.808 (제한 없음 1.000). 128·256은 가장 큰 청크(서술형 75토큰)보다 커서 제한 없음과 같다
  - 최종 비교에서 A3는 A0와 같은 청크라 따로 돌리지 않고 "A3 = A0"로 보고한다 (팀 합의 2026-12-03)

### 역할3 진행 상황 (2026-11-29)

#### 200명 확장 데이터셋 기반 검색 파이프라인

- 작업 브랜치: `feat/retrieval-200` (PR #13)
- 데이터: 환자 200명, 문서 400개, 평가 질문 600개
- 환자 단위 분할

  | Split | 환자 | 문서 | 질문 |
  | --- | ---: | ---: | ---: |
  | Train | 140 | 280 | 420 |
  | Validation | 30 | 60 | 90 |
  | Test | 30 | 60 | 90 |
  | 합계 | 200 | 400 | 600 |

- 환자 및 질문의 split 간 중복 없음.
- Fixed-size 5종(64/128/256/512/1024)과 Simple Rule(R0)의 KURE-v1 임베딩 및 FAISS 인덱스 구축 완료.
- 전체 환자 인덱스를 사용하되 검색은 질문에 해당하는 환자와 문서 형식으로 제한한다.
- 검색 및 RAG 평가에 split 선택 기능을 추가했다.
- Validation 검색 실험 완료: 6개 청킹 방법 × 2개 문서 형식 × 3개 Top-K × 90개 질문 = 3,240행.
- 결과 경로: `results/retrieval-200/retrieval/val/retrieval_results.jsonl`
- 최종 Test 비교 실험은 아직 수행하지 않았다.

#### 추가 비교 실험

- 작업 브랜치: `feat/retrieval-experiments`
- 기존 검색 결과 상세 분석 및 Fixed baseline 후보 선정 완료.
- Full-document 비교 실험 완료: 2개 문서 형식 × 90개 질문 = 180행.
- Token-budget 비교 실험 완료: 6개 청킹 방법 × 2개 문서 형식 × 5개 토큰 예산 × 90개 질문 = 5,400행.
- 기존 FAISS 인덱스와 검색 순위를 재사용하며, 추가 비교 실험을 위해 문서 임베딩을 다시 생성하지 않는다.

주요 구현 파일:

| 파일 | 기능 |
| --- | --- |
| `src/evaluation/run_full_document.py` | 전체 문서 기반 비교 실험 |
| `src/retrieval/token_budget.py` | 토큰 예산 내 청크 선택 |
| `src/evaluation/run_token_budget.py` | 동일 토큰 예산 검색 평가 |
| `src/retrieval/gemini_client.py` | Gemini API 호출, 재시도, 토큰 사용량 기록 |
| `src/evaluation/run_rag_comparison.py` | 실제 LLM 답변 생성, 중단 후 재개, 검색·답변 통합 평가 |

#### Validation 주요 검색 결과

서술형(Narrative) 기준:

| 방법 | Evidence Recall | 관계 완전성 | 평균 검색 토큰 |
| --- | ---: | ---: | ---: |
| Full-document | 100% | 100% | 758.6 |
| Fixed 256, K=3 | 98.89% | 95.56% | 593.4 |
| Fixed 256, K=5 | 100% | 100% | 734.3 |
| R0, K=3 | 91.11% | 0% | 74.2 |
| Fixed 256, Budget=512 | 95.56% | 92.22% | 432.6 |
| R0, Budget=512 | 100% | 38.89% | 454.4 |
| Fixed 256, Budget=768 | 98.89% | 95.56% | 593.4 |
| R0, Budget=768 | 100% | 63.33% | 610.1 |

- Fixed baseline 후보는 서술형 Validation의 Fixed-size Top-K 15개 조건(청크 크기 5종 × K 3종) 중 Recall과 관계 완전성이 모두 95% 이상이면서 평균 검색 토큰 수가 가장 적은 조건으로 선정했다.
- 효율성 중심 비교 조건: Fixed 256, K=3.
  - Full-document 대비 평균 검색 토큰 21.77% 절감.
  - 표형에서는 Recall과 관계 완전성이 모두 100%.
- 검색 성능 중심 비교 조건: Fixed 256, K=5.
  - 서술형에서 Recall과 관계 완전성이 모두 100%.
  - Full-document 대비 평균 검색 토큰 절감률은 3.20%.
- 위 선정 기준은 역할3의 탐색적 Validation 분석 기준이며, 팀 전체의 최종 Test 설정으로 확정된 것은 아니다.
- R0는 날짜 문장이 별도 청크에 존재하므로 공식 관계 완전성이 낮게 나타난다. K=3의 서술형 날짜 제외 관계 완전성은 91.11%.
- 동일 토큰 예산 비교에서도 정답 값의 검색 여부와 전체 관계의 확보 여부가 다르게 나타났다.
- Fixed 256, K=3의 서술형 관계 불완전 질문은 4개였다.
  - P048-Q2: 필요한 처방 청크의 검색 순위 문제.
  - P186-Q1, P192-Q1: 날짜와 처방 정보 분리.
  - P192-Q3: 처방 문장이 청크 경계에서 분리.
  - 네 질문 모두 K=5에서 관계 완전성을 충족했다.
- 현재 결과는 검색 성능에 대한 결과이며, 실제 답변 정확도 및 오연결 감소 효과는 LLM 평가 완료 후 판단한다.

#### 실제 LLM 기반 RAG 비교 실험

- 모델: `gemini-3.1-flash-lite`
- Temperature: 0
- 설정: `configs/default.yaml`의 `generation`, `rag_comparison`
- 실험 데이터: Validation 질문 90개
- 서술형과 표형을 각각 독립적으로 평가한다.
- 비교 조건:

  | 조건 ID | 청킹 방법 | 검색 조건 |
  | --- | --- | --- |
  | `full_document` | 전체 문서 | 검색 없음 |
  | `fixed_256_k3` | Fixed 256 | K=3 |
  | `fixed_256_k5` | Fixed 256 | K=5 |
  | `simple_rule_k3` | R0 | K=3 |
  | `fixed_256_b512` | Fixed 256 | Budget=512 |
  | `simple_rule_b512` | R0 | Budget=512 |
  | `fixed_256_b768` | Fixed 256 | Budget=768 |
  | `simple_rule_b768` | R0 | Budget=768 |

- 문서 형식별 720개, 전체 1,440개 답변을 생성한다.
- 기존 검색 결과를 재사용하며 모든 조건에 동일한 평가용 프롬프트 형식과 LLM 설정을 적용한다.
- 정답 및 평가용 gold 정보는 답변 생성에 사용하지 않는다.
- 기존 역할2의 답변 평가 함수를 재사용한다.

실행 방법:

```powershell
# Full-document 비교
python -m src.evaluation.run_full_document

# Token-budget 비교
python -m src.evaluation.run_token_budget

# 실제 LLM 실험 사전 확인
python -m src.evaluation.run_rag_comparison --doc-format narrative --dry-run

# 실제 답변 생성
python -m src.evaluation.run_rag_comparison --doc-format narrative --request-interval 5

# 중단된 답변 생성 재개
python -m src.evaluation.run_rag_comparison --doc-format narrative --request-interval 5 --resume

# 전체 답변 생성 완료 후 평가
python -m src.evaluation.run_rag_comparison --doc-format narrative --evaluate-only
```

표형 실험은 `--doc-format table`로 변경한다. 일일 API 할당량에 맞춰 `--max-new-answers`로 신규 답변 수를 제한할 수 있다.

결과 저장 경로:

| 실험 | 경로 (`results/retrieval-200/` 기준) |
| --- | --- |
| Top-K 검색 | `retrieval/val/` |
| Full-document | `full_document/val/` |
| Token-budget | `token_budget/val/` |
| 실제 LLM 비교 | `rag_comparison/val/gemini-3.1-flash-lite/{doc_format}/` |

실제 LLM 비교 결과는 `metadata.json`, `answers.jsonl`에 저장하고, 평가 완료 후 `evaluation/` 아래에 `answer_eval.jsonl`, `combined_results.jsonl`, `summary.json`을 저장한다.

#### 테스트 및 남은 작업

- Full-document 및 Token-budget 구현·검증 완료.
- Token-budget 관련 테스트: 192개 통과.
- Gemini API 클라이언트 테스트: 41개 통과.
- RAG 비교 통합 테스트: 1개 통과(Mock LLM 기반 답변 생성·재개·평가).
- 서술형·표형 RAG 비교 dry-run 완료.
- 실제 Gemini API 연결 및 답변 생성 확인 완료.
- 실제 LLM 답변 생성 진행 상황(2026-11-29):
  - 서술형: 451/720개.
  - 표형: 0/720개.
  - 무료 API 일일 할당량으로 인해 나누어 실행 중.
- RAG 비교 통합 테스트는 로컬 Validation 검색 결과 파일을 필요로 한다.
- 남은 작업: 실제 LLM 답변 생성 완료 → 답변 평가 → 정확도·오연결·비용 비교 및 오류 분석 → 최종 문서 갱신 → PR.

### 일반화 검증 (2026-12-02, `feat/generalization-set`)

A0가 템플릿 단서만 외운 것은 아닌지 확인하기 위해, 처음 보는 표현으로 쓴 문서에서 R0·A0 경계를 평가했다.

- 만든 방법: test 환자 30명의 같은 처방 이력을 새 표현·문장 구조·날짜 형식으로 다시 썼다 (`src/preprocess/render_generalization.py`). 정답(처방 이력)은 그대로이고 문장만 바뀐다.
  - 결과: `data/synthetic/generalization_records.jsonl`, `data/gold/generalization_record_spans.jsonl` (서술형·표형 각 30개). 문서 ID에 `-gen`을 붙여 기존 문서와 구분한다.
  - 기존 데이터 파일은 바꾸지 않았다 (생성 전후 해시 동일).
  - 제외한 것: 연도 없는 날짜, 상대 날짜("2주 뒤" 등)
- 결과 (`results/generalization/metrics.json`, 평가 코드 `src/evaluation/evaluate_generalization.py`, 기존 → 일반화)

  | 방법 | 서술형 경계 F1 | 머리말 제외 F1 | 처방 보존율 (서술형) | 표형 경계 F1 |
  | --- | --- | --- | --- | --- |
  | R0 | 0.885 → 0.786 | 1.000 → 0.897 | 1.000 → 0.967 | 0.889 → 0.771 |
  | A0 | 1.000 → 0.847 | 1.000 → 0.847 | 1.000 → 0.824 | 1.000 → 0.889 |

  - 머리말 제외 F1: 날짜·진단 문장(머리말) 경계를 뺀 처방 경계만의 F1. 처방 보존율: 처방 한 건이 한 청크 안에 온전히 들어간 비율.
- 해석
  - R0·A0 모두 새 표현에서 성능이 떨어진다.
  - A0는 약 이름 없이 시작하는 문장(예: 용량·횟수만 이어 쓴 문장)을 새 처방으로 잘라, 서술형 처방 보존율이 R0보다 낮아졌다 (0.824 vs 0.967).
  - R0는 날짜가 문장 맨 앞에 없으면 방문 경계를 놓친다 (표형 R0 하락 원인은 아직 분석하지 않음).
- ambiguous 경계 11개(서술형)는 위 F1에서 빼고 따로 보고한다 (`results/generalization/ambiguous_pairs.jsonl`, 로컬 파일).

## 7. 팀 결정 (2026-11-18)

- 약물 목록 30종 확정 (`configs/drug_list.csv`)
- 서술형 문서가 주 실험, 표형 문서는 보조 실험. 두 형식은 섞지 않고 형식별로 따로 검색한다.
- "현재" = 마지막 방문 기준. 마지막 방문에서 중단된 약은 "중단", 교체된 약은 새 약이 현재 약이다.
- 정답은 정규화된 값으로 저장하고, 채점도 정규화 값끼리 비교한다.
- 질문은 환자당 3개.
- 중단 여부(`stop`) 질문은 정답 `중단`과 `복용 중`을 같은 수로 섞는다 (전부 `중단`이면 찍어도 맞으므로, 2026-11-21).
- 근거는 질문별 필수 근거(`required_evidence_spans`)와 처방 전체 근거(`gold_evidence_spans`)로 나누고, 공식 검색 지표는 필수 근거 기준 (2026-11-21).
- AI-Hub 공식 자료(71874) 검색은 이후 확장 범위로 미룬다.
- 평가 범위 (2026-11-24): 파일럿은 학습 없는 Fixed·R0를 질문 전체로 평가, 최종은 모든 청킹 방법을 test 환자 30명 질문(90개)으로 비교하고 청크 크기·Top-K는 validation에서 고른다.
- 200명 평가 질문 (2026-11-27)
  - 환자 분할(`data/splits/patient_split.json`)마다 따로 배분한다. val·test는 파일럿과 같은 개수(용량 10 / 이전 용량 12 / 횟수 10 / 중단 24 / 복용 중 24 / 교체 10), train은 같은 비율로 늘린다. 후보 부족으로 test는 현재 용량 12 / 중단·복용 중 각 23이 됐다.
  - 분할마다 stop 정답 `중단`·`복용 중` 수를 같게 맞춘다 (최종 비교가 test만 쓰므로 test 안에서도 찍어서 맞힐 수 없어야 함).
  - hard 후보 우선 선택: 유형별 개수는 그대로 두고, 같은 유형 안에서 hard 후보(서술형 필수 근거에 flags가 있는 후보)를 먼저 고른다. 무작위 선택에서는 test hard 질문이 2개뿐이라 어려운 평가셋을 따로 보고할 수 없었다. 결과: 서술형 hard train 85 / val 18 / test 18 (test는 이전 용량 12 + 현재 용량 6).
    - 이전 용량 질문은 정답 근거가 대부분 이전 처방 참조 문장이라 전부 hard다. hard 결과는 유형별 결과와 함께 해석한다.
    - 중단·교체 질문은 템플릿상 어려운 문장에 들어가지 않아 hard가 없다. 복용 중 질문은 train 23 / val 2개가 hard이고 test에는 없다. 템플릿 변경(데이터 재생성)은 3주차에 논의한다.
  - R0는 처방 1건 = 청크 1개라 날짜 문장이 처방과 다른 청크(머리말)로 분리된다. 그래서 Top-K에 날짜 청크가 함께 검색되지 않으면 관계 완전성이 0이 된다 (함께 검색되면 1). R0 정의는 유지하고, 날짜 제외 관계 완전성을 보조 지표로 추가한다 (4절).
    - 보조 지표 필드가 없는 예전 결과(파일럿 검색 결과 등)를 다시 집계하면 보조 지표는 `None`(미산출)으로 두고, 기존 지표는 그대로 집계한다 (역할3 리뷰, 2026-11-27).
- 가상 환자 데이터 확장 (2026-11-24)
  - 200명 = `standard` 100명(방문 3~6회) + `long` 100명(방문 8~12회). 첫 진료일은 2024년부터 허용. 생성 설정은 모두 `configs/default.yaml`의 `patient_generation`에 둔다 (`--n` 옵션 없음).
  - 상태 전이 확률은 maintain 0.40 / dose_change 0.20 / drug_switch 0.20 / stop 0.20. 불가능한 상태는 빼고 나머지 비율로 다시 뽑는다. drug_switch가 0.20에 못 미쳐도 괜찮고, 스키마 규칙("빠진 약은 다시 나오지 않음")은 바꾸지 않는다.
  - 모든 환자는 stop 또는 drug_switch를 한 번 이상 가진다.
  - 2번째 방문부터는 복용 중인 약이 2~4개(방문마다 무작위)보다 적으면 신규 약으로 채운다 (긴 기록에서 약이 줄어들지 않게).
  - 그룹(`group`)은 정답 파일에만 남긴다. 분할은 그룹별로 층화하고, 분할 코드만 예외로 `patients.jsonl`의 `patient_id`·`group`을 읽는다 (CLAUDE.md).
- A안 경계 라벨
  - 판단 순서 (팀 동의, `docs/schemas.md` 5장·`make_boundary_labels.py`와 같은 내용): `record_spans.jsonl`의 `sentences`에서 이웃한 두 문장(앞 A, 뒤 B)을 비교하고, 위에서부터 처음 맞는 규칙 하나만 적용한다.
    1. 진료일이 바뀌는 곳(B가 새 방문의 날짜 문장) → `1`
    2. 같은 진료일 안에서 처방 목록(`rx_ids`)이 빈 문장(날짜·진단·표형 `처방:` 줄)이 걸린 경계 → `0`. 빈 문장은 집합 비교에 넣지 않는다
    3. B가 `prior_reference`이고 A와 `rx_ids`가 다름 → `ambiguous` (반드시 4번보다 먼저 확인: 집합 비교가 먼저 "안 겹침 → 1"로 끝내 버리지 않게)
    4. A와 B의 `rx_ids`를 집합으로 비교: 같으면 `0` / 하나도 안 겹치면 `1` / 일부만 겹치면 `ambiguous`
  - flags(`shared_attribute`, `multi_rx_sentence`, `prior_reference`)는 라벨 판단과 별개로 그대로 유지한다 (질문 hard 표시·오류 분석용). 다중 처방·공통 속성 문장도 위 집합 비교로 판단한다.
  - `ambiguous`는 이진 분류 학습에서 제외하고, 최종 평가에서는 빼지 않고 "어려운 평가 집합"으로 따로 보고한다.
  - 같은 방문의 두 번째 이후 청크에는 날짜 문장이 없다. 날짜 연결은 A2(날짜·약물 정보 추가)나 청크 메타데이터 머리말에서 다룬다.
  - 현재 데이터는 위 규칙으로 ambiguous가 0개다. 어려운 평가셋은 경계 라벨이 아니라 질문의 hard 표시(근거 span에 flags가 있는 질문)로 구성한다. 진짜 애매한 경계는 필요하면 2주차에 held_out 템플릿으로 추가 검토.
  - 이전 값과 현재 값을 한 문장에 함께 쓴 문장(예: "20mg에서 40mg으로 증량하였다") → 이전 처방 참조가 아니라 일반 처방 문장
- 할 일
  - R0(`simple_rule_chunker.py`)의 offsets 인자 제거 → 원문 텍스트만 입력으로 사용
  - 공통 문장 분리 함수 하나로 경계 라벨 생성과 추론을 통일하고, gold 문장 경계와의 일치율을 측정
- A0 이후 (2026-12-02)
  - A1·A2·Ablation은 보류한다. A3는 A0 기반으로 진행한다.
  - A3 설정은 val 튜닝으로 임계값 0.5·최대 크기 제한 없음으로 고정했다 (2026-12-03). A3 = A0로 보고한다.
  - 일반화 세트는 기존 test와 섞지 않고 별도로 보존·보고한다.
  - 일반화 세트로 드러난 약점의 재학습(표현 증강)은 이번에는 하지 않고 향후 과제로 남긴다.

### 역할3 추가 실험 작업 규칙 (2026-11-29)

아래 내용은 추가 검색·RAG 비교 실험의 구현 및 재현성 확보를 위한 작업 규칙이다. 최종 평가 조건은 팀 논의 후 확정한다.

- **데이터 분리**
  - 청크 크기, Top-K, 토큰 예산 등 비교 조건의 탐색은 Validation에서 수행한다.
  - 최종 Test 결과를 확인한 뒤 비교 조건을 변경하지 않는다.
  - 환자 단위 split을 모든 청킹 방법에 동일하게 적용한다.

- **검색 및 생성**
  - 유사도 기반 검색을 사용하는 모든 청킹 방법에서 동일한 임베딩 모델과 검색 범위를 적용한다. Full-document는 임베딩 및 유사도 검색을 사용하지 않는다.
  - 질문에 해당하는 환자와 문서 형식의 청크만 검색한다.
  - 원문과 Python 문자 오프셋을 보존한다.
  - 청킹·임베딩·검색·답변 생성에는 정답, gold 근거, distractor 정보를 사용하지 않는다.
  - 검색 결과와 답변 생성 결과를 질문 ID 및 실험 조건으로 연결한다.
  - Full-document 및 Token-budget 비교에서도 기존 공식 평가 함수를 사용한다.
  - 답변 생성에 사용하는 모델과 프롬프트 설정은 비교 조건 간 동일하게 유지한다.

- **실험 재현성**
  - 경로, 모델, seed, 실험 후보 등은 `configs/default.yaml`에서 관리한다.
  - 실험 결과와 메타데이터를 함께 저장한다.
  - RAG 비교 실험 재개 시 기존 설정, 입력 파일 해시, 프롬프트 해시의 일치 여부를 확인한다.
  - 이미 생성된 답변은 재개 과정에서 다시 생성하지 않는다.
  - 서로 다른 비교 조건의 답변은 프롬프트가 같더라도 재사용하지 않는다.
  - 답변 생성 중 오류가 발생해도 기존에 저장된 결과를 유지한다.
  - 전체 답변 생성 완료 후 답변 평가를 수행한다.

- **API 및 결과 관리**
  - Gemini API 키는 `GEMINI_API_KEY` 환경변수로 관리하며 코드·설정 파일·Git에 저장하지 않는다.
  - API 요청 한도에 맞춰 호출 간격과 실행당 신규 답변 수를 조절한다.
  - API 오류는 설정된 재시도 정책에 따라 처리한다.
  - 실험 결과와 인덱스는 `results/` 아래에 저장하며 Git에 포함하지 않는다.
  - 기존 결과를 임의로 덮어쓰거나 삭제하지 않는다.
