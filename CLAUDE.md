# CLAUDE.md

**작업 전에 `docs/project_context.md`를 먼저 읽는다.**

이 문서는 팀원들이 Claude Code로 MediLog 저장소를 작업할 때 지켜야 하는 규칙이다.

## 데이터 규칙

- `data/raw/`의 원본 데이터는 **절대 수정하지 않는다**. 전처리 결과는 `data/interim/` 또는 `data/synthetic/`에 새로 만든다.
- 정답 JSON(`data/gold/`)과 그 안의 `previous_rx_id`, `distractor_rx_ids` 필드는 **청킹·임베딩·검색 코드에서 읽지 않는다**. 평가 코드(`src/evaluation/`)에서만 사용한다. (정답을 미리 알고 만든 검색 결과는 평가 의미가 없기 때문)
  - 예외: 데이터 생성 코드(`src/preprocess/generate_patients.py`, `render_records.py`, `render_generalization.py`, `validate_records.py`)는 정답을 만들고 문장으로 옮기고 검사하기 위해 이 필드를 읽고 쓸 수 있다. 단, 문서 본문(`data/synthetic/records.jsonl`)에는 넣지 않는다.
- 청킹·임베딩·검색 코드는 `data/synthetic/records.jsonl`의 `text`만 읽는다. `data/gold/`(`patients.jsonl`, `record_spans.jsonl`)는 평가 코드와 경계 라벨 생성 코드만 읽는다.
  - 예외: 분할 코드(`src/preprocess/split_dataset.py`)는 그룹별 층화를 위해 `patients.jsonl`의 `patient_id`와 `group`만 읽는다. 분할 파일(`data/splits/`)에는 `group`을 넣지 않는다.
- status 코드 5개(`new`, `maintain`, `dose_change`, `drug_switch`, `stop`)와 ID 형식(`P001`, `P001-V1`, `P001-V1-R1` 등)은 `docs/schemas.md`를 따른다.
- AI-Hub 71874, 71875 JSON 파일은 `encoding='utf-8-sig'`로 연다 (BOM 포함).

## 코드 규칙

- 텍스트 정규화(NFKC 정규화, 공백 정리, 날짜를 `YYYY-MM-DD`로 통일, `㎎`→`mg`, "하루 두 번"/"1일 2회"/"bid" 같은 표현을 "2회/일"로 통일 등)는 반드시 `src/preprocess/normalize.py`의 함수만 사용한다. 다른 파일에서 정규화 로직을 새로 만들지 않는다.
- 문서 텍스트는 원문 그대로 청킹한다. 정규화는 채점·비교·메타데이터 추출 때만 하고, 원문을 바꾸지 않는다 (span이 어긋나지 않게).
- 시드는 항상 `configs/default.yaml`의 `seed: 42`를 사용한다.
- 경로를 코드에 직접 쓰지 않는다. `configs/default.yaml`에서 읽어온다.
- 데이터 분할은 환자 ID(`patient_id`) 단위로 하고, `data/splits/`에 저장된 분할 파일을 모든 작업자가 공통으로 사용한다 (각자 다시 분할하지 않는다).

## 브랜치/협업 규칙

- `main`에 직접 커밋/푸시하지 않는다.
- 새 기능은 `feat/작업명` 브랜치에서 작업하고, 완료되면 PR을 올려 병합한다.

## 문서/주석 규칙

- 모든 주석과 설명은 한국어로 작성한다
