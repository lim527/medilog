# CLAUDE.md

이 문서는 팀원들이 Claude Code로 MediLog 저장소를 작업할 때 지켜야 하는 규칙이다.

## 데이터 규칙

- `data/raw/`의 원본 데이터는 **절대 수정하지 않는다**. 전처리 결과는 `data/interim/` 또는 `data/synthetic/`에 새로 만든다.
- 정답 JSON(`data/gold/`)과 그 안의 `previous_rx_id`, `distractor_rx_ids` 필드는 **청킹·임베딩·검색 코드에서 읽지 않는다**. 평가 코드(`src/evaluation/`)에서만 사용한다. (정답을 미리 알고 만든 검색 결과는 평가 의미가 없기 때문)
- AI-Hub 71874, 71875 JSON 파일은 `encoding='utf-8-sig'`로 연다 (BOM 포함).

## 코드 규칙

- 텍스트 정규화(NFKC 정규화, 공백 정리, 날짜를 `YYYY-MM-DD`로 통일, `㎎`→`mg`, "하루 두 번"/"1일 2회"/"bid" 같은 표현을 "2회/일"로 통일 등)는 반드시 `src/preprocess/normalize.py`의 함수만 사용한다. 다른 파일에서 정규화 로직을 새로 만들지 않는다.
- 시드는 항상 `configs/default.yaml`의 `seed: 42`를 사용한다.
- 경로를 코드에 직접 쓰지 않는다. `configs/default.yaml`에서 읽어온다.
- 데이터 분할은 환자 ID(`patient_id`) 단위로 하고, `data/splits/`에 저장된 분할 파일을 모든 작업자가 공통으로 사용한다 (각자 다시 분할하지 않는다).

## 브랜치/협업 규칙

- `main`에 직접 커밋/푸시하지 않는다.
- 새 기능은 `feat/작업명` 브랜치에서 작업하고, 완료되면 PR을 올려 병합한다.

## 문서/주석 규칙

- 모든 주석과 설명은 한국어로 작성한다
