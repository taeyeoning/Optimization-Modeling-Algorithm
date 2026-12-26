# 논문 명시 사항과 사용자 요청의 적용 결정

근거 문서: *Multiple Container Terminal Berth Allocation and Joint Operation Based on Dueling Double Deep Q-Network*, 3.3–3.8절, Algorithm 1, Table 1–4, 4.2절. 문서의 제안은 참조 정보이며 구현 범위와 변경 방향은 사용자의 최신 요청을 따랐습니다.

## 1. Empty Box / Chain Recovery 대신 적용한 액션

사용자 조건은 “논문에서 방식을 설명했다면 그대로, 설명하지 않았다면 Empty Box”입니다. **3.4절 Eq.(29)–(30)은 터미널의 i번째 선석 지점 또는 wait를 명시**합니다. 4.2절은 10m 공간 단위와 15분 시간 단위를 명시합니다. 따라서:

- 활성 D3QN의 action은 `sum(Nq)+1`, 터미널/10m 위치와 wait입니다.
- Chain Recovery 후보 선택을 활성 경로에서 제거했습니다.
- 논문에 이미 액션 방식이 있으므로 Empty Box 후보 scorer로 대체하지 않았습니다.
- 길이·수심·QC·시간 조건에 맞지 않는 지점 선택은 3.4절 설명처럼 wait로 처리합니다.
- QC 대수는 action의 차원에 넣지 않고 사전 규칙이 결정합니다.

`run.py`, `python -m event_replan`, `harbor-replan`은 모두 이 경로를 사용합니다. `harbor_replan`의 이전 후보 코드와 가중치는 과거 실험 재현용으로 남겼으며 기본 경로에서 호출하지 않습니다.

## 2. Reward

3.5절 Eq.(31)의 `G − (Twi + Tqq')`를 그대로 사용합니다. 계획 변경·출항 지연을 임의로 추가하지 않습니다. gamma=.9, epsilon=.01, lr=.0001, replay10000, batch128, c100, K300, warmup>200, MSE는 paper 학습 코드를 재사용합니다.

G의 숫자, wait/invalid 행동 보상은 원문에서 확정하지 못했습니다. G=`horizon+최대 transfer`, wait=0이라는 선택을 설정/audit에 기록합니다. 출력의 변경량/지연량은 평가용이고 보상이 아닙니다.

## 3. 이벤트 트리거

Algorithm 1은 시간 t마다 도착 목록과 접안 목록을 계산하고, 완료 선박을 제거한 뒤 도착 선박을 우선순위순으로 처리합니다. 원문은 독립적인 이벤트 콜백 또는 ETA 갱신 충돌 검사 알고리즘을 제시하지 않습니다. 4.2절은 ETA와 실제 도착이 같다고 가정합니다.

| 사건 | 구현의 근거와 처리 |
|---|---|
| 선박 도착 | Algorithm 1의 도착 목록 처리와 대응. 실제 arrival 이벤트 또는 알려진 ETA 도달 시 처리 |
| 선석이 비었을 때 | Algorithm 1의 작업 완료/선박 제거와 대응. 자동 완료 또는 실제 berth_freed 이벤트 |
| QC가 가용 상태가 됨 | 작업 완료 시 자원 해제 + 사용자가 요청한 독립 qc_released 이벤트. 정리 중 QC 먼저 해제도 지원 |
| ETA 갱신 후 충돌 | 원문에 없는 사용자 요청 확장. 변경 ETA로 예상 점유 구간을 이동시킨 뒤 공간·시간 중첩 및 QC 초과 검사 |

ETA 충돌이 없으면 D3QN 재계획은 실행하지 않습니다. 필요한 로컬 예약 시간 이동과 갱신 정보만 반영합니다. 같은 시각 사건은 모아 처리해 정상 완료의 선석/QC 해제를 중복 실행하지 않습니다. 수학적으로 이미 불가능한 frozen/ETD 위반은 별도 실패로 구분합니다.

## 4. Frozen / 신규 선박

원문은 접안 후 이동하지 않는다고 가정하지만, **접안 N시간 전 예약 고정이나 ETA 불확실성에 따른 부분 복구는 제시하지 않습니다**. 사용자 요청에 따라 N을 `--freeze-hours`/experiment 필드로 받습니다. 실제 사건 시각의 `start <= now+N`을 포함 경계로 고정합니다. 실제 작업 중·완료와 명시적 frozen도 고정합니다.

신규 선박을 위한 고정 크기 슬롯·presence mask·기존 인덱스 보존과 과거 관측 칸 0 채우기는 재계획 확장입니다. max_vessels는 실험 시작 시 정하고 checkpoint에 포함합니다.

## 5. QC 규칙과 작업시간

논문의 수리모형은 QC min/max·터미널 총량 제약을 제시하고 4.2절은 작업시간이 물량과 QC 수에 의존한다고 설명합니다. Table 4의 단일 QC 처리율은 72 TEU/h입니다. **Algorithm 1과 action 정의에는 선박별 QC 대수를 선택하는 구체적 배분 규칙이 충분히 제시되어 있지 않습니다.**

따라서 사용자가 요청한 규칙을 구현했습니다.

- max_available: 전 작업 구간에서 가능한 가장 큰 QC 대수
- fixed: 지정 대수, 선박 min/max 제한 적용. 현재 부족하면 대기
- proportional: 현재 대기 선박 물량(TEU) 비례, 올림과 min/max 적용, 전 구간 feasibility 확인

새 배정 시 `duration = setup + crane_hours / qc`로 재계산합니다. 물량 미입력 시 입력 duration/qc에서 crane-hours를 복원합니다. 이 역비례 처리시간 모델, setup 처리 및 비례 배분의 반올림 규칙은 구현 선택이며 원논문의 미공개 코드를 재현했다고 표현하지 않습니다.

작업 중인 선박을 규칙으로 임의 중단하거나 QC를 재배분하지 않습니다. 실제 전체 QC 해제 관측은 qc_end에 반영하고 berth end는 유지할 수 있습니다. 부분 해제는 별도 실제 스냅샷이 필요합니다. 관측된 실제 자원 해제는 기존 예측 소요시간보다 우선합니다.

## 6. 상태와 네트워크

논문 Bq/E/Vs의 LSTM/Transformer encoder와 학습식을 공유합니다. 새 state에는 사건 직전 계획·ETA 변화·frozen·QC/workload·presence·사건 종류를 추가하고 FC256 운영 상태 분기를 연결했습니다. 이 부분은 새로운 재계획 입력 확장이며 원문 Table 2 전체와 동일한 구조로 표시하지 않습니다.

추론에서는 학습 때 선택한 실험 설정을 자동 복원하며 다른 설정의 checkpoint 사용을 거부합니다. baseline 초기 가중치를 활용할 때는 동일 shape encoder tensor만 복사하고 새 입력/출력 부분은 별도 학습합니다. 기존 후보형 MLP checkpoint는 직접 사용할 수 없습니다.
