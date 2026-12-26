# 논문 기반 D3QN 이벤트 재계획

현재 활성 코드는 `event_replan/`이고 진입점은 **`run.py`**입니다. 논문 기준 `paper_baseline/`의 LSTM/Transformer 및 Dueling Double DQN 학습 코드를 재사용하고, 운영 스냅샷·예약 고정·신규 선박 padding·규칙 기반 QC·이벤트 트리거를 연결했습니다.

[모델 구조와 ETA 데이터 생성 기준](MODEL_AND_DATA.md)에 상태 벡터, 네트워크 차원, 액션·보상, 생성 분포와 데이터 분할을 정리했습니다.

논문 3.4절이 선석 지점+wait를 명시하므로 사용자의 조건에 따라 **동일한 액션 표현을 유지**합니다. 활성 경로에는 Chain Recovery나 Empty Box 후보 선택이 없습니다. 원문과 확장의 구분은 [PAPER_MAPPING.md](event_replan/PAPER_MAPPING.md)에 기록했습니다.

## 처음 실험 설정과 실행

저장소 루트 폴더에서 실행합니다. 저장소에서 직접 실행하는 데 필요한 외부 패키지는 `python -m pip install -r d3qn_v2/requirements.txt`로 설치합니다. 아래 명령의 `--device cuda`는 CUDA가 활성화된 PyTorch 환경에서 사용합니다. 기기를 지정하지 않으면 CLI는 `cpu`를 사용합니다.

```powershell
# 재계획 에피소드 100,000회 학습과 5,000회마다 검증
python d3qn_v2/run.py train --input d3qn_v2/datasets/eta_v1 --episodes 100000 --validate-every 5000 --reward-window 500 --seed 42 --device cuda --output d3qn_v2/runs/eta_seed_42

# 검증으로 고른 체크포인트를 최종 테스트 분할에서 평가
python d3qn_v2/run.py evaluate --input d3qn_v2/datasets/eta_v1 --split test --policy dqn --checkpoint d3qn_v2/runs/eta_seed_42/best_validation.pt --device cuda --output d3qn_v2/runs/eta_seed_42/test

# 한 운영 시나리오 재계획
python d3qn_v2/run.py run --input d3qn_v2/datasets/eta_v1/train/train-0001.json --policy dqn --checkpoint d3qn_v2/runs/eta_seed_42/best_validation.pt --output d3qn_v2/runs/event_dqn

# 설정 확인
python d3qn_v2/run.py parameters --freeze-hours 2 --qc-policy fixed --fixed-qc 3 --max-vessels 128
```

`train`과 `evaluate`의 기본 입력은 저장소에 `datasets/eta_v1/manifest.json`이 있을 때 해당 데이터셋입니다. `train`은 데이터셋 폴더·manifest 또는 단일 시나리오 JSON을 받을 수 있습니다. `evaluate`와 주기 검증은 분할이 있는 데이터셋을 사용합니다. 개별 운영 계획을 확인할 때는 `run --input`으로 시나리오를 지정합니다. 설치형 명령을 사용하려면 `python -m pip install -e ./common -e ./d3qn`으로 설치합니다. `harbor-replan`과 `harbor-paper-baseline`은 각각 `run.py`와 `paper_run.py`에 해당합니다.

### 학습 예산과 시나리오 순회

`train`의 **1,200개 시나리오**는 초기 운영 상태와 이벤트를 담은 입력 파일 수입니다. `--seed 42`를 사용한 한 번의 실행은 모델 하나를 학습합니다. 학습 시나리오를 그 시드로 섞고 순회가 끝날 때마다 다시 섞어서, **재계획 에피소드 100,000회**가 끝날 때까지 반복합니다.

이벤트가 시작한 재계획 하나가 에피소드 한 회입니다. 한 시나리오에서 여러 번 재계획할 수 있고, 성공이나 실패로 종료된 재계획을 셉니다. 재계획 중 선석 위치 또는 대기를 한 번 선택하면 환경 스텝과 replay 전이가 하나씩 쌓입니다. 예산을 채운 뒤 남은 시나리오 이벤트는 처리하지 않으며, `training.csv`의 `truncated_by_episode_budget`에 기록합니다.

`--rounds`는 시나리오 실행 횟수를 지정하는 별도 모드로 `--episodes`와 동시에 지정할 수 없습니다. 두 예산 옵션을 생략한 CLI 호출은 논문 설정의 `rounds`를 사용하며 기본값은 300입니다. 에피소드 기준 실험 명령에는 `--episodes 100000`을 명시합니다. `experiment.json`에 실제 예산 단위와 값, 시나리오 실행 횟수, 누적 에피소드와 환경 스텝 수가 기록됩니다.

### 학습 곡선과 체크포인트 선택

`--validate-every 5000`을 지정하면 학습 전(0회)과 매 5,000에피소드에 같은 `validation` 시나리오 240개를 D3QN의 탐험 없는 정책으로 평가합니다. 마지막 에피소드가 검증 간격에 맞지 않으면 종료 후 한 번 더 평가합니다. 검증 중에는 replay buffer와 모델을 업데이트하지 않으며, 검증에서 실행한 재계획은 학습 에피소드 예산에 포함하지 않습니다. 검증 시나리오 성공률이 가장 높은 모델을 `best_validation.pt`에 저장합니다. 동률이면 더 최근 에피소드의 모델을 보관합니다. `checkpoint.pt`에는 마지막 학습 가중치가 저장됩니다.

| 출력 | 내용 |
|---|---|
| `training.csv` | 시나리오 실행별 에피소드 수, 전이 수, 누적 스텝과 MSE |
| `training_episodes.csv` | 에피소드별 누적 보상, 성공 여부, 행동 수, 누적 환경 스텝과 업데이트 수 |
| `validation_curve.csv` | 주기 검증 사용 시 검증 시점별 성공률과 평가 건수 |
| `learning_curves.png` | 학습 보상의 이동평균과 주기 검증 사용 시 검증 성공률을 같은 에피소드 축에 표시한 그래프 |

보상 곡선의 기본 창은 500에피소드이며 초기에는 그때까지 쌓인 값으로 평균을 계산합니다. 여러 시드로 비교하려면 `--seed`와 `--output`을 바꿔 각각 학습한 뒤 같은 이동평균 창으로 그래프를 합칩니다.

```powershell
python d3qn_v2/run.py plot-training --runs d3qn_v2/runs/eta_seed_42 d3qn_v2/runs/eta_seed_77 d3qn_v2/runs/eta_seed_123 --reward-window 500 --output d3qn_v2/runs/eta_seed_comparison.png
```

학습 보상은 배정별 보상의 합이므로 에피소드에서 배정하는 선박 수에도 영향을 받습니다. 여러 시드에서 검증 성공률이 안정되는지를 함께 보고, 설정과 체크포인트를 고른 다음 `test` 240개로 최종 성능을 평가합니다.

### 최종 테스트에서 Greedy와 비교

위 `evaluate --split test --policy dqn` 명령은 한 시드의 D3QN 체크포인트와 프로젝트의 Greedy 휴리스틱을 동일한 테스트 시나리오 및 예약 고정·QC 조건에서 평가합니다. 아래 파일을 테스트 출력 폴더에 저장합니다.

| 출력 | 내용 |
|---|---|
| `evaluation.csv`, `evaluation.json` | D3QN의 시나리오별 평가 결과와 전체 평가 요약 |
| `test_comparison.png` | 두 정책의 계획 성공률, ETA 변경당 보상, 공통 성공 사례의 평균 대기·이송 시간 |
| `comparison.json` | 정책별 지표와 D3QN−Greedy 차이, 개선·동률·악화·양쪽 실패 건수 |
| `comparison.csv` | 시나리오별 두 정책의 결과, 보상, 최종 계획의 대기·이송 시간과 차이 |

ETA 변경당 보상은 재계획에서 발생한 전체 보상 합을 입력 테스트 시나리오의 전체 ETA 변경 건수로 나눕니다. 재계획을 일으키지 않은 ETA 갱신도 분모에 포함되며, 재계획이 실패하기 전에 얻은 보상도 합계에 들어갑니다. 성공한 최종 계획의 시간은 모든 선박의 `max(0, 배정 시작 − ETA)`와 선호 터미널에서 실제 배정 터미널까지의 이송시간을 더해 계산합니다. 두 정책 모두 성공한 시나리오에서 이 시간을 짝지어 비교하고, 한 정책만 성공하면 그 정책을 더 나은 결과로 셉니다. 한 시드 학습은 해당 실행의 성능을 보여주며, 시드별 학습 변동은 별도 학습 반복으로 추정할 수 있습니다.

실험 기본값은 `freeze_hours=2`, `max_vessels=128`, `qc_policy=max_available`, `fixed_qc=2`입니다. 입력 JSON의 `experiment` 또는 위 CLI flag로 지정합니다. 명시한 flag가 우선입니다. checkpoint 추론에서는 **저장된 실험 설정이 기본값**이고, 다른 설정을 명시하면 호환성 검사에서 거부합니다. 실험 시작 때 정한 값이 중간에 조용히 바뀌지 않습니다.

학습 설정은 `--settings d3qn_v2/paper_baseline/table3.json`으로 지정할 수 있습니다. 기본값은 γ 0.9, Adam 학습률 0.0001, target 복사 주기 100전이, 탐험 확률 0.01, replay 용량 10,000, 배치 128, warmup 200전이와 MSE 손실입니다. 초기 배정의 `paper_baseline_v1`과 현재 재계획의 `event_replan_v1`은 서로 다른 체크포인트 형식을 사용합니다.

## 예약 고정의 의미

각 실제 이벤트 시각 `now`에서 `start <= now + N`인 기존 예약을 고정합니다. 경계를 포함하며 작업 중/완료 선박과 명시적 frozen도 고정합니다. **가상 계획 시각이 진행되는 동안 고정 구간을 계속 넓히지는 않습니다.** 다음 실제 이벤트에서 다시 계산합니다.

고정 예약의 위치·터미널·시작/종료 시각·QC는 계획 정책이 변경하지 않습니다. 실제 완료/해제 관측이 들어오면 그 사실을 먼저 반영합니다. ETA가 고정 예약 시각보다 늦어져 예약을 지킬 수 없으면 `frozen_eta_conflict`로 실패하고 예약을 임의로 이동하지 않습니다.

## QC 규칙과 작업시간

D3QN은 **선박의 선석 지점 또는 wait만 선택**합니다. 선택한 위치/시각에서 다음 규칙이 QC 대수를 결정합니다.

| 규칙 | 결정 방식 |
|---|---|
| `max_available` | 선박 min/max와 가용량을 지키는 가장 큰 QC 수 |
| `fixed` | 지정한 fixed_qc를 선박 min/max 및 터미널 물리 상한으로 제한한 값. 현재 부족하면 대기 |
| `proportional` | 같은 터미널에 배정 가능한 현재 대기 선박들의 물량 비율로 가용 QC 배분, 올림 후 min/max 적용 |

현재 순간뿐 아니라 **제안한 작업 구간 전체**의 QC 총량과 미래 frozen 예약을 검사합니다. 최대/비례 규칙은 한 단계씩 QC 수를 낮춰 feasible한 값을 찾습니다. fixed는 가용량 부족을 이유로 임의의 더 작은 대수로 바꾸지 않습니다.

각 선박에는 다음 필드를 추가할 수 있습니다.

```json
{
  "id": "NEW", "eta": 2.5, "length": 150, "draft": 11,
  "duration": 4, "etd": 24, "qc": 2,
  "min_qc": 1, "max_qc": 4, "cargo_teu": 576,
  "productivity": 72, "setup_hours": 0
}
```

총 작업량은 `cargo_teu / productivity` crane-hours입니다. `crane_hours`를 직접 주거나, 물량이 없으면 `(기준 duration − setup_hours) × 기준 qc`로 계산합니다. 물량 비례 규칙의 비율은 TEU 기준입니다.

```text
새 duration = setup_hours + crane_hours / 배정 QC 수
```

`min_qc` 기본값은 1, `max_qc`가 없으면 입력 `qc`가 상한입니다. 안전한 상한을 알 수 없으므로 임의로 무제한 증설하지 않습니다. 더 많은 QC를 허용하려면 max_qc를 입력합니다. 작업 중인 선박의 QC를 규칙으로 임의 회수/재배분하지 않습니다. 미접안 선박 배정 시 변경하고, 진행 중인 자원은 실제 해제 이벤트를 따릅니다.

`qc_released`는 해당 선박의 **QC 전체가 해제됨**을 뜻합니다. 선석 정리 중 QC만 먼저 해제할 수 있어 `Assignment.qc_end`를 별도로 저장합니다. 선석은 end까지 점유합니다. 부분 QC 해제는 전체 해제로 오해하지 않고 오류로 처리하므로, 필요한 경우 실제 수정 스냅샷을 입력해야 합니다.

## 이벤트 트리거

데이터셋의 [운영 시나리오](datasets/eta_v1/train/train-0001.json)에서 입력 구조를 볼 수 있습니다.

학습용 ETA 갱신 데이터, 입력 필드, 연구 출처와 재생성 명령은 [ETA 시나리오 설명](datasets/README.md)에 있습니다.

| type | 의미 / 처리 |
|---|---|
| `arrival` | 선박 도착. 미등록 선박이면 ship 정보로 등록하고 새 슬롯에 추가 |
| `berth_freed` | 선박의 실제 선석 사용 완료. 선석과 해당 QC를 해제 |
| `qc_released` | QC가 가용 상태가 됨. 선석 정리가 남아 있어도 QC만 해제 가능 |
| `eta_updated` | ETA 갱신 후 예상 점유 구간의 공간·시간 충돌 또는 QC 초과가 있을 때만 재계획 |
| `replan` | 해당 시각에 명시적으로 재계획 요청 |

ETA 갱신은 기존 예약 시작을 `max(기존 시작, 새 ETA)`로 예상 이동시켜 충돌을 검사합니다. 충돌이 없으면 DQN 재계획을 하지 않고 해당 예약의 로컬 시간 이동만 반영합니다. 이 이동 자체가 hard ETD/계획기간을 위반하면 성공으로 발행하지 않습니다. ETA가 빨라졌다고 기존 예약을 자동으로 앞으로 당기지는 않습니다. 실제 도착이 확인된 선박의 이후 ETA 예측은 실제 도착값을 덮어쓰지 않습니다.

```json
{
  "events": [
    {"type": "eta_updated", "time": 2, "ship_id": "V1", "new_eta": 9},
    {"type": "arrival", "time": 2.5, "ship_id": "V2"},
    {"type": "qc_released", "time": 3, "ship_id": "F"},
    {"type": "berth_freed", "time": 4, "ship_id": "F"}
  ]
}
```

예시의 `events`를 운영 스냅샷에 추가합니다. 이미 등록된 선박의 도착은 `ship_id`를 사용하고, 신규 선박의 도착은 `ship`에 선박 정보를 넣습니다. 같은 시각 이벤트는 자원 해제→도착→ETA 순으로 반영한 뒤 필요하면 한 번 재계획합니다. `until`까지 실행하면 알려진 ETA 도착과 예정 작업·QC 완료도 자동 이벤트로 처리합니다. 정상 완료에서 선석·QC가 함께 해제되면 하나로 묶습니다. 단일 시나리오를 `run --no-auto-events`로 실행하면 명시된 사건만 처리합니다.

오프라인 runner는 명시적 사건이 바꾸기 전까지 예측 계획이 실행된다고 가정합니다. 실제 운영 시스템에서는 실제 도착·완료·QC 해제 관측과 수정된 스냅샷을 전달해야 합니다. 가상 재계획 시계가 끝까지 진행되어도 실제 운영 시각은 미래로 점프하지 않습니다.

## State와 padding

기존 Bq/E/Vs의 최근 10개 관측에 다음 운영 상태를 연결합니다.

- 현재/이전 ETA와 변화량, ETD, 우선순위
- 사건 직전 최신 계획과 현재 배정의 터미널·위치·시각
- frozen, 도착, 충돌 대상, QC 가용량
- 선박별 작업량·QC min/max·현재 QC
- 실제 이벤트 시각, 고정 구간 N, QC 규칙, 트리거 종류

`max_vessels` 크기의 고정 배열에 빈 칸을 0으로 padding하고 presence mask를 적용합니다. 신규 선박은 뒤의 빈 슬롯에 추가하고 기존 선박 인덱스는 바꾸지 않습니다. snapshot 저장/복원에서도 slots를 유지합니다. 관측 이력의 신규 선박 과거 칸은 0이며 미래 관측으로 채우지 않습니다. 최대 슬롯을 넘으면 명시적 오류이며 조용히 선박을 버리거나 네트워크 차원을 바꾸지 않습니다.

신규 state는 paper encoder의 출력에 별도 FC256으로 통합합니다. 새로운 규칙/상태를 담는 추가 구조이며 원논문 네트워크 전체가 문자 그대로 동일하다고 주장하지 않습니다. `--init-from-baseline 파일.pt`는 모양이 같은 encoder tensor만 초기화하며 새로운 운영 state/output head는 별도 학습합니다. 복사한 tensor 이름도 기록합니다.

## Reward와 복구 범위

배정 시 논문 Eq.31 그대로 다음을 사용합니다.

```text
r = G − (선박 대기시간 + 터미널 이송시간)
```

계획 변경 비용이나 출항 지연 비용을 보상에 추가하지 않습니다. 이 값들은 결과의 보조 평가 지표일 뿐입니다. wait/invalid-as-wait 보상 0과 G의 수치는 원문 미기재 선택을 이어받았으며, G는 기본 `horizon + 최대 이송시간`입니다. 학습 할인율은 .9입니다. 기존 비용차 보상 및 gamma=1은 활성 경로에 사용하지 않습니다.

재계획은 frozen 예약을 유지하고 **미고정 미래 예약 전체를 다시 배정**합니다. 도착·대기 선박은 우선순위 내림차순, ETA 오름차순, 선박 ID 순으로 처리합니다. 행동 마스크는 D3QN이 선석을 고르기 전에 배정 불가능한 위치를 제외합니다. 학습의 탐험, 검증·테스트의 행동 선택, Double DQN의 다음 상태 행동 선택에 적용되며 대기는 항상 가능합니다.

## 결과·검증

단일 시나리오의 `run` 명령은 `result.json`에 사건별 trigger 여부·충돌 선박·고정 선박·배정/QC·검증 결과를 기록합니다. `experiment.json`에는 처음 선택한 N/QC/padding/학습 설정과 seed를 저장합니다. 성공 시 `snapshot.json`과 QC·작업량·duration이 포함된 `schedule.csv`도 생성합니다. 실패 시 assignments는 null이고, 부분 forecast를 유효 계획으로 발행하지 않습니다.

기존 후보형/chain 구현을 재현하려면 `legacy_run.py`로 별도 학습합니다. CPLEX의 `compare` 명령은 이 후보형 모델을 사용합니다. 현재 이벤트 재계획 정책과 CPLEX를 비교할 때는 QC 대수와 작업시간 조건을 맞춰야 합니다.
