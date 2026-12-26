# 실험 2: BAP D3QN 정체 원인·계산 병목·Ablation 비교

## 먼저 알아둘 점

실험 2는 B, E, F를 비교합니다. `experiment2.py`는 `train.py`와 `extended_env.py`에서 공통 코드를 가져와 각 모델을 처음부터 학습합니다.

- B는 18D 상태, 기본 단계 보상, ETA 변경/충돌 이웃을 분리한 균일 표본 추출 버퍼를 사용합니다.
- E는 18D 상태, 에피소드 종료 보상(lambda=0.1), QER-style Main/Recent 버퍼를 사용합니다.
- F는 E에 Rainbow DQN의 3-step return을 추가합니다. 최대 세 배치의 할인 보상을 합산하고, 종료 전까지 세 단계가 남지 않으면 남은 보상만 사용합니다. E와 F의 네트워크와 평가 기준은 같습니다.

공통 평가에는 `waiting + departure delay + 0.25 * abs(time move) + 0.01 * abs(position move)`를 사용합니다. 모델 간 성능은 `reference_reward`와 `total_cost`로 비교합니다.

## Windows에서 설치 후 실행

1. 저장소의 `d3qn_v3` 폴더에서 `python generate_dummy.py`로 합성 데이터를 생성합니다.
2. CMD/PowerShell에서 다음을 실행합니다.

```powershell
python -m pip install -r requirements.txt
python -u experiment2.py --models B E F --seeds 42 --episodes 5 --batch-size 2 --eval-every 5 --val-events 1 --final-events 1 --final-repeats 1 --out results_smoke
```

3. B, E, F의 5개 시드 비교는 `RUN_COMPARE_5SEEDS_WINDOWS.bat` 또는 다음 명령으로 실행합니다.

```powershell
python -u run_experiment2_parallel.py --workers 5 --episodes 12000 --max-hours-per-run 0 --eval-every 500 --out results_exp2_12k
```

- 3개 모델 × 5개 Seed = **총 15개 독립 학습**.
- `--episodes 12000`으로 각 모델·시드를 12,000 에피소드 학습합니다. `--eval-every 500`으로 1회 차와 이후 500회마다 고정 검증을 수행해 총 25번 기록합니다.
- `--max-hours-per-run 0`으로 실행별 시간 상한을 해제합니다. 15개 작업 중 최대 5개를 동시에 실행하며 최종 평가 시간이 추가됩니다.
- 모든 모델과 Seed의 정확한 Episode 수를 맞추려면 **시간 상한에 걸리지 않도록 설정**하세요. 시간 상한에 걸린 모델끼리는 학습량이 달라질 수 있어 비교 시 주의.
- `--workers 5`: 최대 5개 하위 프로세스 병렬. CPU/RAM에 따라 3~5개부터 권장.
- 더 오래 학습할 때는 `--episodes 24000 --max-hours-per-run 0`으로 변경 가능 (종료까지 상당한 시간 소요).
- 훈련이 끝나기 전에 노트북/컴퓨터를 끄면 중단됨. 여기서 백그라운드 클라우드 실행은 수행되지 않음.

## 데이터 크기

### 기존·신규 학습 데이터 비교

프로젝트 폴더에서 아래 두 명령을 순서대로 실행합니다. 각 명령은 B·E·F × 5개 시드를 실행합니다. 첫 번째는 기존 선박과 기존 이산 ETA 교란으로, 두 번째는 규모별 선박과 유형별 정규분포 ETA 교란으로 학습합니다.

```powershell
python -u run_experiment2_parallel.py --models B E F --workers 5 --episodes 12000 --max-hours-per-run 0 --eval-every 500 --out results_legacy_12k -- --data-root data --train-eta-mode legacy --eval-data-root data_structured --legacy-test-root data
python -u run_experiment2_parallel.py --models B E F --workers 5 --episodes 12000 --max-hours-per-run 0 --eval-every 500 --out results_structured_12k -- --data-root data_structured --train-eta-mode structured --eval-data-root data_structured --legacy-test-root data
```

두 조건 모두 신규 검증 세트에서 최고 체크포인트를 고릅니다. 모델·시드 폴더의 `final_test_scenarios.csv`는 공통 신규 테스트 결과, `final_test_legacy_scenarios.csv`는 공통 기존 테스트 결과입니다. 각 테스트 세트는 기본 300개 시나리오입니다. `ppt_ready/`의 기본 요약은 신규 테스트 결과를 사용하며, 기존 테스트 집계는 모델·시드별 `summary.json`의 `final_test_legacy`에서 확인합니다.

### 입력 데이터 구성

- `python generate_dummy.py`로 `data_structured/`를 생성합니다. 실험 2는 이 폴더를 기본으로 읽습니다. 기존 CSV를 선택하려면 `--data-root data`를 지정합니다. 이 경우에도 실험 2의 ETA 샘플링은 아래 분포를 사용합니다.
- 선박 유형은 소형/중형/대형을 35%/40%/25% 확률로 추출합니다. 유형별 범위 안에서 길이, TEU, QC 상한을 균일하게 추출합니다. `vessels_baseline.csv`에 유형과 물량, QC 하한·상한을 기록합니다.
- 작업시간은 준비시간(0.5 또는 1시간) + 물량 ÷ (QC 상한 × 72 TEU/시간)으로 계산합니다. 기본 배치는 ETA 오름차순, 동률이면 우선순위 내림차순으로 처리합니다. QC 상한은 개별 작업시간 계산에 사용하며 전체 QC 동시 용량 제약은 적용하지 않습니다.
- ETA 이벤트별로 routine/volatile/disruption을 56%/32%/12% 확률로 뽑습니다. 각 유형의 정규분포 평균과 표준편차는 각각 (0.35, 3.0), (1.25, 6.4), (4.0, 9.0)시간입니다. 기존 ETA에 표본을 더한 뒤 0시간 아래를 잘라냅니다. CSV 생성과 실험 2의 온라인 학습·고정 평가가 같은 분포를 사용합니다. 저장된 이벤트 유형과 유형별 건수는 `eta_events.csv`와 `manifest.csv`에서 확인할 수 있습니다.
- 기존 단일 안벽, 15m 공간 격자, CSV 형식과 데이터셋 조건을 사용합니다.
- Train 12 + Validation 12 + Test 12 = 총 36개 데이터셋 (선박 수 85,90,95,100 × 선석 길이 1500,1755,2000)
- Train 전체 1,110개 선박 레코드. Episode마다 12개 데이터셋 중 하나를 선택하고 ETA 1~20건을 새로 샘플링함.
- **최종 평가:** 각 Test/Val 세트 12개 × ETA 변경 건수 1,5,10,15,20 × 시나리오 반복 5 = 각 모델/Seed당 **300개 시나리오**. 모든 모델·Seed는 공통 고정 시나리오로 비교.
- **중간 검증:** Val 12개 × ETA 변경 5,10,20 × 반복 1 = 36개/평가 (기본 1,000 Episode 간격). 중간 검증과 최종 300개 평가는 구분됨.
- Greedy도 동일한 Test 300개 시나리오에서 비교하며, 두 방법 모두 기존 MaxRects 후보 생성 방식을 사용함.

## 결과 파일 — 이전 실험 누락사항 보강

실행 폴더 `results_exp2_12k/run_B_42/model_B/seed_42/` 등을 확인하세요.

| 파일 | 내용 |
|---|---|
| `config.json` | 실험 하이퍼파라미터, 데이터 개수 및 12개 조건 |
| `train_detailed.csv` | **매 Episode**: 데이터셋·ETA건수·배정 Action·기존 기준 Reward·실제 학습 Reward·대기·출항지연·수정비용·Loss·평균/95% TD-error·Q 예측/Target·Gradient norm·ε·후보 수·버퍼 저장/추출 누계·알고리즘별 호출·ms·총 Episode시간·누적시간 |
| `validation_history.csv` | 평가 Episode, 동일한 고정 시나리오 Reward/ETA, 최적 체크포인트, 비용 구성, 검증 시간 |
| `validation_best_scenarios.csv` | 최고 모델 갱신 시 36개 중간 검증 시나리오 상세 |
| `best.pt` | 최고 Validation 모델 |
| `latest_checkpoint.pt` | 가장 최근 모델 + optimizer (정확한 전체 Resume 아님) |
| `final_test_scenarios.csv` | **300개 시나리오별** 평균이 아닌 개별 비용·ETA건수·재계획수·전후 시간/위치 수정량·호출 횟수·실행시간 |
| `final_test_actions.csv` | 각 시나리오 **매 Action**: 선택 선박, 후보 수·순위, Greedy 최저 즉시비용, 선택 후보 비용, 시간/위치, Q-value |
| `final_validation_scenarios.csv` | 최종 300개 Validation 시나리오 상세 |
| `summary.json` | 데이터 규모, 학습 횟수, 업데이트 수, 최고 모델 시점, 비용 및 계측 요약 |
| `FAILED_*.txt` | 실패 시 파이썬 Traceback |
| `console.log` | 실시간 콘솔 원본 |

별도 명령어 없이 `run_experiment2_parallel.py`를 실행하면 학습 실행이 하나 끝날 때마다 `ppt_ready/` 보고서를 자동 갱신하고, 전체 실행 완료 후 최종 결과를 다시 생성합니다.

- `00_model_summary.csv`: 모델별 Test Reward 평균·표준편차·학습시간
- `01_seed_training_test_comparison.csv`: 15개 모델/Seed 조합별 학습량·성능
- `02_validation_curves.csv` 및 `model_X_validation.png`: Seed별 중간 검증 추이
- `03_component_timing_by_episode.csv`: 세부 호출 횟수·시간
- `greedy_reference.txt`: Greedy 공통 기준

## 수치 해석 시 주의

1. `collision_pairs_detected` = **재계획 이전의 충돌 탐지 결과**, 최종 충돌 건수나 `rect_overlap()` 호출 수가 아님. 최종 결과는 `env.validate()`에서 ETA/선석 범위/겹침을 검증하고 위반 시 **오류** 처리.
2. `maxrects_ms`, `rect_overlap_ms`, `prune_ms`는 **중첩 시간**임. 세 값을 합해 전체 시간 비율 100%로 해석하면 안 됨. `elapsed_seconds`와 함께 보세요.
3. 18D State는 추가적인 Empty Box 탐색을 만들지 않고 **후보 생성 시 계산된 MaxRects 결과**를 최대한 재사용함. 72시간 창으로 잘라 요약함.
4. QER는 **프로젝트용 시범 우선순위 구현**임. Main에서 TD-error·후보 희소성·선택비용 이점, Recent에서 최신 경험을 사용함. 기존 Main/Recent 아이디어를 구현한 것이며 검증된 QER 표준 공식이라고 주장하면 안 됨.
5. `final_test_scenarios.csv`는 같은 시나리오이지만 학습 Seed별 모델 평가 결과임. 독립적인 1,500개 해상 교통 시나리오로 잘못 표현하지 마세요.
6. B와 E는 같은 18D 상태를 사용합니다. 두 모델의 성능 차이는 종료 보상과 리플레이 버퍼를 함께 바꾼 효과입니다.
7. 동일 Episode 수 비교와 동일 시간 비교를 구분하세요. 18D 및 QER은 계산 오버헤드가 발생할 수 있음.
8. 이 ZIP은 이전 15시간 모델 파라미터를 자동으로 읽어 이어서 학습하지 않음. **각 변형은 처음부터 다시 학습**하며 기존과 달리 300개 평가 시나리오를 사용함.
9. QC·draft·tide·frozen 운영 제약은 이 단순화 모델에 구현되지 않았음.
10. 일부 학습 중간 이후 종료 시 `latest_checkpoint.pt`는 네트워크·optimizer를 포함하나, Replay Buffer·모든 RNG 상태까지 복구하는 **정확한 이어서 학습 기능은 제공하지 않음**.
