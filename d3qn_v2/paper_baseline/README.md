# 논문 기준 D3QN baseline

사용자가 제시한 Algorithm 1, Table 1–3, 3.3–3.8절 및 4.2절에서 **명시된 학습 파라미터·관측 길이·네트워크 차원·시공간 단위를 맞춘 별도 구현**입니다. 기존 `../harbor_replan/`은 Empty Box / Chain Recovery 재계획 변형이며 별도로 보존했습니다.

논문에 공개되지 않은 설정과 가변 QC/작업시간 결합은 아래에 따로 표시합니다. 동일 파라미터를 구현한 것과 논문의 모든 세부 구현·실험 데이터를 동일하게 재현한 것은 구분합니다.

## 실행

저장소 루트 폴더에서 실행합니다. `$baselineInput`에 시각 0의 초기 배정 입력 JSON 경로를 지정합니다.

```powershell
# 표 3 및 공개된 구조 설정 일치 여부, 미기재 항목에 대한 선택을 출력
python d3qn_v2/paper_run.py parameters

# 논문 파라미터로 300회 학습: 원본 데이터가 없어 기본 입력은 예시 4척
python d3qn_v2/paper_run.py train --input "$baselineInput" --settings d3qn_v2/paper_baseline/table3.json --output d3qn_v2/runs/paper_train

# 학습한 새 baseline 모델로 초기 계획 생성
python d3qn_v2/paper_run.py solve --input "$baselineInput" --policy dqn --checkpoint d3qn_v2/runs/paper_train/checkpoint.pt --output d3qn_v2/runs/paper_dqn

# 환경과 입력 형식만 확인하는 휴리스틱 예제: DQN 결과로 해석하지 않음
python d3qn_v2/paper_run.py solve --input "$baselineInput" --policy heuristic --output d3qn_v2/runs/paper_heuristic
```

`paper_run.py`는 논문 기준 초기 배정, `run.py`는 이벤트 재계획, `legacy_run.py`는 과거 후보 기반 재계획의 진입점입니다. 초기 배정 추론에는 동일한 환경 설정으로 학습한 `paper_baseline_v1` 체크포인트를 지정합니다. [모델 구조와 ETA 데이터](../MODEL_AND_DATA.md)

## 명시된 파라미터

| 근거 | 항목 | 구현값 |
|---|---|---:|
| Table 3 | 할인율 gamma | 0.9 |
| Table 3 | 학습률 | 0.0001 |
| Table 3 | Target 갱신 주기 c | 100 |
| Table 3 | 학습 epsilon | 0.01 고정 |
| Table 3 | Replay 용량 | 10,000 |
| Table 3 | Mini-batch | 128 |
| Table 3 | 학습 라운드 K | 300 |
| Algorithm 1 | 학습 시작 | total_steps > 200 |
| Eq.34 | 손실 | MSE |
| Eq.38/39 | 학습 구조 | Dueling + Double DQN, terminal bootstrap 제외 |
| 3.3절 | 관측 이력 | 현재 포함 최근 10개 시각 |
| Table 2 | LSTM 두 분기 | 각각 hidden 256 |
| Table 2 | 정적 정보 FC1 / 통합 FC2 | 256 / 512 |
| Table 2 | Transformer 차원 | 1024를 d_model로 해석 |
| 4.2절 | 공간 / 시간 / 계획 기간 | 10m / 15분 / 168시간 |

출력 `runs/paper_parameters.json`의 `table3`, `structure`는 원문 값과 실행 값을 나란히 기록합니다. `--rounds`, `--settings`로 공개 값을 바꾸면 해당 `matches`가 false가 됩니다. `all_table3_match`는 7개 표 값만을 의미합니다. `all_published_settings_match`도 여기 열거한 **수치 설정**에 대한 검사이며 미기재 구현 선택까지 원저자와 일치한다는 뜻이 아닙니다.

## Algorithm 1의 시간 진행

1. 빈 계획과 시간 0에서 시작하고 관측 이력을 초기화합니다.
2. 현재 시각까지 도착한 미배정 선박을 수집합니다.
3. 작업을 마친 선박을 출항 처리하여 선석·QC를 해제합니다.
4. 도착·대기 선박을 우선순위 내림차순으로 정렬합니다. 동순위는 ETA, ID로 정렬합니다.
5. 각 선박에 대해 한 번씩 선석 지점 또는 wait를 선택합니다.
6. 이번 시각의 대상 처리가 끝나면 15분 뒤로 진행하고 반복합니다.
7. 전체 작업 완료 시 성공 종료합니다. ETD/계획 기간을 더 이상 만족할 수 없으면 실패 종료하고 부분 계획은 발행하지 않습니다.

기존 후보형 재계획과 달리 한 에피소드는 초기 선박 집합의 전체 배정 과정입니다. ETA 예측값을 실제 도착으로 사용하며 ETA 노이즈·재계획 이벤트는 이 baseline에 넣지 않습니다. 시각 진행 중 의사결정 대상이 없는 구간은 관측 이력만 갱신하고, 가짜 replay transition을 만들지 않습니다.

## State, action, reward

`Bq`는 선석 지점의 점유 이력, `E`는 선박별 P0(0 arrival, 1 waiting, 2 allocated, 3 departed)·대기시간·잔여 점유시간 이력, `Vs`는 길이·흘수·점유시간입니다. 각 시간 프레임을 크기 기준으로 정규화합니다. 미래의 미도착 선박은 P0=0, 대기/잔여시간=0으로 표현하고 의사결정 대상으로 선택하지 않습니다. 이 미도착 상태의 원문상 별도 부호는 정의되어 있지 않습니다.

한 시각에 선박을 여러 척 처리해도 과거 9개 프레임을 밀지 않고 현재 프레임만 갱신합니다. 15분 시각이 바뀔 때만 새 프레임을 추가합니다. 현재 대상 선박은 별도 one-hot으로 출력 head에 전달합니다.

네트워크 연결은 다음과 같습니다.

```text
Bq[최근10개] ── LSTM256 ──┐
E [최근10개] ── LSTM256 ──┼─ concat → FC512 → projection1024
Vs            ── FC256 ──┘
 → Transformer → output feature ReLU → 대상 선박 one-hot 결합
 → Value / Advantage → Q = V + A − mean(A)
```

액션 수는 `sum(Nq)+1`입니다. 기본 두 터미널은 150+280+wait = **431개**입니다. 코드 인덱스는 0부터 시작합니다. 각 지점은 0m, 10m, …이며 마지막 액션이 wait입니다. 깊이·길이·QC·시간 제약을 어기는 선석 선택은 논문 3.4절에 따라 wait로 처리합니다. 학습 및 Double DQN의 argmax에서 임의로 feasible mask를 적용하지 않습니다.

배정 성공 보상은 Eq.31의 `G − (대기시간 + 선택 터미널 이송시간)`입니다. wait/invalid-as-wait 보상은 미기재 항목이므로 기본 0으로 정했고 설정으로 노출했습니다. 우선순위는 처리 순서에 반영하며 Eq.31에 없는 우선순위 계수를 보상에 임의로 곱하지 않았습니다. 평가용 `cost_paper_core`는 CPLEX paper core 목적함수와 같은 **가중 체류시간 + 이송 + 사전 준비시간**을 재계산합니다. 논문의 학습 보상과 MIP 목적함수가 문자 그대로 같은 식은 아닙니다.

## 미기재·모호한 부분과 범위

다음은 원문에서 확정할 수 없어 선택한 항목입니다. `settings.py`의 audit와 학습 기록에도 포함합니다.

- Target의 c=100을 **환경 액션 transition 수 기준 hard copy**로 해석했습니다. 원문 Figure 2는 c마다 갱신을 표시하지만 구체적인 카운터 기준을 명시하지 않습니다.
- Optimizer는 Adam, replay는 FIFO + 균등 비복원 추출입니다. Dual Replay와 Huber loss는 이 baseline에 사용하지 않습니다.
- Transformer는 d_model=1024, heads=8, layers=1, FFN=2048, dropout=0입니다. head 수·층 수·FFN·dropout은 원문 미기재 값입니다. 512→1024 adapter와 시간 positional encoding을 명시적으로 넣었습니다.
- 표 2 FC2 연결항에는 FC2 자신이 기재되어 있어 Figure 3의 세 분기 구조에 따라 FC1 출력과 두 LSTM 출력을 합치는 것으로 해석했습니다.
- 정적 3개 변수와 동적 3개 변수를 선박별로 펼칩니다. 대상 선박의 식별 방법은 원문에 없어 one-hot을 추가했습니다.
- 표 2의 출력 ReLU와 Eq.38의 결합 위치가 명확하지 않습니다. 출력 특징에는 ReLU를 쓰고 최종 Q는 Eq.38의 부호 있는 선형 결합을 사용했습니다.
- 초기 관측 부족분은 zero padding, wait/failure 추가 보상은 0으로 두었습니다.
- 숫자가 없는 G는 `계획기간 + 최대 이송시간`으로 계산해 가능한 배정 보상이 음수가 되지 않게 했습니다.
- 선박 QC 대수와 전체 선석 점유시간은 입력 고정값입니다. 논문의 화물량·시간별 QC 할당·작업시간 결합, 별도 입출항·준비·정리 시간은 재현하지 않았습니다. 원문은 RL action에서 QC 대수를 어떻게 정하는지 충분히 설명하지 않습니다.
- 기본 선박 길이는 논문의 실험 설명처럼 안전 여유가 이미 포함된 값입니다. 추가 `config.safety_ratio` 또는 `under_keel`을 입력하면 이를 적용하며 원문 기본 조건을 바꾼 실험으로 기록합니다.

따라서 동일하게 맞춘 것은 **공개된 수치와 학습·시간 진행의 핵심 절차**입니다. 원저자 코드/전체 실험 데이터가 없는 상황에서 완전 동일한 구현 또는 논문 수치 재현으로 표현하지 않습니다.

## 결과와 체크포인트

학습 출력은 `checkpoint.pt`, `experiment.json`, `training.csv`입니다. checkpoint에는 설정·터미널·액션 정의·입력 크기·보상 계수를 함께 저장하고 실행 시 대조합니다. 선박 수가 달라지면 입출력 크기가 바뀌므로 같은 checkpoint를 그대로 사용하지 않습니다.

baseline 성공 시 `result.json`, `schedule.csv`, `snapshot.json`을 생성합니다. snapshot에 `event`를 추가하면 기존 후보형 재계획과 CPLEX가 읽을 수 있습니다. 해당 환경에서 쓸 Q-network는 액션·상태·터미널 설정에 맞춰 학습해야 합니다. 특히 기존 600m/800m 터미널 가중치는 새 1500m/2800m 입력과 호환되지 않습니다.

휴리스틱 예제는 4개 배정 결정으로 feasible baseline을 만들고 `cost_paper_core=29`를 얻었습니다. 같은 예제의 CPLEX paper core 최적값도 29입니다. 이것은 환경/평가 비용의 동작 확인이며 새 D3QN 학습 성능의 증거는 아닙니다.

재계획 확장 시 필요한 변경은 [REPLAN_EXTENSION.md](REPLAN_EXTENSION.md)에 정리했습니다.

근거: *Multiple Container Terminal Berth Allocation and Joint Operation Based on Dueling Double Deep Q-Network*, Table 1–3, Algorithm 1, 3.3–3.8절, 4.2절. PyTorch API는 설치된 2.13.0의 signature와 실제 forward/backward로 확인했으며 [LSTM](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LSTM.html), [TransformerEncoderLayer](https://docs.pytorch.org/docs/2.15/generated/torch.nn.TransformerEncoderLayer.html) 공식 API 문서도 참고했습니다.
