# CPLEX 선석 배정 MILP

**D3QN 코드 갱신 안내:** `d3qn_v2/run.py`는 현재 이벤트/QC 규칙 재계획입니다. 이 CPLEX의 `compare` 명령은 `d3qn_v2/harbor_replan/`의 과거 후보형 모델을 명시적으로 비교하며, 출력에 `d3qn_backend=historical_candidate_v1`을 기록합니다. 새 규칙-QC 모델을 비교한 것으로 해석하지 않습니다. 공통 qc_end와 MILP에는 선석 종료 전 QC 해제 처리를 반영했습니다.

IBM DOcplex로 모형을 만들고 IBM CPLEX로 풉니다. **baseline 계획 생성**과 **ETA 변경 재계획**을 지원합니다. 위치와 시간은 연속변수이며 15분/10m 격자로 반올림하지 않습니다. 수학적 정의는 [MODEL.md](MODEL.md)에 있습니다.

## 실행

아래 명령은 저장소 루트 폴더에서 실행합니다. CPLEX 의존성은 현재 `cplex/.deps/`에 설치되어 있으며 시스템 Python 패키지는 변경하지 않았습니다.

`$baselineInput`에 초기 배정용 JSON 경로를, `$replanInput`에 기존 계획과 단일 ETA 사건이 담긴 JSON 경로를 지정합니다.

```powershell
# 다른 환경에서 패키지 설치가 필요한 경우
python -m pip install --target cplex/.deps -r cplex/requirements.txt
python cplex/run.py doctor

# 1. 기존 배정 없는 초기 계획: 대기 + 출항 지연 최소화
python cplex/run.py solve --mode baseline --input "$baselineInput" --output cplex/runs/baseline

# 2. 기존 계획의 ETA 변경: 대기 + 출항 지연 + 계획 변경 최소화
python cplex/run.py solve --mode replan --input "$replanInput" --output cplex/runs/replan

# 3. 논문 핵심 목적함수: 가중 체류시간 + 이송시간 + 사전 준비시간
python cplex/run.py solve --mode baseline --objective paper --input "$baselineInput" --output cplex/runs/paper_baseline

# 4. 시간 제한 / 허용 상대 gap / 스레드 수
python cplex/run.py solve --mode replan --input "$replanInput" --time-limit 600 --mip-gap 0.01 --threads 1 --log

# 5. 풀지 않고 전체 LP 모델만 생성: CPLEX engine은 필요 없고 docplex는 필요
python cplex/run.py export --mode baseline --input "$baselineInput" --output cplex/runs/export

# 6. 기존 학습 정책과 같은 사건 비교
python cplex/run.py compare --input "$replanInput" --checkpoint d3qn_v2/runs/train/checkpoint.pt --output cplex/runs/comparison
```

`cplex` 폴더 안에서는 `python run.py ...` 또는 `python -m berth_milp ...`도 사용할 수 있습니다. 명시적으로 지정하는 상대 입력·출력 경로는 실행한 현재 폴더 기준입니다. 기본 경로는 코드 폴더를 기준으로 고정되어 있습니다.

## 두 계획 모드

| 항목 | `baseline` | `replan` |
|---|---|---|
| 기존 `assignments` | 없어도 됨 | 모든 선박의 기존 배정 필요 |
| `event` | 사용하지 않음 | `ship_id`, `new_eta` 필수 |
| 최적화 대상 | 미고정 전체 선박의 초기 배정 | 미고정 전체 선박의 재배정 |
| 기존 계획 변경 비용 | 0으로 설정 | 입력 설정값 적용 |
| frozen | 운영 중 예약을 입력한 경우 적용 | 작업 중/완료, 명시적 frozen, 접안 전 고정 구간 적용 |

baseline에 현재 운영 중인 선박만 부분 예약으로 넣을 수도 있습니다. 재계획 모드는 사건 직전의 유효한 계획을 먼저 검증한 뒤 ETA를 갱신합니다. 작업 중/완료 선박의 ETA 자체를 수정하는 입력은 오류로 처리합니다.

**CPLEX 재계획은 미고정 선박 전체를 동시에 최적화**합니다. D3QN의 `max_candidates`, `max_chain`, `max_candidate_trials`, 이미 결정한 선박 고정 등의 탐색 제한은 CPLEX에 적용하지 않습니다. 따라서 CPLEX는 같은 물리적 제약과 비용에 대한 전역 최적화 비교군이며, D3QN과 같은 후보 목록만 평가하는 방식은 아닙니다.

## 목적함수 옵션과 논문과의 관계

`project`는 `../common/harbor_common/domain.py`의 비용과 같습니다.

```text
대기시간 × 우선순위 × wait_weight
+ 출항 지연 × 우선순위 × delay_weight
+ 접안 시간 변경 × time_change_weight
+ 접안 위치 변경(m)/100 × position_change_weight
+ 터미널 변경 여부 × terminal_change_weight
+ 희망 터미널과 다른지 여부 × transfer_weight
```

기본값은 D3QN과 같은 `1, 2, 0.5, 0.1, 2, 0`입니다. baseline에서는 세 가지 기존 계획 변경 가중치를 0으로 설정합니다. 대기·지연 가중치에 우선순위를 적용하고 계획 변경에는 적용하지 않는 것도 D3QN과 동일합니다.

`paper`는 다음 핵심 목적함수를 적용하며 `hard_etd=True`로 설정합니다.

```text
Σ priority_i × (end_i − ETA_i + assigned_transfer_time_i + pre_storage_i)
```

선택한 실제 터미널에 해당하는 이송 시간만 반영합니다. 추가 입력 예:

```json
{
  "transfer_times": {"A": {"B": 2.0}, "B": {"A": 2.0}},
  "pre_storage": {"V1": 1.0, "V2": 0.5}
}
```

터미널 선호는 `ships[].preferred_terminal`로 지정합니다. 동일 터미널 이송은 0이며, 미입력 이송/사전 준비 계수는 0입니다. 계수가 필요한 실험에서는 실제 값을 입력해야 합니다.

논문 2.3절의 터미널 단일 선택, 도착 이후 접안, 시간·공간 비중첩, 안벽 길이, 수심, QC 자원, 출항 기한 구조를 참고했습니다. 원문 식 (9)–(18)의 부호/인덱스상 모호한 표기를 그대로 코드로 옮기는 대신 물리적 의미에 맞는 indicator/disjunctive 제약으로 정리했습니다.

현재 모형의 범위는 **고정 QC 대수·고정 하역시간·중단 없는 작업**입니다. 논문의 시간별 가변 QC 결정, 별도의 입출항 이동·준비·정리 시간 변수는 재현하지 않았습니다. `duration`을 선석 점유 전체 시간으로 입력하며 그 외 항만 작업 시간은 별도로 모델링하지 않습니다. `paper` 모드에도 프로젝트의 `max_wait`, `horizon`, 안전거리 설정이 적용됩니다. 따라서 논문의 전체 MILP 및 실험 결과를 그대로 재현했다고 해석하면 안 됩니다.

## 제약과 QC 처리

- 선박은 한 터미널에 배정하고 ETA 및 현재 시점 이후에 작업을 시작합니다. 이미 작업 중인 고정 예약은 원래 시각을 유지합니다.
- 선택한 터미널의 길이·수심·QC 단일 선박 수용 조건을 만족해야 합니다.
- 같은 터미널의 두 선박은 시간 또는 공간 중 적어도 한 방향으로 분리합니다.
- QC는 터미널별 공유 자원으로, 모든 연속 시간 구간에서 총량을 지킵니다.
- QC 수용량을 가상의 동일 자원 슬롯으로 표현해 누적 자원을 **MILP 내부에서 완전히 강제**합니다. 세 척 동시 초과처럼 단순한 두 선박 수요 비교만으로 잡지 못하는 경우도 처리합니다.
- frozen 선박의 터미널·위치·접안 시각을 고정합니다.
- 최종 해는 D3QN과 동일한 독립 검증기로 다시 검사합니다. 실패한 해는 출력하지 않습니다.

가상 QC 슬롯은 자원 총량을 모델링하기 위한 변수입니다. 실제 개별 QC의 위치·이동·교차 제약이나 선박 간 이송 시간은 포함하지 않습니다. 시간/공간 경계가 닿기만 하는 것은 비중첩입니다.

## 출력과 최적성

성공한 solve는 다음 파일을 만듭니다.

- `model.lp`: 모든 QC 제약을 포함한 실제 MILP
- `result.json`: 해 존재 여부, 목적값, best bound, MIP relative gap, solver 상태, 최적성 확인 여부, 계산 시간, 모델 크기, 최종 배정
- `schedule.csv`: 선박별 배정
- `snapshot.json`: 결과를 반영한 다음 사건용 입력 스냅샷. `event`를 추가하면 D3QN/CPLEX 재계획의 입력으로 사용할 수 있습니다. 기존 사용자 설정은 보존합니다.

`success=True`는 feasible incumbent를 구해 검증했다는 뜻입니다. `proven_optimal=True`는 CPLEX가 상태 101(integer optimal solution)을 반환하고 gap도 0에 가까울 때만 표시합니다. 시간 제한으로 종료되어도 유효한 incumbent가 있으면 반환하되 최적성이 확인되었다고 표시하지 않습니다. 상대 gap은 소수 비율입니다(`0.01 = 1%`). 기본 상대/절대 MIP gap 허용값은 모두 0이며 feasibility/integrality 수치 허용오차는 `1e-9`입니다.

라이선스 초과, 런타임 부재, solver 오류와 수학적 infeasible은 구분합니다. 해가 없으면 `assignments=null`입니다. CLI는 성공 0, solver/라이선스 오류 1, infeasible·시간 내 해 없음 등 2를 반환합니다. 아주 짧은 시간 제한에서 해가 없다는 이유만으로 infeasible이라고 판단하지 않습니다.

비교 실행은 `cplex_result.json`, `greedy_result.json`, `dqn_result.json`, `comparison.json`, `comparison.csv`를 생성합니다. D3QN을 제외하려면 `--skip-dqn`을 명시합니다. checkpoint loading과 학습 시간은 D3QN 실행 시간에 포함하지 않고, CPLEX 시간에는 모델 생성부터 해 추출까지 포함합니다.

`relative_difference_to_cplex_incumbent`는 CPLEX가 구한 해와의 상대 비용 차이입니다. CPLEX의 최적성이 확인되지 않은 경우 이를 최적해 대비 gap이라고 해석하면 안 됩니다.

## 런타임과 크기 제한

회귀 테스트는 누적 QC 초과, 공간·시간 경계, 수심·안전거리, 예약 고정, 목적함수, infeasible, 라이선스 오류 구분, LP export를 확인합니다. CPLEX의 크기 제한 오류는 `license_size_limit`으로 기록합니다.

현재 pip 런타임은 Community Edition입니다. [IBM 안내](https://ibmdecisionoptimization.github.io/docplex-doc/getting_started.html)에 따르면 1,000 변수 / 1,000 제약 제한이 있어 본격적인 85–100척 MILP에는 크기 제한을 해제한 런타임이 필요합니다. 이미 설치된 Academic/정식 CPLEX Studio가 있으면 IBM이 안내하는 다음 방식으로 런타임을 업그레이드할 수 있습니다. 해당 제품의 실제 설치 경로와 이용 권한이 필요합니다.

```powershell
# 설치된 docplex 실행 파일 위치: cplex/.deps/bin 또는 시스템 docplex
docplex config --upgrade "실제 CPLEX Optimization Studio 설치 경로"
```

명령은 현재 Python에서 실제로 불러오는 CPLEX 런타임을 대상으로 실행해야 합니다. 이 프로젝트는 로컬 `cplex/.deps`를 우선 사용하므로, 다른 환경을 업그레이드한 뒤 로컬 Community 런타임을 계속 불러오지 않는지 `doctor`의 `cplex_module` 경로로 확인하세요. [IBM 런타임 설치·업그레이드 문서](https://www.ibm.com/docs/en/icos/22.1.2?topic=rnco2-cplex-python-api-now-installed-using-pip-conda)

원문: *Multiple Container Terminal Berth Allocation and Joint Operation Based on Dueling Double Deep Q-Network*, 2.3절·실험 조건. API 참고: [DOcplex 모델 문서](https://ibmdecisionoptimization.github.io/docplex-doc/mp/docplex.mp.model.html), [solve details](https://ibmdecisionoptimization.github.io/docplex-doc/mp/docplex.mp.sdetails.html).
