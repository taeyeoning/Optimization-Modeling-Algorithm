# 수리모형: 고정 QC 연속 선석 배정

선박 집합을 \(I\), 터미널 집합을 \(Q\)라 둡니다. 선박 \(i\)의 ETA, ETD, 작업시간, 유효 길이, QC 수요, 우선순위를 각각 \(a_i,d_i,p_i,l_i,c_i,w_i\)라 둡니다. 터미널 \(q\)의 안벽 길이와 QC 총량은 \(L_q,C_q\)입니다. 유효 길이는 `length × (1+safety_ratio)`입니다.

## 결정변수

| 변수 | 정의 |
|---|---|
| \(y_{iq}\in\{0,1\}\) | 선박 i를 터미널 q에 배정 |
| \(s_i\ge0\) | 작업 시작 시각 |
| \(x_i\ge0\) | 접안 위치 |
| \(e_i=s_i+p_i\) | 작업 종료 시각, 별도 독립 변수 없이 표현 |
| \(b_{ij}\in\{0,1\}\) | i 작업 종료 후 j 작업 시작을 강제 |
| \(h_{ijq}\in\{0,1\}\) | q에서 i의 오른쪽에 j가 접안하도록 강제 |
| \(u_{iqk}\in\{0,1\}\) | i가 q의 가상 QC 자원 슬롯 k를 사용 |
| \(z_i,\Delta s_i,\Delta x_i\ge0\) | 출항 지연, 기존 계획 대비 시간/위치 변화의 선형화 |

## 기본 제약

각 선박은 한 터미널에 배정합니다.

\[
\sum_q y_{iq}=1.
\]

길이·흘수·QC 단일 수요가 맞지 않는 터미널은 \(y_{iq}=0\)으로 둡니다. 선택한 터미널의 안벽 범위를 지킵니다.

\[
y_{iq}=1\ \Rightarrow\ x_i+l_i\le L_q.
\]

도착·현재 시점·최대 대기·계획 기간을 지킵니다. frozen은 과거 시작 시각을 유지할 수 있습니다.

\[
s_i\ge a_i,\quad s_i\le a_i+W_{max},\quad e_i\le H,
\]

\[
s_i\ge now\quad(i\notin F).
\]

`hard_etd=True` 또는 paper 목적함수에서는 \(e_i\le d_i\)를 추가합니다. soft ETD에서는 \(z_i\ge e_i-d_i,\ z_i\ge0\)를 사용합니다.

## 시간·공간 비중첩

\[
b_{ij}=1\Rightarrow s_j\ge e_i,\qquad b_{ij}+b_{ji}\le1,
\]

\[
h_{ijq}=1\Rightarrow x_j\ge x_i+l_i.
\]

둘이 같은 터미널을 선택하면 시간 또는 공간 중 한 방향으로 분리해야 합니다.

\[
b_{ij}+b_{ji}+h_{ijq}+h_{jiq}\ge y_{iq}+y_{jq}-1.
\]

indicator 제약을 사용하므로 임의의 큰 M을 정할 필요가 없습니다. 위 부등식은 동시 공간 분리와 순차 시간 분리를 모두 허용합니다.

## 누적 QC 자원

터미널 q마다 \(k=1,\ldots,C_q\)의 가상 슬롯을 만듭니다.

\[
\sum_k u_{iqk}=c_i y_{iq}.
\]

동일 슬롯을 공유하는 두 작업은 시간상 분리합니다.

\[
u_{iqk}+u_{jqk}\le1+b_{ij}+b_{ji}.
\]

이 조건은 정수·고정 QC 수요에 대한 누적 총량 제약과 동등합니다. 총량을 만족하는 구간 배정은 시작 시각 순서로 그때 비어 있는 슬롯을 할당할 수 있습니다. 역으로 슬롯을 공유하는 작업이 겹치지 않으면 어떤 시각에도 총 슬롯 수를 초과할 수 없습니다. 따라서 시간 격자나 사후 QC 잘라내기 없이 연속 시간에서 총량을 제한합니다.

이 슬롯에는 실제 QC의 공간 위치·이동·교차 제약이 없습니다.

## Frozen과 목적함수

\(i\in F\)에 대해 \(s_i=s_i^0,\ x_i=x_i^0,\ y_{iq_i^0}=1\)을 고정합니다.

project 목적함수는 D3QN과 공통인 다음 비용입니다.

\[
\min\sum_i\left[\alpha w_i(s_i-a_i)+\beta w_i z_i
+\lambda_t|s_i-s_i^0|+\lambda_x|x_i-x_i^0|/100
+\lambda_q(1-y_{i q_i^0})+\lambda_f(1-y_{i q_i^{pref}})\right].
\]

기존 계획이 없는 항은 제외합니다. baseline 모드에서는 \(\lambda_t=\lambda_x=\lambda_q=0\)입니다. 절댓값은 양·음 방향 하한을 둔 보조변수로 선형화합니다.

paper core 목적함수는 다음과 같습니다.

\[
\min\sum_i w_i\left[e_i-a_i+Pr_i+\sum_q T_{q_i^{pref},q}y_{iq}\right],
\qquad e_i\le d_i.
\]

별도 입출항 이동·준비·정리 시간 및 가변 QC 결정을 제외한 핵심 모형입니다. 입력 `duration`은 전체 선석 점유시간으로 해석합니다. 논문 전체 수식의 문자 그대로의 재현이 아니라, 논문의 핵심 배정 구조를 현재 D3QN 환경과 비교할 수 있도록 정리한 모형입니다.
