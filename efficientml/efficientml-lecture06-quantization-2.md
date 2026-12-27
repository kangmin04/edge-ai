# EfficientML Lecture 6 — Quantization Part II

- 영상: [EfficientML.ai Lecture 6 - Quantization Part II (MIT 6.5940, Fall 2024)](https://www.youtube.com/watch?v=wrcgWm_nUeE) (1:08:38). 강사는 Song Han 교수다. XNOR-Net을 FPGA에 올린 RTL을 "내가 직접 써서 공개했다"고 말한다 [58:23](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3503s).
- 슬라이드: [Lec06-Quantization-II.pdf](https://www.dropbox.com/scl/fi/qt970xoje5d1btek4a8cl/Lec06-Quantization-II.pdf?rlkey=lalxz5ed2hez0olwu4e4gokbj&dl=0), 82쪽. [강의 페이지](https://hanlab.mit.edu/courses/2024-fall-65940)에서 받았다.
- 표기: `[mm:ss]`는 영상 시간이고, 누르면 그 시점부터 재생된다. 자막을 30초 단위로 묶어 시간을 찍었기 때문에 **실제 시점보다 최대 30초 앞**에서 시작할 수 있다. "슬라이드 N"은 PDF 아래쪽에 적힌 번호다.
- 강의는 네 부분이다. **① Post-Training Quantization(PTQ): granularity, clipping, rounding [~35분]**, **② Quantization-Aware Training(QAT)과 STE [~8분]**, **③ binary/ternary 양자화 [~14분]**, **④ mixed precision(HAQ) [~5분]**.
- 이 노트에서 특히 깊게 다룬 부분: **① per-channel scale은 되는데 per-input-channel scale은 왜 안 되나, 그래서 group 양자화에는 왜 하드웨어 지원이 필요한가(§2.3, §2.4)**, **② clipping 값을 정하는 세 방법(Laplace 닫힌 식, KL, MSE/OCTAV)을 같은 데이터로 비교(§3)**, **③ 가장 가까운 쪽 반올림이 왜 최선이 아닌가(§4)**, **④ STE와 float 복사본이 각각 무슨 문제를 푸는가(§6)**, **⑤ XNOR + popcount 식 유도(§7.4)**.
- `(보충)`은 강의에 없는 내용을 내가 덧붙인 것이다. 숫자 검산과 직접 그린 그림은 [assets/efficientml-l6-generate-plots.py](assets/efficientml-l6-generate-plots.py)로 만들었다 (`/usr/local/bin/python3`로 실행, 3초 정도 걸린다). 스크립트 출력에서 슬라이드 숫자(2.28, 2.08, 4.25, 2.83b/3.89b/5.03b, 9.28, 1.05, 0.73, 1.5, −2)는 전부 맞았다.
- 앞 강의를 가정한다. 특히 [Lec 5 노트](efficientml-lecture05-quantization-1.md)의 **§9 linear 양자화 $r = S(q - Z)$**, **§10 정수 행렬곱**, **§11 symmetric**, **§8 memory-bound**를 계속 쓴다. Notion "엣지컴퓨팅공부"의 **2장**(depthwise conv, 메모리 계층)과 **4장 AMC**(강화학습으로 층마다 다른 비율 찾기)도 나온다.

---

## 0. 강의 전체 흐름 한눈에

| 시간 | 내용 | 노트 |
|---|---|---|
| [0:01](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1s) | 오늘 할 것: PTQ, QAT, binary/ternary, mixed precision | §1 |
| [1:41](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=101s) | Lec 5 복습: K-means와 linear, 정수 행렬곱 | §1 |
| [5:01](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=301s) | PTQ의 세 질문: granularity, clipping, rounding | §1 |
| [6:42](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=402s) | **per-tensor**는 작은 모델에서 무너진다 (채널마다 범위가 100배 넘게 다름) | §2.1 |
| [8:24](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=504s) | **per-channel** 예제: 2.28 → 2.08 | §2.2 |
| [14:10](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=850s) | scale을 더 저장해야 한다. 공짜는 없다 | §2.2 |
| [14:44](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=884s) | **group 양자화**가 필요한 이유: Blackwell FP4 tensor core | §2.4 |
| [16:30](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=990s) | **VS-Quant**: 2단계 scale, 4.25 bit | §2.5 |
| [20:30](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1230s) | 여러 단계 scale을 한 표로. **MX4, MX6, MX9** | §2.6 |
| [24:34](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1474s) | **dynamic range clipping**: activation 범위는 입력마다 다르다 | §3.1 |
| [25:07](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1507s) | 학습 중에 잴 수 있으면 **EMA** | §3.2 |
| [26:50](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1610s) | 남이 학습한 모델이면 **calibration** 데이터로 | §3.3 |
| [28:01](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1681s) | 끝까지 잡으면 칸이 낭비, 너무 좁으면 잘림 | §3.3 |
| [29:09](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1749s) | **Laplace 분포의 최적 clipping**: 2.83b, 3.89b | §3.4 |
| [29:46](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1786s) | **KL divergence**로 threshold 정하기 (TensorRT) | §3.5 |
| [33:14](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1994s) | clipping 직관 그림, **OCTAV**: MSE는 볼록하다 | §3.6 |
| [36:42](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2202s) | (쉬는 시간 뒤) **rounding**: 가장 가까운 쪽이 최선이 아니다, **AdaRound** | §4 |
| [39:32](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2372s) | PTQ 정리. **그래도 MobileNet은 10% 넘게 떨어진다** | §5 |
| [40:43](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2443s) | **QAT**: K-means 때 했던 것과 같은 생각 | §6.1 |
| [41:50](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2510s) | float 복사본을 들고 학습한다. **fake quantization** | §6.2~6.3 |
| [44:37](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2677s) | 반올림의 미분은 0이다 → **STE** | §6.4 |
| [46:52](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2812s) | QAT 결과. LLM은 학습이 비싸서 PTQ가 목표 | §6.5 |
| [48:03](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2883s) | **binary**: 곱셈이 없어진다 | §7.1 |
| [49:42](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2982s) | deterministic vs stochastic binarization | §7.2 |
| [50:51](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3051s) | **scale α**: −21% → +0.2% | §7.3 |
| [52:36](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3156s) | activation도 binary → **XNOR + popcount** | §7.4 |
| [57:49](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3469s) | 58배, 정확도, FPGA 구현 | §7.5 |
| [59:29](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3569s) | **ternary (TWN)**: Δ = 0.7 E\|w\| | §8.1 |
| [61:13](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3673s) | **TTQ**: 양수/음수 scale을 학습 | §8.2 |
| [62:23](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3743s) | 전체 그림. **"낮을수록 좋은 게 아니다. 지금은 4 bit 정도가 sweet spot"** | §9 |
| [64:03](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3843s) | **mixed precision**, 설계 공간 $64^n$ | §10.1 |
| [65:11](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3911s) | **HAQ**: actor-critic + 하드웨어 피드백 | §10.2 |
| [66:53](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=4013s) | 결과, edge와 cloud의 정책이 다르다 | §10.3 |
| [67:25](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=4045s) | 요약, 다음 강의(NAS), Lab 2 공개 | §12 |

---

## 1. 복습과 오늘의 질문

[1:41](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=101s) ~ [6:42](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=402s), 슬라이드 3~10

Lec 5에서 본 두 방식을 다시 한 장에 놓는다 (슬라이드 3).

| | K-means 기반 | Linear |
|---|---|---|
| 저장 | 정수 index + float codebook | 정수 + $S$, $Z$ |
| 계산 | float (decode 후) | 정수 |
| 쓸모 | memory-bound인 LLM 토큰 생성 ([Lec 5 §8](efficientml-lecture05-quantization-1.md#8--k-means-양자화로-계산하기-그래도-쓸모-있는-이유)) | 계산까지 빨라짐 |

linear 양자화는 결국 **$S$와 $Z$ 두 숫자를 어떻게 정하느냐**의 문제다. 이미 학습이 끝난 float 모델을 그대로 양자화하는 것을 **PTQ(Post-Training Quantization)** 라고 하고, 강의는 PTQ에서 정할 것을 세 가지로 나눈다 (슬라이드 10).

1. **granularity**: $S$를 몇 개 쓸 것인가. 텐서 전체에 1개, 채널마다 1개, 몇 개씩 묶은 group마다 1개.
2. **dynamic range clipping**: $r_{\max}$, $r_{\min}$을 실제 최댓값으로 할 것인가, 더 안쪽에서 자를 것인가.
3. **rounding**: 1.5를 1로 보낼까 2로 보낼까. 꼭 가장 가까운 쪽이어야 하나.

강사는 granularity를 pruning의 granularity(가중치 하나, 행, 채널 전체)와 같은 구도라고 소개한다 [5:01](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=301s). 세밀할수록 정확하지만 저장할 것이 늘어나고 하드웨어가 복잡해진다.

---

## 2. ★ Quantization granularity

### 2.1 per-tensor: 작은 모델에서 무너진다

[6:42](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=402s) ~ [8:24](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=504s), 슬라이드 14

![MobileNetV2 첫 depthwise 층의 출력 채널별 가중치 범위 (슬라이드 14)](assets/efficientml-l6-s14-per-tensor-failure.png)

텐서 전체에 scale 하나를 쓰는 것이 **per-tensor 양자화**다. $S = |r|_{\max} / q_{\max}$에서 $|r|_{\max}$는 텐서 전체의 절댓값 최대다. 큰 모델에서는 잘 되지만 작은 모델에서는 정확도가 떨어진다.

그림은 **MobileNetV2의 첫 depthwise-separable 층**에서 출력 채널마다 가중치 범위를 그린 것이다. 대부분 채널은 0 근처 좁은 범위인데 몇몇 채널(15, 16, 28~30번)은 ±50~100까지 퍼져 있다. 채널 사이 범위 차이가 **100배가 넘는다**. scale이 가장 넓은 채널에 맞춰지므로, 좁은 채널의 가중치는 전부 한두 칸 안에 들어가거나 0이 된다.

(보충) 직접 해 보면 — 채널별 범위가 339배 다른 가중치 32채널 × 9개를 만들고 INT4로 양자화했다 (스크립트 §1).

![per-tensor vs per-channel, INT4](assets/efficientml-l6-per-tensor-vs-channel.png)

- per-tensor는 범위가 작은 채널 12개 정도의 상대 오차가 **1.0**이다. 가중치가 전부 0으로 반올림되어 채널이 통째로 사라진 것이다. 0이 된 가중치는 전체의 72%다.
- per-channel은 모든 채널이 0.05~0.1 정도로 고르다.
- INT8에서도 차이가 난다. 채널별 상대 오차 중앙값이 per-tensor 0.062, per-channel 0.004다.

(보충) 왜 하필 depthwise 층인가

- Notion 2장에서 본 대로 depthwise conv는 **출력 채널 하나가 입력 채널 하나만 본다**. 출력 채널 하나의 가중치가 $3 \times 3 = 9$개뿐이다. 보통 conv처럼 수백 개 가중치의 평균으로 범위가 고르게 되는 효과가 없다.
- 결정적인 이유는 **BN folding**이다 ([Lec 5 §12](efficientml-lecture05-quantization-1.md#12-bias를-넣은-fc-층과-conv-층)에서 본, BN을 conv 가중치에 합쳐 넣는 것). 채널 $c$의 가중치는 $\gamma_c / \sigma_c$배가 된다. 학습 중에 거의 안 쓰이는 채널은 분산 $\sigma_c$가 아주 작아서 이 배율이 수십~수백 배가 된다. 슬라이드 14의 각주 논문(Nagel et al., *Data-Free Quantization*)이 바로 이 문제를 다룬다.

### 2.2 per-channel: 예제로 보기

[8:24](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=504s) ~ [14:44](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=884s), 슬라이드 16~20

![per-channel 대 per-tensor, 2-bit (슬라이드 19)](assets/efficientml-l6-s19-per-channel-example.png)

Lec 5와 같은 $4 \times 4$ 행렬을 **2-bit symmetric**으로 양자화한다. 행이 출력 채널(oc), 열이 입력 채널(ic)이다. 2-bit 부호 있는 정수는 $\{-2, -1, 0, 1\}$이고, 슬라이드는 $q_{\max} = 2^{2-1} - 1 = 1$로 $S = |r|_{\max} / 1$을 쓴다.

| | scale | 복원 오차 $\lVert W - S q_W \rVert_F$ |
|---|---|---|
| per-tensor | $S = 2.12$ (전체 최대) | **2.28** |
| per-channel | $S_0 = 2.09,\ S_1 = 2.12,\ S_2 = 1.92,\ S_3 = 1.87$ (행마다 최대) | **2.08** |

정수 행렬은 **딱 한 칸만 다르다**. 세 번째 행의 $-1.03$이다 [12:25](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=745s).

- per-tensor: $-1.03 / 2.12 = -0.486$ → 절댓값이 0.5보다 작아 **0**
- per-channel: $-1.03 / 1.92 = -0.536$ → 0.5보다 커서 **−1**

scale이 그 행의 범위에 맞춰 작아지면서 칸 간격이 좁아졌고, 그래서 −1.03이 0이 아닌 −1로 갔다. 스크립트 §1이 두 행렬과 2.28, 2.08을 그대로 다시 만든다.

단점은 scale을 채널 수만큼 저장해야 한다는 것이다 [14:10](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=850s). 다만 채널이 수천 개이고 채널마다 가중치가 수백~수천 개라 이 비용은 작다.

### 2.3 (보충) ★ 왜 "출력" 채널마다인가: scale이 합 밖으로 나가야 한다

슬라이드는 당연하다는 듯 행(출력 채널)마다 scale을 둔다. 열(입력 채널)마다 두면 안 되는가? 정수 행렬곱 식을 보면 답이 나온다. 출력 $y_o$ 하나는

$$y_o = \sum_{i} W_{oi}\, x_i = \sum_i \big(S_{W}\, q_{W,oi}\big)\big(S_X\, q_{X,i}\big)$$

- **출력 채널마다 scale** $S_{W,o}$: $S_{W,o}$는 합의 첨자 $i$와 상관없으니 밖으로 나온다.
  $$y_o = S_{W,o} S_X \sum_i q_{W,oi}\, q_{X,i}$$
  안쪽은 순수한 정수 곱셈-누적이고, 끝에 출력마다 scale을 **한 번** 곱하면 된다. [Lec 5 §10](efficientml-lecture05-quantization-1.md#10--정수만으로-하는-행렬곱)의 $\frac{S_W S_X}{S_Y}$가 출력 채널마다 다른 값이 될 뿐, 비용은 거의 그대로다.
- **입력 채널마다 scale** $S_{W,i}$: $S_{W,i}$가 합 안에 남는다.
  $$y_o = S_X \sum_i S_{W,i}\, q_{W,oi}\, q_{X,i}$$
  곱할 때마다 다른 실수 scale을 곱해야 해서 정수 누적이 깨진다.

그래서 **가중치는 출력 채널마다, activation은 텐서 하나에 scale 하나**가 기본 조합이다. activation도 채널마다 scale을 두면 그것은 입력 채널 방향이라 같은 문제가 생긴다. Lec 5 §12의 TFLite int8 규격이 정확히 이 조합(가중치 per-channel symmetric, activation per-tensor asymmetric)이다.

### 2.4 Group 양자화가 필요한 이유

[14:44](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=884s) ~ [16:30](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=990s), 슬라이드 22~23

(보충) 작은 숫자로 먼저 보기 — scale은 **자의 눈금 간격**이다. 4-bit 정수를 −7~7로 쓰면 $S = |r|_{\max} / 7$이고, 저장할 때는 $S$로 나눠 반올림하고 되돌릴 때는 $S$를 곱한다.

가중치 8개에 scale을 하나만 쓰면 $S = 7/7 = 1$이다. 7에 맞추느라 눈금이 1 간격이 되어 앞쪽의 작은 값들이 뭉개진다.

| 원래 값 | 0.1 | −0.2 | 0.3 | 0.7 | 7 | −3 | 5 | 2 |
|---|---|---|---|---|---|---|---|---|
| 되돌린 값 | **0** | **0** | **0** | **1** | 7 | −3 | 5 | 2 |

4개씩 묶어 scale을 따로 주면 같은 4-bit인데도 작은 값이 살아난다.

| | group A | group B |
|---|---|---|
| 원래 값 | 0.1, −0.2, 0.3, 0.7 | 7, −3, 5, 2 |
| scale | $0.7/7 = 0.1$ | $7/7 = 1$ |
| 저장한 정수 | 1, −2, 3, 7 | 7, −3, 5, 2 |
| 되돌린 값 | 0.1, −0.2, 0.3, 0.7 | 7, −3, 5, 2 |

큰 값의 피해가 **자기 group 안에만** 머물기 때문이다. (오차가 정확히 0인 것은 숫자를 딱 떨어지게 골랐기 때문이고, 실제로는 오차가 줄어들 뿐 남는다.) per-tensor, per-channel, group의 차이는 **scale 하나를 몇 개가 같이 쓰느냐**뿐이다. 대가는 scale을 group 수만큼 저장해야 한다는 것이다.

![Blackwell 세대의 FP4 tensor core (슬라이드 23)](assets/efficientml-l6-s23-blackwell-fp4.png)

per-channel보다 더 잘게, 채널 안의 **몇 개씩 묶은 group마다** scale을 두는 것이 group 양자화다. 강의의 동기는 NVIDIA Blackwell이다 [15:52](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=952s).

- FP4 tensor core가 **18 PFLOPS**, FP8/FP6/INT8의 **2배**다.
- 그런데 FP4는 [Lec 5 §4.3](efficientml-lecture05-quantization-1.md#43-int4와-fp4)에서 본 대로 E2M1이면 값이 $\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$의 15개뿐이다. scale 하나로 채널 전체를 덮으면 정확도가 버티지 못한다.
- 그래서 Blackwell은 **"micro-tensor scaling"**, 즉 작은 묶음마다 scale을 하드웨어가 직접 곱해 준다.

(보충) §2.3과 이어 보면 — LLM에서 group은 보통 **입력 차원 방향**으로 묶는다 (가중치 행 하나를 앞에서부터 16개, 32개, 128개씩). §2.3에서 본 대로 입력 방향 scale은 합 밖으로 나가지 못한다. 그래서 group 양자화를 하려면 둘 중 하나다.

1. **group마다 부분합을 따로 정수로 구하고, 부분합에 그 group의 scale을 곱해 더한다.** 곱셈-누적 장치 안에서 이걸 해 주는 것이 Blackwell의 micro-tensor scaling이다.
2. **가중치만 양자화하고 계산 직전에 float로 되살린다(weight-only).** LLM 토큰 생성은 memory-bound라([Lec 5 §8](efficientml-lecture05-quantization-1.md#8--k-means-양자화로-계산하기-그래도-쓸모-있는-이유)) 되살리는 계산은 거의 공짜다. llama.cpp의 Q4 형식, AWQ, GPTQ가 이 방식이다.

(보충) group 크기와 오차 — 몇몇 입력 열에 큰 값이 있는 LLM 가중치 흉내($256 \times 1024$)를 INT4로 양자화하고, scale을 FP16(16 bit)으로 저장한다고 쳤다 (스크립트 §2).

![group 크기에 따른 실효 bit와 오차](assets/efficientml-l6-group-size.png)

| group 크기 | 실효 bit ($4 + 16/g$) | 상대 MSE |
|---|---|---|
| 1024 (= per-channel) | 4.016 | 0.279 |
| 128 | 4.125 | 0.094 |
| 32 | 4.5 | 0.028 |
| 16 | 5.0 | 0.015 |

group을 반으로 줄일 때마다 오차가 대략 반이 되지만, scale 비용이 두 배가 된다. g = 16에서 FP16 scale이면 실효 5 bit라 4-bit 양자화의 의미가 줄어든다. 그래서 **scale 자체를 싸게 만드는 것**이 다음 두 방법의 핵심이다.

### 2.5 VS-Quant: 비싼 scale은 크게, 싼 scale은 잘게

[16:30](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=990s) ~ [20:30](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1230s), 슬라이드 24

$$r = S(q - Z) \quad\rightarrow\quad r = \gamma \cdot S_q\,(q - Z)$$

- $\gamma$: **float(FP16) scale, 텐서(또는 채널)마다 하나.** 비싸지만 개수가 적다.
- $S_q$: **정수(예: UINT4) scale, 벡터(16개)마다 하나.** 개수가 많지만 싸다.

(보충) 작은 숫자로 보기 — VSQ는 group 양자화와 똑같고 **scale을 저장하는 방법만** 다르다. 가중치를 "정수 × 눈금"으로 바꿨듯이, **scale도 한 번 더 양자화한다**. §2.4 예시의 group A, B에 C, D를 더해 scale이 4개라고 하자.

| group | A | B | C | D |
|---|---|---|---|---|
| scale | 0.1 | 1.0 | 0.3 | 0.5 |
| 쪼개면 | 0.1 × **1** | 0.1 × **10** | 0.1 × **3** | 0.1 × **5** |
| 저장할 정수 $S_q$ (4 bit) | 1 | 10 | 3 | 5 |

- 공통 눈금 0.1이 $\gamma$다. 모두가 같이 쓰므로 FP16으로 한 번만 저장한다.
- 되돌릴 때는 곱셈이 한 번 늘어난다. group B에 저장된 정수 −3은 group 양자화면 $-3 \times 1.0 = -3$, VSQ면 $-3 \times 10 \times 0.1 = -3$이다. 위 식에서 $Z = 0$인 경우다.
- 대가는 scale도 반올림된다는 것이다. scale이 0.34였다면 $0.1 \times 3 = 0.3$으로 저장된다.

강사의 질문은 "어느 쪽 scale이 더 비싼가"다 [18:12](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1092s). 당연히 FP16이다. 그래서 비싼 것은 아주 드물게(텐서당 1개), 싼 것은 촘촘하게(16개당 1개) 둔다.

메모리 계산 [19:20](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1160s): 가중치 4 bit에 16개마다 4-bit scale이 붙으면

$$4 + \frac{4}{16} = 4.25 \text{ bit}$$

가중치 16개짜리 group 하나로 풀어 쓰면 이렇다.

| | 가중치 | scale | 합계 | 가중치 하나당 |
|---|---|---|---|---|
| group 양자화 (FP16 scale) | 16 × 4 = 64 bit | 16 bit | 80 bit | 5 bit |
| VSQ (UINT4 scale) | 16 × 4 = 64 bit | 4 bit | 68 bit | **4.25 bit** |

FP16 $\gamma$는 채널 하나(수천~수만 개)에 하나라 무시한다. 같은 group 16을 FP16 scale로 하면 5 bit였으니(§2.4 표), scale을 4-bit 정수로 바꿔서 0.75 bit를 아낀 셈이다.

(보충) 정수 scale이 싼 이유 — §2.4의 1번 방식에서 group 부분합(정수)에 group scale을 곱해야 한다. scale이 4-bit 정수면 이 곱셈도 작은 정수 곱셈이다. FP16 곱셈기를 group마다 두는 것보다 회로가 훨씬 작다. FP16 $\gamma$는 마지막에 출력마다 한 번만 곱한다.

### 2.6 여러 단계 scale을 한 표로, 그리고 MX 형식

[20:30](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1230s) ~ [24:34](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1474s), 슬라이드 25~28

![여러 단계 scale 정리 표와 MX 형식 (슬라이드 28)](assets/efficientml-l6-s28-mx-format.png)

(보충) multi-level scaling이란 — **scale을 한 개가 아니라 여러 단계로 나눠 곱하는 것**이다. VSQ가 이미 2단계다. L0은 작은 묶음이 쓰는 scale(미세 조정), L1은 그보다 큰 묶음이 쓰는 scale(전체 크기 맞추기)이다. VSQ에서는 $S_q$가 L0, $\gamma$가 L1이다.

일반식은 $r = (q - z) \cdot s_{l0} \cdot s_{l1} \cdots$이다. 지금까지 본 것을 이 틀에 넣으면 아래 표가 된다.

| 방식 | 값 형식 | L0 group | L0 scale | L1 group | L1 scale | 실효 bit |
|---|---|---|---|---|---|---|
| per-channel | INT4 | 채널 | FP16 | - | - | 4 |
| VSQ | INT4 | 16 | UINT4 | 채널 | FP16 | 4 + 4/16 = 4.25 |
| MX4 | S1M2 | 2 | E1M0 | 16 | E8M0 | 3 + 1/2 + 8/16 = 4 |
| MX6 | S1M4 | 2 | E1M0 | 16 | E8M0 | 5 + 1/2 + 8/16 = 6 |
| MX9 | S1M7 | 2 | E1M0 | 16 | E8M0 | 8 + 1/2 + 8/16 = 9 |

MX4 읽는 법 [22:14](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1334s): 값 하나는 **부호 1 bit + 가수 2 bit = 3 bit**(S1M2)다. 지수는 어디 갔나? **지수를 여러 값이 나눠 쓴다.**

- 값 2개가 **지수 1 bit**(E1M0)를 공유 → 값 하나당 0.5 bit
- 값 16개가 **지수 8 bit**(E8M0)를 공유 → 값 하나당 0.5 bit
- 합계 $3 + 0.5 + 0.5 = 4$ bit. 강사도 계산하다 "2 bit… 아니 1 bit"라고 고쳐 말한다.

(보충) 작은 숫자로 보기 — 값을 −3~3의 정수(부호 1 bit + 크기 2 bit)로 단순하게 보고, 16개 대신 4개만 써 보자. 원래 값은 0.125, −0.375, 0.5, 0.75다.

scale이 하나뿐이면 0.75를 3으로 담아야 하니 눈금이 0.25다. 그러면 0.125는 0.5칸, −0.375는 −1.5칸이라 정확히 담지 못한다. 2단계로 나누면 담긴다.

| | 앞의 2개 | 뒤의 2개 |
|---|---|---|
| 원래 값 | 0.125, −0.375 | 0.5, 0.75 |
| L1 scale (모두가 공유) | $2^{-3} = 0.125$ | $2^{-3} = 0.125$ |
| L0 scale (2개가 공유, 1배 또는 2배) | **1** | **2** |
| 저장한 정수 | 1, −3 | 2, 3 |
| 되돌리기 | $1 \times 1 \times 0.125$, $-3 \times 1 \times 0.125$ | $2 \times 2 \times 0.125$, $3 \times 2 \times 0.125$ |

L1이 전체 눈금을 정하고, 값이 큰 쌍만 L0으로 눈금을 2배 넓혔다. 실제 MX4에서 값 16개를 저장하는 비용은 값 $16 \times 3 = 48$ bit, L0 8쌍 × 1 = 8 bit, L1 8 bit로 모두 64 bit, 값 하나당 **4 bit**다.

(보충) 지수만 있는 scale(E8M0, E1M0)의 의미

- 가수 bit가 0인 수는 $2^e$ 꼴이다. 이런 수를 곱하는 것은 **곱셈이 아니라 지수 덧셈(정수면 bit shift)** 이다. Lec 5 §10.4에서 scale 곱을 shift로 바꾼 것과 같은 생각이다.
- E8M0은 범위 담당이다. 16개 묶음 전체를 $2^{-127} \sim 2^{127}$ 어디로든 옮긴다.
- E1M0은 2개짜리 작은 묶음을 "그대로 둘까, 한 칸 shift할까"만 고른다. 한 칸의 미세 조정이다. 논문 제목이 *A Little Shifting Goes a Long Way*인 이유다.
- 정리하면 **FP 형식의 지수 bit를 값들끼리 나눠 갖게 한 것**이다. Lec 5의 "지수 = 범위, 가수 = 정밀도"에서 범위는 묶음 단위로, 정밀도는 값 단위로 준다.

(보충) 실제 표준과의 관계 — 슬라이드의 MX4/6/9는 2023년 Microsoft 등의 논문 정의다. 이후 업계 표준(OCP Microscaling)과 NVIDIA 형식은 조금 다르다.

| 형식 | 값 | group | scale | 실효 bit |
|---|---|---|---|---|
| OCP **MXFP4** | FP4 E2M1 | 32 | E8M0 | 4 + 8/32 = 4.25 |
| NVIDIA **NVFP4** (Blackwell) | FP4 E2M1 | 16 | FP8 E4M3 (+ 텐서당 FP32) | 4 + 8/16 = 4.5 |
| llama.cpp **Q4_0** | INT4 | 32 | FP16 | 4 + 16/32 = 4.5 |

셋 다 "4-bit 값 + 작은 group마다 scale"이라는 같은 틀이고, scale을 몇 bit로 무엇으로 저장하느냐만 다르다. NVFP4의 scale이 E8M0이 아니라 E4M3인 것은 scale이 2의 거듭제곱에만 묶이지 않게 해서 정확도를 더 얻으려는 선택이다.

---

## 3. ★ Dynamic range clipping

### 3.1 activation은 범위를 미리 알 수 없다

[24:34](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1474s), 슬라이드 30

가중치는 학습이 끝나면 고정이라 $|W|_{\max}$를 바로 잰다. **activation은 입력마다 범위가 다르다.** 어두운 사진과 밝은 사진은 첫 층 출력 범위가 다르다. 그런데 정수 추론을 하려면 $S_X$, $Z_X$를 배포 전에 정해 두어야 한다([Lec 5 §10.2](efficientml-lecture05-quantization-1.md#102-각-항은-언제-얼마에-계산하나)의 "미리 계산"). 그래서 **배포 전에 activation 통계를 모아 범위를 정한다**. 방법은 두 가지다.

### 3.2 학습 중에: EMA

[25:07](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1507s) ~ [26:50](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1610s), 슬라이드 31

![EMA로 activation 범위 모으기 (슬라이드 31)](assets/efficientml-l6-s31-ema.png)

$$\hat r^{(t)}_{\max,\min} = \alpha \cdot r^{(t)}_{\max,\min} + (1 - \alpha)\cdot \hat r^{(t-1)}_{\max,\min}$$

학습 step마다 이번 batch의 최댓값/최솟값 $r^{(t)}$를 재고, 지금까지의 추정값 $\hat r^{(t-1)}$과 섞는다. 강사의 설명 [26:17](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1577s): $\alpha = 1$이면 옛 값을 전혀 안 쓰고 이번 값만 쓴다. $\alpha$가 작을수록 수천 step에 걸쳐 부드럽게 평균된다.

(보충) 이것은 BN의 running mean/var와 같은 방식이다. CNN을 공부할 때 본 `momentum=0.1`이 바로 이 $\alpha$다. PyTorch의 `MovingAverageMinMaxObserver`는 기본 `averaging_constant=0.01`이라, 한 batch가 추정값을 1%씩만 움직인다. 이상한 batch 하나가 범위를 망치지 못한다.

한계: **학습 과정에 접근할 수 있어야** 한다. 허깅페이스에서 받은 모델을 양자화하는 경우에는 쓸 수 없다 [26:50](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1610s).

### 3.3 학습이 끝난 뒤: calibration

[26:50](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1610s) ~ [29:09](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1749s), 슬라이드 32

학습된 FP32 모델에 **calibration 데이터**(이미지나 문장 몇 batch)를 흘려 activation을 모은다. 이 데이터가 실제 입력을 대표한다고 가정한다 [27:25](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1645s).

그런데 모은 값의 **최댓값을 그대로 쓰면 안 된다** [28:01](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1681s). activation 분포는 대개 꼬리가 길다. 아주 드문 큰 값까지 범위에 넣으면, 값이 거의 없는 곳에 칸을 낭비하고 값이 몰린 가운데는 칸 간격이 넓어진다. 범위를 안쪽으로 당기면 가운데는 정밀해지지만 바깥 값은 경계로 잘린다(clip). **둘 사이에 최적점이 있다.** 그 최적점을 찾는 방법이 다음 세 가지다.

(보충) 내 상황과 이어지는 곳 — DEEPX DX-M1은 **INT8 PTQ만** 지원하고 calibration 이미지를 약 100장 쓴다. 여기서 정하는 것이 바로 이 절의 activation 범위다. calibration 이미지가 실제 주행 환경(밤, 역광 등)을 대표하지 않으면, 실제 입력에서 범위를 벗어나는 값이 계속 잘린다.

### 3.4 분포를 가정하면 닫힌 식: Laplace

[29:09](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1749s) ~ [29:46](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1786s), 슬라이드 33

![Laplace 분포의 최적 clipping (슬라이드 33)](assets/efficientml-l6-s33-laplace-clip.png)

목표는 원래 값 $X$와 양자화 후 값 $Q(X)$의 MSE를 최소로 하는 $|r|_{\max}$다.

$$\min_{|r|_{\max}}\ \mathbb{E}\big[(X - Q(X))^2\big]$$

입력이 Laplace $(0, b)$ 분포를 따른다고 가정하면 최적값이 $b$의 배수로 나온다.

$$|r|_{\max} = 2.83b,\ 3.89b,\ 5.03b \quad (2, 3, 4 \text{ bit})$$

$b$는 calibration 데이터로 추정한다. 강사는 바로 "실제 입력이 Laplace를 따르는 경우는 아주 드물다"고 덧붙인다 [29:46](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1786s). (자동 자막에는 3-bit 값이 "8.89b"로 나오지만 슬라이드대로 3.89b다.)

(보충) Laplace 분포와 MSE 식 유도

Laplace $(0, b)$는 밀도가 $\frac{1}{2b}e^{-|x|/b}$인 분포다. 정규분포처럼 0에 몰려 있지만 꼭대기가 뾰족하고 **꼬리가 지수적으로만 줄어 더 두껍다**. 학습된 가중치와 activation이 대략 이런 모양이라 자주 쓰인다. $b$는 폭이고 $\mathbb{E}|X| = b$다.

범위 $[-\alpha, \alpha]$를 $M$ bit($2^M$칸)로 나누면 오차는 두 종류다.

1. **반올림 오차** (범위 안 값): 칸 간격이 $\Delta = 2\alpha / 2^M$이고, 칸 안에서 오차가 고르게 퍼져 있다고 보면 평균 제곱 오차는 $\Delta^2/12 = \alpha^2 / (3 \cdot 4^M)$이다. **$\alpha$를 키우면 커진다.**
2. **잘림 오차** (범위 밖 값): 양쪽 꼬리에서 $(|x| - \alpha)^2$의 기댓값이다.
   $$2\int_\alpha^\infty (x - \alpha)^2\,\tfrac{1}{2b} e^{-x/b}\,dx = 2b^2 e^{-\alpha/b}$$
   **$\alpha$를 키우면 줄어든다.**

$$\text{MSE}(\alpha) \approx 2b^2 e^{-\alpha/b} + \frac{\alpha^2}{3 \cdot 4^M}$$

하나는 늘고 하나는 줄어서 최솟값이 있다. 스크립트 §3에서 $b=1$로 이 식을 최소화하면 **2.82, 3.89, 5.04**가 나와 슬라이드와 맞는다.

![Laplace 분포에서 clipping 값에 따른 MSE](assets/efficientml-l6-laplace-clipping.png)

- 실선은 위 근사식, 점은 Laplace 표본 40만 개를 실제로 양자화한 결과다. 실제 최적점은 3.06b, 4.25b, 5.27b로 근사식보다 조금 오른쪽이다. bit가 적을수록 차이가 크다. "칸 안에서 오차가 고르다"는 가정이, 칸이 넓고 밀도가 칸 안에서 크게 변하는 저 bit에서 덜 맞기 때문이다.
- 그래도 최댓값(표본에서 11.5b)을 쓰는 것보다 훨씬 낫다. 2-bit에서 MSE가 4.52 대 0.40, **11배** 차이다.

### 3.5 분포를 가정하지 않으면: KL divergence (TensorRT)

[29:46](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1786s) ~ [33:14](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1994s), 슬라이드 34~36

![KL divergence로 고른 threshold (슬라이드 35)](assets/efficientml-l6-s35-kl-hist.png)

생각: 정수 모델은 원래 float 모델과 **같은 정보**를 담아야 한다. 양자화 전 분포 $P$와 후 분포 $Q$가 얼마나 다른지를 KL divergence로 재고, 그것이 최소가 되는 threshold를 고른다.

$$D_{KL}(P \parallel Q) = \sum_i P(x_i) \log \frac{P(x_i)}{Q(x_i)}$$

슬라이드 35는 ResNet-152 한 층의 activation 히스토그램이다 [30:53](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1853s). 값은 0~480까지 있지만 대부분 40 아래다. KL로 고른 threshold(검은 선)는 약 40~50이고, 그 위 값은 전부 그 값으로 잘린다. 오른쪽 그림에서 threshold 위치의 튀어나온 점 하나가 잘린 값들이 몰린 것이다 [31:29](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1889s). 슬라이드 36은 다른 모델(AlexNet, GoogleNet, ResNet-152)의 층들이고, **어느 것도 최댓값을 쓰지 않는다** [32:40](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1960s).

(보충) KL divergence를 처음 보면

- CNN 분류에서 쓴 cross-entropy $H(P, Q) = -\sum P \log Q$를 떠올리면 된다. $D_{KL}(P \parallel Q) = H(P, Q) - H(P)$, 즉 "**진짜 분포 $P$ 대신 $Q$로 부호화했을 때 추가로 드는 bit 수**"다. 분류 학습에서 정답 분포 $P$가 고정이라 $H(P)$가 상수여서 cross-entropy를 줄이는 것이 KL을 줄이는 것과 같았다.
- 항상 $\ge 0$이고, $P = Q$일 때만 0이다. $P$와 $Q$를 바꾸면 값이 달라진다(대칭이 아니다).
- $P(x_i) > 0$인데 $Q(x_i) = 0$이면 무한대가 된다. 그래서 잘린 꼬리를 그냥 버리지 않고 마지막 칸에 몰아 넣어 $P$를 만든다.

(보충) TensorRT 방식을 직접 구현해 보면 (스크립트 §4) — activation을 2048칸 히스토그램으로 만들고, threshold 후보 $i$(128칸 ~ 2048칸)마다

1. $P$ = 앞 $i$칸 + 나머지 꼬리를 $i$번째 칸에 더한 것
2. $Q$ = 앞 $i$칸을 128덩어리(INT8 양수 쪽)로 합쳤다가 다시 원래 칸 수로 펼친 것 (= 양자화한 뒤의 분포)
3. $D_{KL}(P \parallel Q)$가 가장 작은 $i$를 고른다

꼬리가 긴 분포($|\text{Student-t}|$, 자유도 3, 100만 개)로 세 방법을 비교했다.

![max vs KL vs MSE threshold](assets/efficientml-l6-kl-calibration.png)

| threshold | 값 | 8-bit MSE | 잘린 값 비율 |
|---|---|---|---|
| 최댓값 | 204.1 | 0.213 | 0 |
| KL 최소 | 25.7 | 0.078 | 0.011% |
| MSE 최소 | 61.6 | 0.046 | 0.001% |

- 둘 다 최댓값보다 MSE가 3~5배 작다.
- **KL은 MSE 기준 최적보다 훨씬 공격적으로 자른다.** KL은 "분포 모양이 얼마나 같은가"를 재지 "값이 얼마나 가까운가"를 재지 않기 때문이다. 어느 쪽이 정확도에 더 좋은지는 모델마다 다르다. 실제 도구(ONNX Runtime, PyTorch의 `pytorch-quantization`)가 MinMax, Entropy(KL), Percentile, MSE를 다 선택지로 두는 이유다.

### 3.6 MSE를 직접 최소화: OCTAV

[33:14](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1994s) ~ [36:42](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2202s), 슬라이드 37~38

![max-scaled vs clipped 양자화 (슬라이드 37)](assets/efficientml-l6-s37-octav-clip.png)

슬라이드 37 왼쪽이 최댓값($\pm 0.8$)으로 잡은 경우다 [33:48](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2028s). 값은 거의 $\pm 0.15$ 안에 있는데 칸(빨간 선)은 $\pm 0.8$까지 고르게 깔려 있다. 가운데에는 칸이 3~4개뿐이라 양자화 오차가 크다. 오른쪽처럼 $\pm 0.2$ 근처에서 자르면 가운데 칸이 촘촘해진다. 바깥 값은 경계로 잘리지만 개수가 적어서 괜찮다 [34:23](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2063s).

NVIDIA의 **OCTAV**는 clipping 값 $s$에 대한 MSE가 **볼록(convex)** 하다는 점을 이용해 Newton-Raphson으로 최적 $s$를 빠르게 찾는다 [34:58](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2098s). 너무 작으면 잘림이, 너무 크면 칸 낭비가 커지고 가운데에 하나의 최솟값이 있다. 결과(슬라이드 38, INT4):

| 모델 | FP32 | OCTAV INT4 |
|---|---|---|
| ResNet-50 | 76.07 | 75.84 |
| MobileNet-V2 | 71.71 | 70.88 |
| BERT-Large | 91.00 | 87.09 |

(보충) 반복식이 어떻게 생겼나 — §3.4와 같은 분해를 분포 가정 없이 쓴다.

$$\text{MSE}(s) = \frac{4^{-B}}{3}\, s^2\, P(|X| \le s) + \mathbb{E}\big[(|X| - s)^2;\ |X| > s\big]$$

$s$로 미분해 0으로 놓고 $s$에 대해 정리하면 다음 반복식이 된다 (논문의 식을 내가 다시 유도한 것).

$$s_{n+1} = \frac{\mathbb{E}\big[|X|;\ |X| > s_n\big]}{\frac{4^{-B}}{3} P(|X| \le s_n) + P(|X| > s_n)}$$

데이터에서 평균 두세 개만 구하면 되니 아주 싸다. Laplace 표본에 돌리면 5~10번 만에 2-bit **2.89b**, 3-bit **3.94b**, 4-bit **5.07b**로 수렴한다 (스크립트 §3). §3.4의 근사식 최적값과 몬테카를로 최적값 사이에 있다. 슬라이드 제목에 "Quantization-aware Training"이 들어간 것처럼, 원래 논문은 이 계산을 학습 step마다 돌려 범위를 계속 갱신한다.

---

## 4. ★ Rounding: 가장 가까운 쪽이 최선이 아니다

[36:42](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2202s) ~ [39:32](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2372s), 슬라이드 40~42

![AdaRound의 생각 (슬라이드 40)](assets/efficientml-l6-s40-adaround-idea.png)

상식과 달리 **round-to-nearest(RTN)는 최적이 아니다** [37:16](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2236s). 가중치 하나하나는 가장 가까운 정수로 가는 것이 오차가 가장 작지만, **가중치들은 서로 상관되어 있어서** 텐서 전체로 보면 그렇지 않다. 슬라이드 예는 $[0.3, 0.5, 0.7, 0.2]$를 RTN하면 $[0, 1, 1, 0]$이지만, AdaRound는 $[0, 0, 1, 0]$을 고를 수 있다는 것이다.

무엇을 기준으로 최적인가? **가중치가 아니라 층의 출력**이다. $\lVert Wx - \tilde W x \rVert^2$을 최소로 하는 반올림을 찾는다.

![AdaRound 방법 (슬라이드 42)](assets/efficientml-l6-s42-adaround-method.png)

방법: 가중치마다 내림 $\lfloor w \rfloor$과 올림 $\lceil w \rceil$ 중 하나를 고른다. 이 이진 선택을 직접 최적화할 수 없으니 연속 변수로 바꾼다.

$$\tilde W = \big\lfloor \lfloor W \rfloor + h(V) \big\rceil, \qquad \arg\min_V \lVert Wx - \tilde W x \rVert_F^2 + \lambda f_\text{reg}(V)$$

- $V$는 가중치와 같은 모양의 학습 변수다.
- $h(V)$는 값을 $[0, 1]$로 보내는 함수(rectified sigmoid, sigmoid를 조금 늘린 뒤 0과 1에서 자른 것)다. 0이면 내림, 1이면 올림이다.
- $f_\text{reg}(V)$는 $h(V)$가 0.5 근처에 머물지 않고 **0이나 1로 가도록** 미는 정규화항이다. 최적화가 끝나면 모든 가중치가 내림 아니면 올림으로 정해진다.

특징: 가중치에만 쓴다. 층마다 calibration 데이터 조금으로 짧게 최적화하므로 "(거의) PTQ"다. 강사는 반올림에 무작위성을 넣는 stochastic rounding도 도움이 된다고 덧붙인다 [39:32](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2372s).

(보충) 왜 RTN이 출력 기준으로 최선이 아닌가 — 반올림 오차를 $e = w - \tilde w$라 하면 출력 오차는

$$\mathbb{E}\big[(e^\top x)^2\big] = e^\top\, \mathbb{E}[x x^\top]\, e = e^\top H e$$

$H = \mathbb{E}[xx^\top]$이 대각행렬(입력끼리 상관없음)이면 $\sum_i H_{ii} e_i^2$이라 가중치마다 따로 최소화하는 RTN이 최선이다. 그런데 **이웃 입력이 상관되어 있으면** 비대각 항 $H_{ij} e_i e_j$가 생긴다. 상관된 두 입력의 가중치 오차가 **부호가 반대**면 서로 상쇄된다. 그래서 하나를 일부러 "먼 쪽"으로 반올림하는 것이 이득일 수 있다.

(보충) 작게 직접 해 보면 (스크립트 §5) — 입력 12개(이웃끼리 상관 0.8)에 가중치 12개를 INT4로, 내림/올림 $2^{12} = 4096$가지를 전부 시험했다.

- 20번 반복에서 RTN의 출력 오차는 최선의 **중앙값 1.98배**, 최대 3.94배다. 7번은 RTN이 그대로 최선이었다.
- 최선 해에서 "먼 쪽"으로 간 가중치는 평균 **1.2개**뿐이다. 하나만 뒤집어도 출력 오차가 반으로 준다.
- 한 예(seed 2): 출력 오차는 RTN 0.177 → 최선 0.045로 줄었는데, **가중치 오차는 0.098 → 0.154로 오히려 늘었다**. 가중치를 원래 값에 가깝게 하는 것과 출력을 가깝게 하는 것은 다른 목표다.

AdaRound는 실제 층에서는 $2^n$가지를 다 볼 수 없으니 이 탐색을 gradient로 하는 방법이다.

---

## 5. PTQ 정리와 한계

[39:32](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2372s) ~ [40:43](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2443s), 슬라이드 43~45

![PTQ INT8 결과 (슬라이드 44)](assets/efficientml-l6-s44-ptq-results.png)

지금까지 정할 것을 모으면: zero point(asymmetric/symmetric), scale granularity(per-tensor/per-channel/group), range clipping(EMA, KL, MSE), rounding(RTN, AdaRound). 4 bit 아래로 가면 group 양자화가 특히 중요하다 [39:32](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2372s).

INT8 PTQ 결과(슬라이드 44, 원래 대비 정확도 변화):

| 모델 | 가중치 symmetric per-tensor + activation KL | 가중치 symmetric per-channel + activation asymmetric EMA |
|---|---|---|
| GoogleNet | −0.45% | 0% |
| ResNet-50 | −0.13% | −0.6% |
| ResNet-152 | −0.08% | −1.8% |
| MobileNetV1 | - | **−11.8%** |
| MobileNetV2 | - | **−2.1%** |

큰 모델은 거의 손실이 없지만 **MobileNet은 이 모든 기법을 써도 10% 넘게 떨어진다** [40:07](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2407s). 슬라이드의 설명은 "작은 모델은 표현 능력(capacity)이 작아서 PTQ에 잘 반응하지 않는다"이다. (보충) 여기에 §2.1의 depthwise + BN folding 문제가 겹친다. 남는 길은 **재학습**이다.

---

## 6. ★ Quantization-Aware Training (QAT)

### 6.1 생각: 양자화된 상태로 fine-tuning

[40:43](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2443s) ~ [41:50](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2510s), 슬라이드 46~47

정확도 손실을 줄이려고, 특히 4 bit 이하로 갈 때, **양자화된 가중치와 activation으로 학습(fine-tuning)** 한다. 처음부터 학습하는 것보다 학습된 float 모델을 fine-tuning하는 쪽이 보통 결과가 좋다.

K-means 양자화에서 이미 한 번 했다 (슬라이드 47 = [Lec 5 §6.4](efficientml-lecture05-quantization-1.md#64--centroid를-fine-tuning하기-gradient를-묶어서-더한다)). 같은 색 gradient를 모아 더해 centroid를 갱신했다. linear 양자화에서는 어떻게 하나?

### 6.2 float 복사본을 들고 학습한다

[41:50](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2510s) ~ [43:29](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2609s), 슬라이드 48

![QAT 구조 (슬라이드 53)](assets/efficientml-l6-s53-qat-full.png)

- 학습 내내 **가중치의 full precision 복사본 $W$** (FP32나 FP16)를 들고 있다.
- forward 때는 $W$를 양자화한 $Q(W)$로 계산한다.
- backward로 얻은 gradient는 **float 복사본 $W$에 더한다.** 그래서 아주 작은 gradient도 잃지 않고 쌓인다 [42:23](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2543s).
- 학습이 끝나면 float 복사본은 버리고 양자화된 가중치만 배포한다.

(보충) float 복사본이 왜 필요한가 — 칸 간격이 $S = 0.1$이고 매 step 가중치를 $0.001$씩 줄이라는 gradient가 온다고 하자.

- 양자화된 값에 바로 빼면: $\text{round}((0.3 - 0.001)/0.1) \times 0.1 = 0.3$. **매번 반올림에 먹혀서 영원히 안 움직인다.**
- float 복사본에 빼면: 50 step 뒤 $0.3 - 0.05 = 0.25$가 되고, 그 다음 step에 반올림 경계를 넘어 0.2로 바뀐다. 작은 변화가 쌓여 결국 칸을 옮긴다.

스크립트 §6에서도 float 복사본 없이 양자화된 값만 갱신하면 loss가 PTQ 값(1.119)에서 **한 번도 안 바뀐다**.

### 6.3 Fake (simulated) quantization

[42:57](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2577s) ~ [44:37](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2677s), 슬라이드 49~51

![Fake quantization (슬라이드 49)](assets/efficientml-l6-s49-qat-fake-quant.png)

$$W \rightarrow S_W q_W = Q(W), \qquad Y \rightarrow S_Y(q_Y - Z_Y) = Q(Y)$$

- $Q(W)$는 값은 양자화되어 있지만 **float 변수에 담겨 있다** [43:29](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2609s). 슬라이드 50의 "되살린 행렬"(Lec 5의 $2.14, -1.07, \ldots$)이 바로 $Q(W)$다. 실제 정수 연산을 하는 것이 아니라 "양자화된 것처럼" 흉내 내므로 **fake quantization**이라고 한다.
- 양자화 노드는 두 곳이다. **가중치 양자화**와 층 출력의 **activation 양자화**. 층 경계에서 값이 이산값이 되게 보장한다.
- 그 사이 Conv, BN, ReLU는 여전히 full precision으로 돈다.

(보충) PyTorch에서는 `torch.ao.quantization.prepare_qat`이 모델에 `FakeQuantize` 모듈을 끼워 넣는 것이 바로 이 그림이다. `FakeQuantize` 안에 §3.2의 EMA observer가 있어 activation 범위를 학습 중에 같이 잰다. 학습 후 `convert`가 fake를 진짜 정수 연산으로 바꾼다. 배포 전에 BN은 Lec 5 §12처럼 conv에 접어 넣는다.

### 6.4 STE: 반올림을 미분하기

[44:37](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2677s) ~ [46:52](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2812s), 슬라이드 52

![Straight-Through Estimator (슬라이드 52)](assets/efficientml-l6-s52-ste.png)

문제: 양자화는 **계단 함수**다 [44:37](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2677s). 계단은 평평한 곳에서 기울기가 0이고 계단 모서리에서는 정의되지 않는다. 그래서

$$\frac{\partial Q(W)}{\partial W} = 0 \quad\Rightarrow\quad g_W = \frac{\partial L}{\partial Q(W)} \cdot \frac{\partial Q(W)}{\partial W} = 0$$

gradient가 전부 0이라 아무것도 배우지 못한다.

**STE(Straight-Through Estimator)**: backward 때는 양자화 노드를 **항등 함수인 것처럼** 취급해 gradient를 그대로 통과시킨다 [45:10](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2710s).

$$g_W = \frac{\partial L}{\partial W} := \frac{\partial L}{\partial Q(W)}$$

activation 양자화 노드도 마찬가지로 $g_Y = \partial L / \partial Q(Y)$다 (슬라이드 53). forward는 계단, backward는 기울기 1인 직선이다.

![STE와 QAT 장난감 실험](assets/efficientml-l6-ste-qat.png)

(보충) 왜 이렇게 해도 되는가 — 계단 함수 $\text{round}(w)$는 크게 보면 $y = w$를 따라간다 (왼쪽 그림). 국소적으로는 기울기가 0이지만 **여러 칸에 걸친 평균적인 기울기는 1**이다. STE는 그 평균 기울기를 쓰는 근사다. 정확한 gradient가 아니라 "이 방향으로 가면 loss가 준다"는 방향 정보만 주는 셈이고, 그 방향으로 float 복사본이 조금씩 움직이다 경계를 넘으면(§6.2) 양자화 값이 바뀐다. **STE와 float 복사본은 한 쌍**이다. STE만 있고 복사본이 없으면 §6.2처럼 반올림에 먹히고, 복사본만 있고 STE가 없으면 gradient가 0이다.

(보충) 장난감 실험 (스크립트 §6) — 입력 16개(이웃끼리 상관 0.9)의 선형 회귀를 3-bit 가중치로 한다.

| | loss |
|---|---|
| float 최적해 | 0.0025 |
| PTQ (float 해를 반올림) | 1.119 |
| QAT (STE + float 복사본, 4000 step) | **0.252** |

16개 정수 중 **1개만 바뀌었는데** loss가 4.4배 줄었다. §4와 같은 이야기다. 상관된 입력에서는 하나를 "먼 쪽"으로 옮겨 다른 가중치의 오차를 상쇄하는 것이 낫고, QAT는 그 조합을 gradient로 찾는다. 오른쪽 그림의 뾰족한 튐은 반올림 경계 바로 옆에 있는 float 가중치가 step마다 경계를 넘었다 돌아오는 **진동**이다. 마지막 1000 step 중 72%가 최종값보다 높았다. 실제 QAT에서도 알려진 현상이라, learning rate를 끝에 줄이거나 진동하는 가중치를 고정하는 기법이 따로 연구된다.

### 6.5 QAT 결과

[46:52](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2812s) ~ [48:03](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2883s), 슬라이드 54

![INT8 QAT 결과 (슬라이드 54)](assets/efficientml-l6-s54-qat-results.png)

| 모델 | FP | PTQ asym. per-tensor | PTQ sym. per-channel | QAT asym. per-tensor | QAT sym. per-channel |
|---|---|---|---|---|---|
| MobileNetV1 | 70.9 | 0.1 | 59.1 | 70.0 | 70.7 |
| MobileNetV2 | 71.9 | 0.1 | 69.8 | 70.9 | 71.1 |
| NASNet-Mobile | 74.9 | 72.2 | 72.1 | 73.0 | 73.0 |

- per-tensor PTQ는 MobileNet에서 **0.1%**(사실상 무작위)다. QAT로 70%까지 돌아온다. 영상에서는 이것을 "per-channel이 0.1%에서 70%로"라고 말하는데 [46:52](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2812s), 표로는 0.1% → 70.0%가 per-tensor이고 per-channel은 59.1% → 70.7%다.
- per-channel이 PTQ에서도 훨씬 낫다(§2). QAT 후에는 둘 다 FP와 1% 안쪽이다.
- 강사의 결론 [47:28](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2848s): 원래 PTQ로도 괜찮은 모델은 QAT의 이득이 작다. **LLM은 학습이 너무 비싸서 fine-tuning 없는 PTQ가 목표**이고, 그것은 LLM 강의에서 다룬다.

---

## 7. ★ Binary 양자화

### 7.1 1 bit까지 가면 곱셈이 없어진다

[48:03](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2883s) ~ [49:42](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2982s), 슬라이드 56~59

슬라이드 56은 세 방식에 binary/ternary를 더한다. 저장은 1~2 bit 가중치, 계산은 **bit 연산**이다.

예: $y = 8 \times 5 + (-3) \times 2 + 5 \times 0 + (-1) \times 1 = 33$. 가중치를 부호만 남겨 $\{+1, -1\}$로 바꾸면 $y = 5 - 2 + 0 - 1 = 2$. **곱셈이 사라지고 덧셈/뺄셈만 남는다.**

| 입력 | 가중치 | 연산 | 메모리 | 계산 |
|---|---|---|---|---|
| R(실수) | R | +, × | 1× | 1× |
| R | B(binary) | +, − | **~32× 적음** | **~2× 적음** |

메모리는 32 bit → 1 bit라 32배, 계산은 곱셈이 빠져 대략 2배다 [49:09](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2949s).

### 7.2 Deterministic과 stochastic binarization

[49:09](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2949s) ~ [50:51](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3051s), 슬라이드 60

- **Deterministic**: $q = \text{sign}(r)$. $r \ge 0$이면 $+1$, 아니면 $-1$.
- **Stochastic** (BinaryConnect): $+1$이 될 확률을 hard sigmoid $\sigma(r) = \min(\max(\frac{r+1}{2}, 0), 1)$로 정한다. $r = 0$이면 반반, $r \ge 1$이면 항상 $+1$이다. §4에서 말한 "반올림에 무작위성을 넣으면 도움이 된다"의 1-bit 판이다. 단점: 양자화할 때마다 **하드웨어가 난수를 만들어야** 해서 구현이 어렵다 [50:15](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3015s).

### 7.3 Scale $\alpha$를 붙이면

[50:51](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3051s) ~ [52:36](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3156s), 슬라이드 61

![Binarization에 scale 붙이기 (슬라이드 61)](assets/efficientml-l6-s61-binary-scale.png)

부호만 쓰면($W^\mathbb{B} = \text{sign}(W)$) 복원 오차 $\lVert W - W^\mathbb{B} \rVert_F^2 = 9.28$이고 정확도가 **21.2%** 떨어진다(BinaryConnect). scale 하나를 붙인다.

$$W \approx \alpha\, W^\mathbb{B}, \qquad \alpha = \frac{1}{n}\lVert W \rVert_1 = \frac{16.78}{16} = 1.05$$

오차는 9.24로 조금 줄었을 뿐인데 정확도 변화는 **+0.2%** 가 된다(BWN). 스크립트 §7에서 sign 행렬, 9.28, $\alpha = 1.049$를 확인했다. $\alpha = 1.05$로 반올림해 쓰면 내 계산은 9.25로, 슬라이드 9.24와 소수 둘째 자리만 다르다.

(보충) $\alpha$가 왜 평균 절댓값인가 — $B = \text{sign}(W)$로 고정하고 오차를 $\alpha$로 미분한다.

$$\frac{d}{d\alpha}\sum_i (W_i - \alpha B_i)^2 = -2\sum_i W_i B_i + 2\alpha \sum_i B_i^2 = -2\sum_i |W_i| + 2\alpha n = 0 \ \Rightarrow\ \alpha = \frac{1}{n}\sum_i |W_i|$$

$W_i B_i = |W_i|$, $B_i^2 = 1$이기 때문이다. 스크립트에서 $\alpha$를 0.5~1.6 범위에서 훑어도 최솟값이 1.049다.

(보충) 오차는 조금 줄었는데 정확도는 왜 이렇게 바뀌나 — 이 예제 행렬은 $|W|$가 원래 1 근처라 $\alpha \approx 1$이고, 그래서 오차가 거의 안 바뀐다. 실제 신경망의 가중치는 보통 0.01~0.1 크기다. $\pm 1$로 바꾸면 출력이 10~100배 커져 다음 층 입력 분포가 완전히 망가진다. $\alpha$는 이 **크기(scale)를 되돌리는** 역할이라 실제 모델에서는 효과가 크다. 다만 표의 두 줄은 서로 다른 논문의 결과라 학습 방법도 다르다. 21.4%p 차이 전부가 $\alpha$ 하나 덕분이라고 보면 안 된다.

### 7.4 ★ activation도 binary: XNOR + popcount

[52:36](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3156s) ~ [57:49](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3469s), 슬라이드 62~67

![XNOR + popcount (슬라이드 67)](assets/efficientml-l6-s67-xnor-popcount.png)

가중치 $W = [1, -1, 1, -1]$, 입력 $X = [1, 1, -1, 1]$이면

$$y = 1 \cdot 1 + (-1)\cdot 1 + 1 \cdot (-1) + (-1)\cdot 1 = -2$$

$-1$을 bit 0, $+1$을 bit 1로 저장하면 $b_W = 1010$, $b_X = 1101$이다. 곱의 진리표를 보면 **두 값이 같으면 $+1$, 다르면 $-1$** 이다. bit로 "같으면 1"은 **XNOR**이다 [52:36](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3156s).

| $W$ | $X$ | $WX$ | $b_W$ | $b_X$ | XNOR |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 1 | 1 | 1 |
| 1 | −1 | −1 | 1 | 0 | 0 |
| −1 | −1 | 1 | 0 | 0 | 1 |
| −1 | 1 | −1 | 0 | 1 | 0 |

그런데 XNOR를 그냥 더하면 $1 + 0 + 0 + 0 = 1$로 $-2$가 아니다 [53:46](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3226s). 강사의 설명: **전부 $-1$이라고 가정하고 시작**하면 합은 $-n = -4$다. XNOR가 1인 자리(같은 자리)는 $-1$이 아니라 $+1$이므로 하나당 $2$씩 더한다 [54:54](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3294s).

$$y = -n + 2 \sum_j \text{xnor}(W_j, x_j) = -n + \big(\text{popcount}(W \text{ xnor } x) \ll 1\big)$$

$$= -4 + \text{popcount}(1010 \text{ xnor } 1101) \ll 1 = -4 + \text{popcount}(1000) \ll 1 = -4 + 2 = -2$$

**popcount**는 1의 개수를 세는 연산이고 [56:41](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3401s), $\times 2$는 왼쪽으로 1 bit shift다.

(보충) 식으로 유도 — 값 $v \in \{-1, +1\}$과 bit $b \in \{0, 1\}$은 $v = 2b - 1$이다. 두 값의 곱은 bit가 같으면 $+1$, 다르면 $-1$이므로 $v_W v_X = 2\,\text{xnor}(b_W, b_X) - 1$이다. $n$개를 더하면

$$\sum_j v_{W,j}\, v_{X,j} = 2\sum_j \text{xnor}_j - n = 2 \cdot \text{popcount} - n$$

스크립트 §7에서 무작위 $\pm 1$ 벡터 1만 쌍으로 이 등식이 항상 성립함을 확인했다.

(보충) 컴퓨터 구조로 보면 왜 빠른가

- 64-bit 레지스터 하나에 binary 값 **64개**가 들어간다. XNOR 명령 하나가 곱셈 64번을 한다.
- popcount는 CPU에 명령이 있다 (x86 `POPCNT`, ARM `CNT`). 곱셈-누적 64번이 명령 2~3개로 바뀐다.
- 하드웨어로 만들면 곱셈기(§9에서 보듯 면적 $\propto b^2$)와 덧셈기가 필요 없고, XNOR 게이트와 1을 세는 회로만 있으면 된다.

| 입력 | 가중치 | 연산 | 메모리 | 계산 |
|---|---|---|---|---|
| R | R | +, × | 1× | 1× |
| R | B | +, − | ~32× 적음 | ~2× 적음 |
| B | B | xnor, popcount | ~32× 적음 | **~58× 적음** |

58배는 XNOR-Net 논문이 CPU에서 MAC 대비 XNOR + popcount의 비용 비율로 어림한 값이다 [57:49](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3469s).

### 7.5 정확도

[57:49](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3469s) ~ [59:29](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3569s), 슬라이드 68

![Binarization 정확도 (슬라이드 68)](assets/efficientml-l6-s68-binary-accuracy.png)

AlexNet, ImageNet Top-1 변화:

| 방식 | W bit | A bit | 정확도 변화 |
|---|---|---|---|
| BWN (가중치에 scale) | 1 | 32 | +0.2% |
| BNN (scale 없음) | 1 | 1 | −28.7% |
| XNOR-Net (가중치, activation 둘 다 scale) | 1 | 1 | −12.4% |

가중치만 binary면 거의 손실이 없지만, activation까지 binary로 하면 크게 떨어진다. scale을 붙인 XNOR-Net이 많이 회복하지만 여전히 12% 손실이다. 강사는 XNOR + popcount만으로 만든 RTL을 작은 FPGA에 올려 공개했다고 말한다 [58:56](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3536s).

---

## 8. Ternary 양자화

### 8.1 TWN: 0을 하나 더

[59:29](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3569s) ~ [61:13](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3673s), 슬라이드 69

![Ternary Weight Networks (슬라이드 69)](assets/efficientml-l6-s69-twn.png)

binary의 정확도가 아쉬우니 값을 하나 더 준다. $\{-1, 0, +1\}$.

$$q = \begin{cases} r_t, & r > \Delta \\ 0, & |r| \le \Delta \\ -r_t, & r < -\Delta \end{cases}, \qquad \Delta = 0.7 \times \mathbb{E}(|r|), \quad r_t = \mathbb{E}_{|r| > \Delta}(|r|)$$

예제 행렬로 [60:04](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3604s): $\Delta = 0.7 \times 16.78/16 = 0.73$. 절댓값이 0.73보다 큰 11개는 $\pm 1$, 나머지 5개는 0이 된다. $r_t$는 0이 아닌 11개의 평균 절댓값으로 **1.5**다. 스크립트 §7이 ternary 행렬, 0.73, 11개, 1.50을 그대로 만든다. (보충) 복원 오차 $\lVert W - r_t T \rVert_F^2$를 재 보면 **2.09**로, binary + scale(9.25)의 4분의 1이 안 된다. 작은 가중치를 억지로 $\pm 1.05$로 보내지 않고 0에 두는 것이 크다.

ResNet-18 ImageNet Top-1: full precision **69.6**, binary(BWN) **60.8**, ternary(TWN) **65.3**.

(보충) 0.7은 어디서 왔나 — TWN 논문이 경험식으로 쓴 값이다. 직접 $\lVert W - r_t(\Delta)\, T(\Delta) \rVert^2$을 최소로 하는 $\Delta$를 찾으면 (스크립트 §7) **정규분포에서 $0.77\,\mathbb{E}|W|$, 균등분포에서 $0.67\,\mathbb{E}|W|$** 다. 실제 가중치는 그 사이 어딘가라 0.7은 두 경우의 절충이다.

(보충) ternary가 binary보다 좋은 두 번째 이유 — 0인 가중치는 **계산을 건너뛸 수 있다**. ternary는 양자화이면서 동시에 약한 pruning(Lec 3)이다. 하드웨어에서는 "+1 자리" bitmask와 "−1 자리" bitmask 두 개로 저장하고, 각각 popcount 계열 연산을 해서 빼면 된다.

### 8.2 TTQ: scale도 학습한다

[61:13](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3673s) ~ [62:23](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3743s), 슬라이드 70

![Trained Ternary Quantization (슬라이드 70)](assets/efficientml-l6-s70-ttq.png)

TWN은 양수 쪽과 음수 쪽에 같은 $r_t$를 쓰고 그 값을 식으로 정한다. **TTQ**는 양수 scale $w_p$와 음수 scale $w_n$을 **따로 두고 학습**한다. 가중치를 정규화하고 threshold $t$로 $\{-1, 0, 1\}$을 만든 뒤 $-w_n, 0, w_p$로 바꾼다. ResNet-18에서 **66.6**으로 TWN(65.3)보다 1.3%p 높지만 FP(69.6)와는 아직 3%p 차이다.

---

## 9. 전체 그림: 낮을수록 좋은 게 아니다

[62:23](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3743s) ~ [64:03](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3843s), 슬라이드 71

| | K-means | Linear | Binary/Ternary |
|---|---|---|---|
| 저장 | 정수 index + float codebook | 정수 | 1~2 bit |
| 계산 | float | 정수 | bit 연산 |

강사가 강조한 말 [62:56](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3776s): **"낮을수록 좋은 게 아니다. sweet spot이 있고, 요즘은 대략 4 bit가 좋은 sweet spot이다. 앞으로 더 낮아질 수는 있다."** 이유 [63:30](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3810s):

- bit를 줄이면 **메모리는 선형으로** 줄고, **연산(bit 연산량)은 제곱으로** 준다.
- 그런데 비싼 것은 메모리이고 싼 것은 연산이다(Lec 2, Lec 5 §1의 에너지 표). **비싼 쪽은 천천히, 싼 쪽은 빨리** 준다.
- 그래서 어느 지점부터는 bit를 줄여도 이득이 줄어든다(diminishing return). 하나의 손잡이를 끝까지 돌리지 말고 pruning, 양자화, distillation, NAS를 **같이** 쓰라는 것이 결론이다 [64:03](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3843s).

(보충) 왜 연산은 제곱인가 — $b$-bit 곱셈은 손으로 하는 곱셈처럼 $b$개의 부분곱(각각 $b$-bit AND)을 더한다. 곱셈기 회로는 대략 $b \times b$개의 AND 게이트와 덧셈기 칸으로 되어 있어 **면적과 에너지가 $b^2$에 비례**한다. 32 bit → 4 bit면 메모리는 1/8, 곱셈은 1/64다 (스크립트 §8 표). 4 bit에서 곱셈은 이미 거의 공짜라 더 줄여도 전체 비용을 차지하는 메모리 쪽은 1/2씩만 준다. 반면 정확도는 4 bit 아래에서 빠르게 떨어진다(§7.5, §8).

---

## 10. Mixed-precision 양자화

### 10.1 층마다 bit를 다르게

[64:03](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3843s) ~ [65:11](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3911s), 슬라이드 73~75

Lec 3의 민감도 분석과 같은 생각이다 [64:03](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3843s). 층마다 pruning 비율을 다르게 했듯, **민감한 층은 bit를 많이, 둔한 층은 적게** 준다. 문제는 설계 공간이다. 가중치와 activation 각각 1~8 bit면 층 하나에 $8 \times 8 = 64$가지, 층이 $n$개면 $64^n$가지다 [65:11](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3911s). 손으로 고를 수 없다.

### 10.2 HAQ: 하드웨어에 물어보면서 찾는다

[65:11](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3911s) ~ [66:53](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=4013s), 슬라이드 76~77

![HAQ 구조 (슬라이드 76)](assets/efficientml-l6-s76-haq.png)

- **actor-critic 강화학습** agent가 층마다 (가중치 bit, activation bit)를 고른다.
- 그 정책으로 양자화한 모델을 **실제 하드웨어(또는 시뮬레이터)에 매핑**해서 latency와 에너지를 직접 잰다. 슬라이드 77의 하드웨어는 BitFusion(edge), BISMO(cloud/edge) 같은 bit 수를 바꿔 가며 계산할 수 있는 가속기다.
- 정확도와 latency/에너지를 보상(reward)으로 돌려준다.

(보충) Notion 4장의 **AMC와 같은 구조**다. AMC는 층마다 pruning 비율을, HAQ는 층마다 bit 수를 actor-critic(DDPG)으로 고른다. 같은 MIT HAN Lab 작업이다. 차이는 보상 신호다. FLOPs 같은 대리 지표가 아니라 **하드웨어에서 잰 latency**를 쓴다. Lec 2에서 "FLOPs가 같아도 latency는 다르다"고 한 것을 그대로 반영한 것이다.

강사 스스로 "좀 과하게 복잡하다"고 하면서 대신 **경험 규칙**을 준다 [65:45](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3945s).

- 싸거나 memory-bound인 층은 정확도를 해치지 않으면 FP16/FP32로 둬도 된다.
- compute-bound인 층은 낮은 bit로 하되, 정확도에 민감한지 확인한다.

### 10.3 결과: edge와 cloud의 정책이 반대다

[66:20](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3980s) ~ [67:25](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=4045s), 슬라이드 78~80

![HAQ vs uniform (슬라이드 78)](assets/efficientml-l6-s78-haq-results.png)

MobileNetV1에서 같은 latency일 때 HAQ가 uniform 양자화보다 정확도가 높다. 그래프에서 읽으면 약 45 ms에서 HAQ 약 67.4% 대 uniform 약 62.4%, 약 58 ms에서 70.6% 대 67%다. 같은 정확도면 latency가 더 짧다. 모델 크기, latency, 에너지 중 무엇을 제약으로 걸어도 된다(슬라이드 79).

![Edge와 cloud의 양자화 정책 (슬라이드 80)](assets/efficientml-l6-s80-haq-policy.png)

MobileNetV2에 HAQ가 찾은 정책이다.

- **Edge**: depthwise 층은 **적은** bit, pointwise 층은 **많은** bit
- **Cloud**: 반대 경향. 앞쪽 depthwise는 적게, 뒤쪽 몇 층 depthwise는 많게, pointwise는 적게

(보충) 왜 반대인가 — [Lec 5 §8](efficientml-lecture05-quantization-1.md#8--k-means-양자화로-계산하기-그래도-쓸모-있는-이유)의 arithmetic intensity로 설명된다.

- depthwise conv는 가중치/activation 1 byte당 연산이 아주 적다(채널마다 9번 곱하고 끝). **memory-bound**다. pointwise($1 \times 1$) conv는 모든 입력 채널을 섞어 연산이 많다. 상대적으로 **compute-bound**다.
- edge 가속기는 메모리 대역폭이 작아서 depthwise가 병목이다. 거기 bit를 줄여야 옮기는 byte가 줄어 빨라진다.
- cloud 가속기는 대역폭이 커서 depthwise가 병목이 아니다. 오히려 연산이 많은 pointwise의 bit를 줄여야 빨라진다.

같은 모델이라도 **어떤 하드웨어에 올리느냐에 따라 최적 양자화가 다르다.** 하드웨어를 고리 안에 넣은(hardware-in-the-loop) 탐색이 필요한 이유다.

---

## 11. (보충) 내 실험과 이어지는 곳

| 어디서 | 이 강의의 어느 부분 | 확인할 것 |
|---|---|---|
| DEEPX DX-M1 (INT8 PTQ만, calibration 약 100장) | §3 calibration, §2.3 per-channel | DX-COM이 activation 범위를 무엇으로 정하는지(MinMax, KL, percentile). calibration 이미지를 낮/밤/역광으로 바꿔 정확도 변화 보기. 가중치가 per-channel인지 |
| 대회 E2: Pi 4, ONNX Runtime / NCNN INT8 | §2, §3, §5 | ONNX Runtime `quantize_static`의 `per_channel=True/False`와 `CalibrationMethod`(MinMax, Entropy, Percentile)를 바꿔 가며 YOLO mAP 비교. MobileNet 계열 backbone이면 §5의 큰 손실이 나오는지 |
| 같은 실험에서 PTQ가 많이 떨어지면 | §6 QAT | PyTorch `prepare_qat`으로 몇 epoch fine-tuning 후 다시 변환 |
| llama.cpp Q4_0 / Q4_K | §2.4~2.6 group 양자화 | Q4_0은 INT4 + 32개마다 FP16 scale = 4.5 bit. 모델 파일 크기를 parameter 수로 나눠 실효 bit가 맞는지 |
| Lab 2 | §2.2, §3, §6 | Lab 2가 공개된 시점이 이 강의 끝이다 [68:30](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=4110s). K-means와 linear 양자화, QAT를 코드로 해 본다 |

---

## 12. 요약

**PTQ에서 정하는 세 가지**

| 질문 | 선택지 | 핵심 |
|---|---|---|
| scale을 몇 개 | per-tensor → per-channel → group | 가중치 per-**출력** 채널은 거의 공짜(scale이 합 밖으로 나감). group은 하드웨어 지원이나 weight-only가 필요 |
| 범위를 어디서 자르나 | max, EMA, Laplace 닫힌 식, KL, MSE(OCTAV) | 꼬리가 긴 분포에서 max는 손해. 잘림 오차 ↔ 반올림 오차의 균형 |
| 어떻게 반올림하나 | RTN, AdaRound, stochastic | 목표는 가중치가 아니라 **출력** 오차. 상관된 입력에서 RTN은 최선이 아니다 |

**bit 계산**

| 형식 | 계산 | 실효 bit |
|---|---|---|
| VSQ | $4 + 4/16$ | 4.25 |
| MX4 | $3 + 1/2 + 8/16$ | 4 |
| MXFP4 / NVFP4 | $4 + 8/32$ / $4 + 8/16$ | 4.25 / 4.5 |

**QAT**: float 복사본 + fake quantization + STE. 복사본은 작은 gradient를 모으고, STE는 gradient를 0이 아니게 한다. 둘 중 하나만으로는 안 된다.

**Binary/Ternary**

| | 식 | 예제 숫자 |
|---|---|---|
| binary scale | $\alpha = \lVert W \rVert_1 / n$ | 1.05, 오차 9.28 → 9.24 |
| XNOR | $y = -n + \text{popcount}(W \text{ xnor } x) \ll 1$ | $-4 + 2 = -2$ |
| TWN | $\Delta = 0.7\,\mathbb{E}\lvert w \rvert$, $r_t$ = 남은 것의 평균 | 0.73, 1.5 |
| ResNet-18 | FP / BWN / TWN / TTQ | 69.6 / 60.8 / 65.3 / 66.6 |

**반복해서 나온 생각 네 가지**

1. **세밀할수록 정확하고, 세밀할수록 비싸다.** scale 개수, scale의 bit 수, 하드웨어 복잡도 사이의 균형이 granularity 설계 전부다. VS-Quant와 MX는 "비싼 scale은 드물게, 싼 scale은 촘촘히"로 이 균형을 옮긴다.
2. **오차는 무엇을 기준으로 재느냐에 따라 최적이 달라진다.** MSE냐 KL이냐(§3.5), 가중치 오차냐 출력 오차냐(§4).
3. **양자화는 미분이 안 되니 근사로 미분한다.** STE, AdaRound의 연속 완화, stochastic binarization이 다 같은 문제를 다르게 푼다.
4. **하드웨어가 답을 바꾼다.** Blackwell이 FP4 group scaling을 넣으니 group 양자화가 중요해졌고, edge와 cloud의 최적 bit 배분은 반대다. 지금의 sweet spot은 4 bit 정도다.

**다음 강의 (Lec 7, NAS Part I)**: 영상 끝에서 예고했다 [68:30](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=4110s). 내 계획([공부-방향.md](../공부-방향.md))에서 Lec 7~9(NAS, distillation)는 "시간 있으면"이고, Phase 3은 Lec 10(MCUNet)부터다 → [Lec 10 노트](efficientml-lecture10-mcunet.md).

**다시 볼 때 확인할 곳**

| 시간 | 확인할 것 |
|---|---|
| [12:25](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=745s) ~ [13:36](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=816s) | per-tensor와 per-channel에서 **−1.03 한 칸만** 다른 이유 (§2.2) |
| [19:20](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1160s) ~ [21:40](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1300s) | 4.25 bit와 MX4의 4 bit 계산. 강사가 "2 bit… 아니 1 bit"라고 고쳐 말한다 (§2.5~2.6) |
| [29:09](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1749s) | 자동 자막의 "8.89b"는 슬라이드대로 **3.89b**다 (§3.4) |
| [30:53](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1853s) ~ [32:40](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=1960s) | KL threshold 그림. 잘린 값이 threshold 위치의 점 하나로 몰리는 모습 (§3.5) |
| [37:16](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2236s) ~ [39:32](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2372s) | AdaRound. 슬라이드 42의 식을 §4 보충의 $e^\top H e$와 같이 본다 |
| [44:37](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2677s) ~ [46:52](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2812s) | STE. 계단의 기울기 0 → 항등 함수로 통과 (§6.4) |
| [46:52](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=2812s) | "per-channel이 0.1%에서 70%로"는 표와 다르다. 0.1% → 70.0%는 per-tensor, per-channel은 59.1% → 70.7% (§6.5) |
| [53:46](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3226s) ~ [56:41](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3401s) | XNOR + popcount 유도. "전부 −1이라고 가정하고 같은 자리마다 2를 더한다" (§7.4) |
| [62:56](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3776s) ~ [64:03](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3843s) | "4 bit가 sweet spot", 메모리는 선형·연산은 제곱 (§9) |
| [65:45](https://www.youtube.com/watch?v=wrcgWm_nUeE&t=3945s) | HAQ 대신 쓸 수 있는 경험 규칙: memory-bound 층과 compute-bound 층 (§10.2) |
