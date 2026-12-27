# EfficientML Lecture 5 — Quantization Part I

- 영상: [EfficientML.ai Lecture 5 - Quantization Part I (MIT 6.5940, Fall 2024)](https://www.youtube.com/watch?v=ymAzUz3qlIA) (1:06:29). 강사는 Song Han 교수다. 중간에 Deep Compression을 "몇 년 전 내 논문에서 한 방법"이라고 말한다 [39:59](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2399s).
- 슬라이드: [Lec05-Quantization-I.pdf](https://www.dropbox.com/scl/fi/qc2s9opsa2mnqfithvwz1/Lec05-Quantization-I.pdf?rlkey=sizfzkdv85etnplz1nqgngeql&dl=0), 70쪽. [강의 페이지](https://hanlab.mit.edu/courses/2024-fall-65940)에서 받았다. 영상과 슬라이드 모두 2024 Fall 판이라 내용이 같다.
- 표기: `[mm:ss]`는 영상 시간이고, 누르면 그 시점부터 재생된다. 영어 자동 자막을 30초 단위로 묶어 시간을 찍었기 때문에 **실제 시점보다 최대 30초 앞**에서 시작할 수 있다. "슬라이드 N"은 PDF 아래쪽에 적힌 번호다.
- 강의는 세 부분이다. **① 컴퓨터가 수를 저장하는 방식(정수, FP32, FP16, BF16, FP8, FP4) [~28분]**, **② K-means 양자화와 Deep Compression [~20분]**, **③ Linear 양자화와 정수만으로 하는 행렬곱 [~17분]**. 원래 계획에 있던 **Binary/Ternary 양자화는 다음 강의(Lec 6)로 넘어갔다**.
- 이 노트에서 특히 깊게 다룬 부분: **① 부동소수점에서 지수 bit와 가수 bit가 각각 무엇을 정하는가(§3~4)**, **② K-means 양자화의 gradient를 왜 "합"으로 모으는가(§6.4)**, **③ K-means 양자화가 계산을 안 줄이는데도 LLM에서 쓸모 있는 이유: memory-bound(§8)**, **④ $S$와 $Z$를 구하는 식과 예제 검산(§9)**, **⑤ 정수만으로 행렬곱을 하는 유도 전체와 각 항의 비용(§10~12)**.
- `(보충)`은 강의에 없는 내용을 내가 덧붙인 것이다. 딥러닝이나 컴퓨터 구조에서 강의가 "안다고 치고" 넘어가는 부분을 주로 채웠다. 숫자 검산과 직접 그린 그림은 [assets/efficientml-l5-generate-plots.py](assets/efficientml-l5-generate-plots.py)로 만들었다 (`/usr/local/bin/python3`로 실행. numpy, matplotlib만 쓴다).
- 앞에서 공부한 것을 가정한다. Notion "엣지컴퓨팅공부"의 **2장 Metrics**(Model Size = #Parameters × Bit Width, latency ≈ max(연산 시간, 메모리 시간), 메모리 계층)와 **3~4장 Pruning**이다. 같은 개념을 다른 각도로 본 것은 [CS231n Lecture 11 노트 §2.3~2.4](../../AI/computer-vision/cs231n-lecture11-large-scale-distributed-training.md)(tensor core, mixed precision)에 있다.

---

## 0. 강의 전체 흐름 한눈에

| 시간 | 내용 | 노트 |
|---|---|---|
| [0:00](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=0s) | 모델 크기 = parameter 수 × bit 수. 지난 강의는 앞쪽(pruning), 이번은 뒤쪽 | §1 |
| [1:06](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=66s) | 낮은 bit 연산은 에너지가 적게 든다 | §1 |
| [2:15](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=135s) | **정수**: unsigned, 부호-크기, 2의 보수 | §2.1 |
| [4:00](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=240s) | 고정소수점 | §2.2 |
| [5:03](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=303s) | **FP32**: 부호, 지수, 가수. 0.265625 예제 | §3.1~3.3 |
| [7:25](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=445s) | 0은 어떻게 표현하나 → **subnormal** | §3.4 |
| [11:35](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=695s) | inf와 NaN, 정리 표 | §3.5 |
| [14:27](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=867s) | **지수 → 범위, 가수 → 정밀도**. FP16, BF16 | §4.1 |
| [16:09](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=969s) | 연습: FP16 → 10진수, 2.5 → BF16 | §4.1 |
| [20:14](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1214s) | **FP8**: E4M3, E5M2 | §4.2 |
| [23:10](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1390s) | **INT4와 FP4** (E1M2, E2M1, E3M0) | §4.3 |
| [27:49](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1669s) | 양자화란 무엇인가, quantization error | §5 |
| [28:57](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1737s) | 세 가지 방식의 저장/계산 비교 | §5 |
| [29:31](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1771s) | **K-means 양자화**: codebook과 index | §6.1~6.3 |
| [36:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2188s) | centroid fine-tuning: group by → 합 → 빼기 | §6.4 |
| [37:36](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2256s) | 결과: pruning + quantization + 질문 3개 | §6.5~6.6 |
| [44:04](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2644s) | 몇 bit가 필요한가 (conv 4 bit, FC 2 bit) | §6.7 |
| [45:11](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2711s) | **Huffman coding**, Deep Compression 3단계 | §7 |
| [46:51](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2811s) | SqueezeNet + Deep Compression = 510배 | §7.3 |
| [47:56](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2876s) | K-means 양자화로 계산하기: decode 후 float. **LLM은 memory-bound라 그래도 쓸모 있다** | §8 |
| [49:00](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2940s) | (쉬는 시간 뒤) **Linear 양자화**: $r = S(q-Z)$ | §9 |
| [52:26](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3146s) | scale $S$와 zero point $Z$ 구하기 | §9.2~9.3 |
| [54:07](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3247s) | **정수만으로 하는 행렬곱** 유도 | §10 |
| [56:22](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3382s) | $S_WS_X/S_Y$ = 고정소수점 곱 + bit shift | §10.3 |
| [57:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3448s) | **Symmetric 양자화** ($Z_W = 0$) | §11 |
| [59:11](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3551s) | bias가 있는 FC 층 | §12.1 |
| [61:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3688s) | Conv 층, 계산 흐름도 + 질문 1개 | §12.2 |
| [63:45](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3825s) | 결과: INT8은 이미 표준 | §13 |
| [64:54](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3894s) | 요약, 다음 강의 예고 | §15 |

강의의 줄거리는 한 줄로 이렇다. **가중치를 저장하는 bit 수를 줄이면 모델이 작아지고 에너지가 준다. 비슷한 값을 대표값 몇 개로 묶는 K-means 방식은 저장 공간만 줄이고, 정수 격자에 고르게 올리는 linear 방식은 계산까지 정수로 바꿔 저장과 계산을 모두 줄인다.**

---

## 1. 왜 양자화인가: bit를 줄이면 에너지가 준다

[0:00](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=0s) ~ [2:15](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=135s), 슬라이드 2~4

2장에서 본 식부터 시작한다.

$$\text{Model Size} = \#\text{Parameters} \times \text{Bit Width}$$

모델을 줄이는 길은 두 개다. **parameter 수를 줄이는 것이 pruning(3~4장)이고, parameter 하나당 bit 수를 줄이는 것이 quantization(5~6장)이다** [0:34](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=34s). 둘은 곱으로 묶여 있어서 같이 쓸 수 있다 (§6.5).

![연산별 에너지 (슬라이드 3)](assets/efficientml-l5-s03-energy.png)

bit 수를 줄이면 두 곳에서 이득이 난다.

1. **연산이 싸진다** [1:41](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=101s). 45nm 공정 기준으로 8-bit 정수 덧셈은 0.03 pJ이고 32-bit 실수 덧셈은 0.9 pJ이다. 30배다. 곱셈은 0.2 pJ 대 3.7 pJ이다.
2. **데이터 이동이 줄어든다** [1:55](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=115s). 슬라이드 아래 그림이 "DRAM 접근 한 번 = 산술 연산 200번 이상"이다. 모델이 4배 작아지면 DRAM에서 읽어 올 양도 4배 준다. 2장에서 "computation은 싸고 data movement는 비싸다"고 정리한 것과 같은 이야기다.

- (보충) 슬라이드에는 곱셈 비율이 "16×"로 적혀 있는데 $3.7 / 0.2 = 18.5$배다. 곱셈 한 번과 덧셈 한 번을 묶은 MAC으로 보면 int8 MAC(8-bit 곱 + 32-bit 누적 덧셈) $0.2 + 0.1 = 0.3$ pJ, fp32 MAC $3.7 + 0.9 = 4.6$ pJ로 약 15배다. 32-bit로 누적하는 이유는 §10.2에 있다.
- (보충) 곱셈기의 회로 크기는 대략 bit 수의 **제곱**에 비례한다. $n$-bit 곱셈은 손으로 하는 곱셈처럼 $n$개의 부분곱을 더하는 구조이기 때문이다. 그래서 32 → 8 bit로 4배 줄이면 곱셈 에너지는 4배보다 훨씬 많이 준다. 덧셈은 bit 수에 거의 비례해서 줄어든다.

---

## 2. 정수와 고정소수점

### 2.1 정수: 2의 보수

[2:15](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=135s) ~ [4:00](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=240s), 슬라이드 6

| 방식 | 8-bit 예 | 읽는 법 | $n$-bit 범위 |
|---|---|---|---|
| unsigned | `00110001` = 49 | 각 자리 $2^7, \dots, 2^0$을 더한다 | $[0,\ 2^n - 1]$ |
| 부호-크기 (sign-magnitude) | `10110001` = −49 | 맨 앞은 부호, 나머지 7자리가 크기 | $[-2^{n-1}+1,\ 2^{n-1}-1]$ |
| **2의 보수 (two's complement)** | `11001111` = −49 | **맨 앞 자리만 $-2^7$로 읽는다** | $[-2^{n-1},\ 2^{n-1}-1]$ |

부호-크기 방식은 `00000000`과 `10000000`이 둘 다 0이라 한 칸이 낭비된다. 2의 보수는 맨 앞 자리의 무게를 $+2^7$ 대신 $-2^7$로 바꾼 것이다 [3:22](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=202s). 0은 하나뿐이고, 남는 한 칸이 $-2^{n-1}$(8-bit면 −128)이 된다. 그래서 int8의 범위는 **−128 ~ 127로 음수 쪽이 하나 더 많다**. 이 비대칭은 §11에서 다시 나온다.

(보충) 왜 2의 보수를 쓰나 — 컴퓨터 구조에서 보는 이유

- **덧셈 회로 하나로 뺄셈까지 된다.** $-x$는 "$x$의 모든 bit를 뒤집고 1을 더한 것"이다. 49 = `00110001` → 뒤집기 `11001110` → +1 → `11001111` = −49. 그래서 $a - b$는 $a + (\text{bit 반전}(b) + 1)$로 계산한다. ALU에 뺄셈기를 따로 만들 필요가 없다.
- **부호 없는 덧셈과 bit 단위로 똑같이 동작한다.** `11001111`(−49) + `00110001`(49)을 그냥 더하면 `1 00000000`이 되고, 8-bit 밖으로 넘친 1을 버리면 0이다. 부호를 따로 검사하는 회로가 필요 없다.

### 2.2 고정소수점 (fixed-point)

[4:00](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=240s) ~ [5:03](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=303s), 슬라이드 7

정수 bit 중 어디쯤에 소수점이 있다고 **약속만** 하는 방식이다. 8-bit를 정수 4자리 + 소수 4자리로 약속하면

```
 0 0 1 1 . 0 0 0 1
-2^3 2^2 2^1 2^0 . 2^-1 2^-2 2^-3 2^-4   ->  2 + 1 + 0.0625 = 3.0625
```

같은 bit를 그냥 정수로 읽으면 49이고, 거기에 $2^{-4}$를 곱해도 $49 \times 0.0625 = 3.0625$로 같다 [4:31](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=271s). 즉 **고정소수점 수 = 정수 × (고정된 배율)** 이다. 계산은 정수 회로로 하고 배율은 머릿속에만 있다.

- (보충) 이 생각이 §9의 linear 양자화와 같다. linear 양자화는 $r = S(q - Z)$로 "정수 $q$ × 배율 $S$"인데, 고정소수점은 그중 $S = 2^{-4}$, $Z = 0$인 특수한 경우다. linear 양자화는 배율 $S$를 2의 거듭제곱이 아닌 아무 실수로 고를 수 있게 넓힌 것이다.
- (보충) 고정소수점의 약점은 **범위와 정밀도가 서로 묶여 있다**는 것이다. 소수 자리를 늘리면 정밀해지지만 표현할 수 있는 가장 큰 수가 작아진다. 아주 작은 수와 아주 큰 수를 동시에 다루려면 소수점 위치를 수마다 따로 정해야 한다. 그것이 다음 절의 부동소수점이다.

---

## 3. 부동소수점: FP32

### 3.1 세 부분과 식

[5:03](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=303s) ~ [7:25](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=445s), 슬라이드 8

IEEE 754 표준의 32-bit 실수는 세 부분으로 나뉜다.

```
[ S ][ E E E E E E E E ][ F F F F F F F F F F F F F F F F F F F F F F F ]
 1bit     8bit 지수                      23bit 가수(fraction, mantissa)
```

$$\text{값} = (-1)^{S} \times (1 + \text{Fraction}) \times 2^{\,\text{Exponent} - 127}$$

- **지수(exponent)**: 2를 몇 번 곱할지. 소수점을 어디로 "띄울지(float)" 정한다.
- **가수(fraction)**: $1.xxx$의 소수 부분. 23-bit면 $2^{-1}, 2^{-2}, \dots, 2^{-23}$ 자리다.
- **bias 127** $= 2^{8-1} - 1$. 지수 칸에 적힌 수에서 127을 빼야 실제 지수다 [5:37](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=337s).

**예제: 0.265625** [6:11](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=371s)

1. $1.xxx \times 2^{k}$ 꼴로 바꾼다: $0.265625 = 1.0625 \times 2^{-2}$
2. 지수 칸 = $-2 + 127 = 125$ = `01111101`
3. 가수 = 0.0625 = $2^{-4}$ → 넷째 자리만 1: `0001000…0`
4. 결과: `0 01111101 00010000000000000000000` (스크립트로 확인했다)

### 3.2 (보충) bias는 왜 쓰나

지수는 음수일 수도 있다 ($2^{-2}$처럼). 지수 칸을 2의 보수로 저장해도 될 것 같지만, IEEE는 **"실제 지수 + 127"을 부호 없는 정수로 저장**한다. 이유는 비교 때문이다. 이렇게 하면 지수가 작은 수일수록 지수 칸의 정수가 작아서, 양수 float 두 개를 **그냥 32-bit 부호 없는 정수처럼 비교해도 대소가 맞는다**. 정렬이나 비교에 정수 회로를 그대로 쓸 수 있다.

지수 칸은 부호없는 정수인데 (0 ~ 255) k = -3처럼 음수일 수 있다 -> 그래서 127을 더해 양수로 만들어 저장하고, 읽을 때 127을 뺀다. 
실제 k = -126인데, 이걸 1로 저장한다. 
### 3.3 (보충) 앞의 1은 왜 저장하지 않나

0이 아닌 2진수는 언제나 맨 앞자리가 1이 되도록 소수점을 옮길 수 있다 ($0.0101_2 = 1.01_2 \times 2^{-2}$). 그래서 맨 앞의 1은 **항상 1이라 저장할 필요가 없다**. 이것을 hidden bit(숨은 1)라고 부른다. 공짜로 1 bit의 정밀도를 더 얻는다. FP32의 가수는 23 bit지만 실제 유효 숫자는 24 bit다.

### 3.4 0과 subnormal

[7:25](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=445s) ~ [11:35](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=695s), 슬라이드 9~14

식이 $(1 + \text{Fraction})$이라 가수를 전부 0으로 해도 1 이상이 된다. **0을 만들 수 없다.** 그래서 **지수 칸이 전부 0일 때만 규칙을 바꾼다** [7:59](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=479s).

| | 지수 칸 | 식 |
|---|---|---|
| **normal** | 1 ~ 254 | $(-1)^S \times (1 + F) \times 2^{E - 127}$ |
| **subnormal** | 0 | $(-1)^S \times F \times 2^{1 - 127}$ ← 1을 붙이지 않고, 지수는 $-126$으로 고정 |

이제 지수와 가수가 전부 0이면 $0 \times 2^{-126} = 0$이다. 부호 bit에 따라 +0과 −0이 있다.

| 값 | bit | 계산 |
|---|---|---|
| 가장 작은 양의 **normal** | `0 00000001 000…0` | $(1+0) \times 2^{1-127} = 2^{-126} \approx 1.18 \times 10^{-38}$ |
| 가장 작은 양의 **subnormal** | `0 00000000 000…01` | $2^{-23} \times 2^{-126} = 2^{-149} \approx 1.4 \times 10^{-45}$ [9:47](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=587s) |
| 가장 큰 **subnormal** | `0 00000000 111…1` | $(1 - 2^{-23}) \times 2^{-126}$, normal 최솟값 바로 아래 [10:57](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=657s) |

**subnormal 구간은 간격이 일정하다** [10:22](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=622s). 지수가 고정이고 가수만 바뀌므로 $2^{-149}$씩 고르게 늘어선다. 즉 0 근처에서는 고정소수점(=linear)처럼 동작한다.

- (보충) subnormal이 하는 일은 **0과 가장 작은 normal 사이의 빈틈을 메우는 것**이다. 이게 없으면 $2^{-126}$보다 작은 결과는 모두 0이 된다(underflow). 그러면 $a \ne b$인데 $a - b = 0$이 나오는 일이 생긴다. subnormal이 있으면 그 차이를 작게나마 표현한다. 이것을 gradual underflow라고 한다.

### 3.5 inf, NaN과 정리

[11:35](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=695s) ~ [14:27](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=867s), 슬라이드 15~16

지수 칸이 전부 1(255)이면 수가 아니라 특수값이다. 가수가 0이면 ±∞, 0이 아니면 NaN(Not a Number)이다.

![FP32 정리 (슬라이드 16)](assets/efficientml-l5-s16-fp32-summary.png)

강사가 짚은 점: **NaN은 가수 23 bit가 무엇이든 전부 같은 뜻이라 $2^{23}$개 가까운 칸이 낭비된다** [11:35](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=695s). 32-bit에서는 상관없지만 8-bit에서는 한 칸 한 칸이 귀해서, FP8 E4M3는 이 낭비를 없앤다 (§4.2).

### 3.6 (보충) 간격이 점점 커진다: 상대 오차가 일정하다

normal 구간에서 이웃한 두 수의 간격은 $2^{E-127} \times 2^{-23}$이다. 지수가 1 커질 때마다 간격이 2배가 된다 [13:51](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=831s). 대신 **간격 ÷ 수의 크기는 거의 일정**하다(약 $2^{-23} \approx 10^{-7}$). 그래서 float의 오차는 "소수점 아래 몇째 자리"가 아니라 **"유효숫자 몇 자리"** 로 생각해야 한다.

- 1 근처: 간격 $1.2 \times 10^{-7}$
- 100만 근처: 간격 $0.0625$
- 1억 근처: 간격 $8$. 그래서 FP32로 $10^8 + 1$을 하면 그대로 $10^8$이다.

이 성질이 §6과 §9를 가르는 핵심이다. **float은 0 근처에 칸이 촘촘하고 멀어질수록 성기다. 정수(linear)는 어디서나 간격이 같다.** 신경망의 가중치와 activation은 대부분 0 근처에 몰려 있으므로 원래는 float 쪽이 자연스럽다. 정수로 바꾸면 그만큼 손해를 보는데, 그 손해를 $S$와 $Z$를 잘 골라 줄이는 것이 §9다.

**보충설명** 
1. 작은 float으로 보기

fraction이 2비트뿐이라고 해봅시다. 그러면 1.xx는 네 가지뿐입니다.

1.00 = 1    1.01 = 1.25    1.10 = 1.5    1.11 = 1.75

여기에 2^k를 곱하면 표현할 수 있는 수가 나옵니다.

k = 0 :  1    1.25   1.5   1.75     간격 0.25
k = 1 :  2    2.5    3     3.5      간격 0.5
k = 2 :  4    5      6     7        간격 1
k = 3 :  8    10     12    14       간격 2

구간마다 칸 수는 4개로 같은데 구간의 길이가 2배씩 늘어나니, 간격도 2배씩 늘어납니다.

1       2               4                               8
|.|.|.|.|...|...|...|...|.......|.......|.......|.......|
  촘촘        조금 성김                성김

4. "상대 오차가 일정하다"는 말

수의 크기      간격            간격 / 크기
1              0.00000012      약 10^-7
100만          0.0625          약 10^-7
1억            8               약 10^-7

간격 자체는 크게 다르지만 수의 크기에 비하면 비율이 비슷합니다. 1억에서 8은 1에서 0.00000008만큼 틀리는 것과 같은 수준입니다. 그래서 float32는 "소수점 아래 몇 자리까지 정확"이 아니라 "앞에서부터 약 7자리까지 정확"하다고 봅니다.

5. 양자화와 무슨 상관인가

float :  |    |   |  | | ||||0|||| | |  |   |    |     0 근처가 촘촘
정수  :  |   |   |   |   |   0   |   |   |   |   |     어디서나 같은 간격

신경망 가중치는 대부분 0 근처에 몰려 있어서, 그곳이 촘촘한 float이 잘 맞습니다. 정수로 바꾸면 0 근처의 비슷한 값들이 한 칸으로 뭉쳐 정보가 손실됩니다.

그 손실을 줄이려고 다음 두 값을 잘 고르는 것이 §9의 내용입니다.

- S (scale): 정수 한 칸이 실제 값으로 얼마인지, 즉 눈금 간격
- Z (zero point): 실수 0을 어느 정수에 대응시킬지, 즉 눈금의 위치

## 4. 16-bit, 8-bit, 4-bit 형식

### 4.1 FP16과 BF16

[14:27](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=867s) ~ [20:14](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1214s), 슬라이드 17~19

이 절의 한 줄 요약은 슬라이드 제목 그대로다. **지수 bit 수 → 범위(range), 가수 bit 수 → 정밀도(precision)** [14:27](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=867s).

| 형식 | 지수 | 가수 | bias | 최댓값 | 1 근처 간격 (유효숫자) |
|---|---|---|---|---|---|
| FP32 | 8 | 23 | 127 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-7}$ (약 7자리) |
| FP16 (IEEE half) | 5 | 10 | 15 | **65504** | $9.8 \times 10^{-4}$ (약 3자리) |
| BF16 (Google Brain Float) | **8** | 7 | 127 | $3.4 \times 10^{38}$ | $7.8 \times 10^{-3}$ (약 2자리) |

(표의 최댓값과 간격은 스크립트로 계산했다.)

**BF16은 FP32와 지수 bit가 같다.** 범위는 FP32와 같고 정밀도만 깎았다. 강사의 말로는 "큰 모델을 학습할 때 FP16이 발산하면 BF16을 쓰는 것이 좋은 해결책"이다 [16:09](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=969s).

**연습 1: FP16 `1 10001 1100000000`은 10진수로?** [16:46](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1006s), 슬라이드 18

- bias = $2^{5-1} - 1 = 15$
- 부호: −
- 지수: $10001_2 - 15 = 17 - 15 = 2$
- 가수: $.11_2 = 0.5 + 0.25 = 0.75$
- 답: $-(1 + 0.75) \times 2^2 = -7$

**연습 2: 2.5를 BF16으로?** [18:29](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1109s), 슬라이드 19

- $2.5 = 1.25 \times 2^1$
- 지수 칸: $1 + 127 = 128$ = `10000000`
- 가수: $0.25 = 2^{-2}$ → `0100000`
- 답: `0 10000000 0100000`

(보충) FP16 학습은 왜 발산하나 — 두 가지가 터진다

```
FP16로 70000 저장  -> inf   (최댓값 65504를 넘음: overflow)
FP16로 1e-8 저장   -> 0     (최소 subnormal 6e-8보다 작음: underflow)
BF16로 70000       -> 70144 (범위는 충분, 대신 정밀도 손실)
BF16로 1e-8        -> 1.001e-8
BF16로 1.003       -> 1.0   (가수 7 bit라 1과 1.003을 구분 못 함)
```

- **gradient는 아주 작다.** 깊은 층의 gradient가 $10^{-8}$쯤 되는 일은 흔하다. FP16은 이것을 0으로 만들어서 그 가중치는 학습이 멈춘다. 
이건 gradient 소실이다. 신호가 너무 작아져 학습이 안되는것(gradient는 가중치를 어느쪽으로 얼마나 고칠지를 알려주는 신호라서, 0이 되면 고칠 방향을 잃는다.) 
역전파는 곱셈의 연속이라, 한 경로의 중간 값이 0이 되면, 그 경로로는 앞쪽 층에 아무 신호도 가지않는다. 

- **activation이나 loss가 가끔 아주 크다.** 65504를 넘으면 inf가 되고, inf − inf = NaN이 되면서 loss가 NaN으로 바뀐다. 이것이 "발산"이다.
- FP16으로 학습할 때 쓰는 해결책이 **loss scaling**이다. backward 전에 loss에 큰 수(예: 1024)를 곱해 gradient를 FP16이 표현할 수 있는 범위로 끌어올리고, 가중치를 갱신하기 직전에 다시 나눈다.
- BF16은 범위가 FP32와 같아서 이런 장치가 거의 필요 없다. 대신 정밀도가 낮아 **가중치 자체는 FP32로 보관**하고 계산만 BF16으로 한다. 이것이 mixed precision이다 ([CS231n L11 §2.4](../../AI/computer-vision/cs231n-lecture11-large-scale-distributed-training.md)).
- **BF16 = FP32의 위쪽 16 bit**다. 부호 1 + 지수 8 + 가수 앞 7자리가 그대로 겹친다. 그래서 FP32 ↔ BF16 변환은 아래 16 bit를 잘라내거나(반올림 포함) 0으로 채우면 끝난다. 하드웨어가 아주 싸게 변환할 수 있다는 것도 BF16이 퍼진 이유다.

![형식별 범위와 정밀도](assets/efficientml-l5-fp-range-precision.png)

(보충) 위 그림은 형식마다 "이웃한 수와의 간격 ÷ 수의 크기"를 그린 것이다. **선의 가로 길이가 범위**(지수 bit), **선의 높이가 정밀도**(가수 bit, 낮을수록 정밀)다. BF16(빨강)은 FP32(검정)와 가로 길이가 같고 높이만 높다. FP16(파랑)은 BF16보다 낮지만(더 정밀) 가로가 짧다. 왼쪽 끝에서 선이 비스듬히 올라가는 부분이 §3.4의 subnormal 구간이다(간격이 고정이라 상대 간격이 커진다).

### 4.2 FP8: E4M3와 E5M2

[20:14](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1214s) ~ [23:10](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1390s), 슬라이드 20

NVIDIA가 H100(Hopper)부터 넣은 8-bit 실수다 [20:14](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1214s). 부호 1 bit를 빼면 7 bit가 남고, 이걸 지수와 가수에 어떻게 나눌지가 문제다 [21:27](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1287s). 많이 쓰는 두 가지:

![FP8 (슬라이드 20)](assets/efficientml-l5-s20-fp8.png)

| 형식 | 지수/가수 | 최댓값 | 특수값 | 쓰는 곳 |
|---|---|---|---|---|
| **E4M3** | 4 / 3 | **448** | inf 없음. `S.1111.111`만 NaN | forward (가중치, activation) |
| **E5M2** | 5 / 2 | **57344** | IEEE처럼 inf, NaN 있음 | **backward의 gradient** |

- E4M3는 §3.5의 "NaN 낭비"를 없앴다. 지수가 전부 1이어도 가수가 `111`이 아니면 보통 수로 쓴다. 그래서 IEEE 규칙대로라면 240이었을 최댓값이 448까지 올라간다.
- **gradient에 E5M2를 쓰는 이유** [22:36](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1356s): 지수 bit가 많아 범위가 넓고 정밀도는 낮다. (보충) gradient는 층마다, step마다 크기가 수십 배씩 달라서 범위가 넓어야 한다. 반면 값 하나하나가 정확할 필요는 덜하다. SGD 자체가 noisy한 추정이고, 여러 step에 걸쳐 평균이 맞으면 되기 때문이다. 가중치와 activation은 반대로 범위가 좁고 정밀도가 중요하다.


- E5M2의 실제 범위 
지수가 5비트 -> bias = 2^(5-1) - 1 = 15
양끝의 E=0. 31은 특수 용도 

저장값 E = 1 ~ 30  (저장값 = 실제 k + bias) 
실제 k = -14 ~ 15 
값 = 1.xx * 2^k

가수 비트가 2개니 0.5 + 0.25 = 0.75
최댓값 = 1.75 * 2^15 = 57344

- backward에서 왜 범위가 중요한가: 
gradient는 아주 작은 값부터 큰 갑ㄱㅅ까지 넓게 퍼져있다. 
범위가 좁으면 작은 값들이 다 0이 됨

gradient는 원래 mini-batch로 추정한 값이라 이미 노이즈가 있다.
여러 step에 걸쳐 누적되면서 반올림 오차가 어느 정도 상쇄된다.
가중치 원본은 보통 FP32 같은 높은 정밀도로 따로 두고 업데이트합니다.

- forward: 왜 정밀도가 중요한가
가중치와 activation은 상대적으로 범위가 좁아서, E4M3에 scale을 곱해 맞추면 대체로 담깁니다. 그러면 남는 1비트를 정밀도에 쓰는 편이 낫다.

실수 1.1을 저장하면
E4M3 :  1    1.125   1.25  ...   -> 1.125  (오차 약 2%)
E5M2 :  1            1.25  ...   -> 1.0    (오차 약 9%)

forward의 오차는 층을 지나며 쌓여 예측과 loss를 바꾸고, 그 activation으로 계산하는 gradient까지 틀어지게 합니다.

즉, forward에 E5M2를 쓰면, 보통 손해다. 필요없는 범위르 ㄹ얻으려 정밀도를 버리는 셈. (물론 쓰는 거 자체는 가능하다) 

### 4.3 INT4와 FP4

[23:10](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1390s) ~ [27:49](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1669s), 슬라이드 21

NVIDIA Blackwell(B200)은 FP4까지 지원한다 [22:36](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1356s). 4 bit면 부호를 빼고 3 bit를 나눌 방법이 네 가지다.

![INT4와 FP4 (슬라이드 21)](assets/efficientml-l5-s21-int4-fp4.png)

| 형식 | 표현하는 양수 | 간격 | 강사의 정리 |
|---|---|---|---|
| INT4 (E0M3) | 0, 1, 2, …, 7 (음수는 −8까지) | 일정 | 16개 값 |
| FP4 E1M2 | 0, 0.5, 1, …, 3.5 | 일정 | **INT4 × 0.5와 같다.** 단 +0과 −0이 겹쳐서 15개 값 [24:53](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1493s) |
| FP4 E2M1 | 0, 0.5, 1, 1.5, 2, 3, 4, 6 | 커짐 | 범위가 넓어진다 |
| FP4 E3M0 | 0, 0.25, 0.5, 1, 2, 4, 8, 16 | 2배씩 | 가장 넓다. 전부 2의 거듭제곱 |

지수 bit가 늘수록 위로 갈수록 성기고 범위가 넓어진다. 슬라이드 오른쪽 열은 각 형식을 정수 꼴로 바꿔 본 것이다 (E2M1 × 2 = 0, 1, 2, 3, 4, 6, 8, 12).

- **슬라이드 21의 오타**: E2M1 예시 `0 11 1`이 "$(1+0.5) \times 2^{3-1} = 1$"로 적혀 있다. 식대로 계산하면 $1.5 \times 4 = $ **6**이다 (값 목록의 최댓값 6과도 맞는다). 영상에서도 슬라이드를 따라 "this number is actually one"이라고 읽는다 [26:06](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1566s).
- (보충) 4-bit의 bias는 $2^{E-1} - 1$이라 E1M2는 0, E2M1은 1, E3M0는 3이다. 이 형식들은 칸이 너무 귀해서 inf와 NaN을 아예 두지 않는다 (슬라이드의 "no inf, no NaN").
- (보충) 실제 Blackwell의 FP4는 **E2M1**이다. 다만 FP4 값만 저장하지 않고, 16~32개짜리 작은 묶음마다 scale을 하나씩 따로 붙인다. 4 bit만으로는 범위가 너무 좁아서 "묶음마다 배율"로 보충하는 것이다. 이 생각은 다음 강의의 per-channel/per-group 양자화와 같다.

### 4.4 (보충) 형식 고르는 규칙 한 장

| 상황 | 필요한 것 | 고르는 형식 |
|---|---|---|
| 큰 모델 학습 | 넓은 범위, 적당한 정밀도 | BF16 (+ FP32 master weight) |
| gradient를 8-bit로 | 넓은 범위 | FP8 E5M2 |
| 추론 가중치·activation을 8-bit로 | 정밀도 | FP8 E4M3 또는 **INT8** |
| 엣지 기기(NPU, MCU, 모바일 CPU) 추론 | 정수 회로만 있음 | **INT8** (§9~12) |
| LLM 가중치 압축 | 메모리 4배 절약 | INT4 / FP4 + 묶음별 scale |

---

## 5. 양자화란 무엇인가

[27:49](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1669s) ~ [29:31](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1771s), 슬라이드 22~24

**양자화(quantization)는 연속적이거나 아주 많은 값을, 정해진 적은 수의 값으로 바꾸는 것이다.** 원래 값과 바뀐 값의 차이가 **quantization error**이고, 이것을 줄이는 것이 목표다 [28:24](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1704s). 슬라이드의 예는 연속 신호를 5단계로 자른 그림과, 사진을 16색으로 줄인 그림이다.

- (보충) 16색 사진은 내가 [ML chapter3 k-means lab02](../../AI/ML/chapter3_unsupervised/week1/k-means/lab02-imagecompression.py)에서 직접 해 본 그 image compression이다. 픽셀 색을 K-means로 16개 대표색에 묶고, 픽셀마다 대표색 번호(4 bit)만 저장했다. 이게 그대로 §6의 K-means 가중치 양자화다. 픽셀 색 대신 가중치를 묶을 뿐이다.

강의는 같은 4×4 가중치 행렬로 세 가지 방식을 비교한다. 이 표가 강의 전체의 지도다.

![세 방식 비교 (슬라이드 68)](assets/efficientml-l5-s68-summary-table.png)

| | 원래 | K-means 기반 (§6~8) | Linear (§9~12) | Binary/Ternary (Lec 6) |
|---|---|---|---|---|
| **저장** | float 가중치 | 정수 index + float codebook | **정수 가중치** | 1~2 bit |
| **계산** | float 연산 | **float 연산** (꺼내서 원래 값으로 되돌린 뒤) | **정수 연산** | bit 연산 |
| 이득 | | 저장 공간만 | 저장 공간 + 계산 | |

- (보충) **가중치 양자화와 activation 양자화**는 다르다. 가중치는 학습이 끝나면 고정이라 미리 한 번 양자화해 두면 된다. activation은 입력마다 값이 달라서 실행 중에 양자화해야 하고, 범위를 미리 알 수 없다. K-means 방식은 가중치만 양자화한다. Linear 방식은 정수 연산을 하려고 **가중치와 activation을 둘 다** 정수로 바꾼다. activation 범위를 미리 정하는 방법(calibration)은 다음 강의에서 다룬다.

---

## 6. ★ K-means 기반 양자화

### 6.1 아이디어: 비슷한 값은 같은 값으로

[29:31](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1771s) ~ [33:01](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1981s), 슬라이드 25~28, 논문: Deep Compression [Han et al., ICLR 2016]

4×4 가중치 중 2.09, 2.12, 1.92, 1.87은 전부 2 근처다. **이 정도 차이까지 정확할 필요는 없으니 넷 다 2.0으로 쳐도 된다**는 것이 출발점이다 [30:07](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1807s).

1. 16개 가중치를 K-means로 4개 묶음(cluster)으로 나눈다. 묶음마다 대표값(centroid)이 하나씩 있다.
2. 대표값 4개를 표로 저장한다. 이 표가 **codebook**이다 (float 32-bit).
3. 가중치 자리마다 "몇 번 대표값인지"만 저장한다. 4개 중 하나라 **2-bit 정수 index**면 된다.
4. 쓸 때는 index로 codebook을 찾아 값을 되살린다(reconstructed weights).

![K-means 양자화와 저장 공간 (슬라이드 28)](assets/efficientml-l5-s28-kmeans-storage.png)

```
가중치(float)              index(2-bit)     codebook          되살린 값
 2.09 -0.98  1.48  0.09     3 0 2 1         3:  2.00          2.00 -1.00 1.50 0.00
 0.05 -0.14 -1.08  2.12  ->  1 1 0 3    +    2:  1.50    ->    0.00  0.00 -1.00 2.00
-0.91  1.92  0.00 -1.03     0 3 1 0         1:  0.00         -1.00  2.00 0.00 -1.00
 1.87  0.00  1.53  1.49     3 1 2 2         0: -1.00          2.00  0.00 1.50 1.50
```

quantization error(원래 − 되살린 값)는 −0.14 ~ 0.12 사이다. 스크립트로 계산한 값이 슬라이드와 같다.

### 6.2 (보충) K-means 복습과 초기화

[lab01-kmeans.py](../../AI/ML/chapter3_unsupervised/week1/k-means/lab01-kmeans.py)에서 구현한 Lloyd 알고리즘 그대로다. 가중치는 1차원 숫자라 거리는 $|w - c|$다.

```
centroid K개를 정한다
반복:
  1) 가중치마다 가장 가까운 centroid 번호를 붙인다      (find_closest_centroids)
  2) centroid를 자기 번호가 붙은 가중치들의 평균으로 옮긴다  (compute_centroids)
```

- 슬라이드의 4×4 행렬을 최솟값~최댓값 사이 균등한 4점에서 시작해 돌리면 **슬라이드의 centroid −1, 0, 1.5, 2가 그대로 나온다** (스크립트 §5).
- Deep Compression 논문은 초기화를 세 가지 비교했다. 무작위(Forgy), 분포의 밀도를 따르는 방식, **최솟값~최댓값을 균등하게 나누는 linear 방식**이다. linear가 가장 좋았다. 무작위나 밀도 기반으로 시작하면 centroid가 가중치가 많이 몰린 0 근처에 모인다. 그러면 수는 적지만 영향이 큰 **절댓값이 큰 가중치**를 대표하는 centroid가 없어진다. 3장의 magnitude pruning이 "큰 가중치가 중요하다"고 본 것과 같은 생각이다.

### 6.3 저장 공간은 얼마나 줄어드나

[33:01](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1981s) ~ [36:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2188s)

| | 계산 | 크기 |
|---|---|---|
| 원래 | 32 bit × 16개 | 512 bit = 64 B |
| index | 2 bit × 16개 | 32 bit = 4 B |
| codebook | 32 bit × 4개 | 128 bit = 16 B |
| 양자화 후 합계 | | **20 B, 3.2배 작다** |

이 예는 행렬이 작아서 codebook(16 B)이 index(4 B)보다 크다. 일반적으로 $N$-bit 양자화, 가중치 $M$개, $M \gg 2^N$이면 [34:43](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2083s)

$$\frac{32M}{NM + 32 \cdot 2^N} \;\approx\; \frac{32}{N}\ \text{배}$$

2-bit면 16배, Lab 2에서 할 4-bit면 8배다.

(보충) "$M \gg 2^N$"이 왜 필요한지 숫자로 보면 분명하다 (스크립트 §5).

| $N$ | $M = 16$ | $M = 10{,}000$ | $M = 10^7$ |
|---|---|---|---|
| 2-bit | 3.2배 | 15.9배 | 16.0배 |
| 4-bit | **0.89배 (오히려 커진다)** | 7.9배 | 8.0배 |
| 8-bit | 0.06배 | 3.6배 | 4.0배 |

codebook은 보통 **층마다 하나**라서, 가중치가 수천 개 이상인 층이면 codebook 비용은 무시해도 된다.

### 6.4 ★ centroid를 fine-tuning하기: gradient를 묶어서 더한다

[36:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2188s) ~ [37:36](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2256s), 슬라이드 29~30

양자화하면 정확도가 조금 떨어진다. 그래서 다시 학습해서 되살리는데, 이때 **가중치 16개가 아니라 centroid 4개를 학습한다.**

![centroid fine-tuning (슬라이드 30)](assets/efficientml-l5-s30-kmeans-finetune.png)

1. forward는 되살린 가중치로 한다.
2. backward로 가중치 16개 각각의 gradient를 얻는다.
3. **group by**: gradient를 가중치와 같은 색(같은 index)끼리 모은다.
4. **reduce**: 묶음마다 **더한다**.
5. centroid에서 (합 × learning rate)를 뺀다.

슬라이드 숫자 검산 (learning rate = 1, 스크립트 §5):

| index | 대표값 | 묶인 gradient | 합 | 새 대표값 |
|---|---|---|---|---|
| 3 (파랑) | 2.00 | −0.03, 0.12, 0.02, −0.07 | 0.04 | **1.96** |
| 2 (분홍) | 1.50 | 0.03, 0.01, −0.02 | 0.02 | **1.48** |
| 1 (주황) | 0.00 | 0.02, −0.01, 0.01, 0.04, −0.02 | 0.04 | **−0.04** |
| 0 (초록) | −1.00 | −0.01, −0.02, −0.01, 0.01 | −0.03 | **−0.97** |

(보충) 왜 평균이 아니라 합인가 — chain rule로 보면 정확히 합이다

영상에서 학생이 "왜 gradient를 평균 내지 않고 더하나"를 물었다 [39:20](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2360s). 강사는 "같은 centroid를 여러 가중치가 같이 밀고 있으니 많이 밀수록 많이 움직이게 하려고 더한다. 평균을 써 봐도 된다. 딥러닝은 되는 방법을 쓰는 것이다"라고 답한다. 수식으로 보면 합이 **근사가 아니라 정확한 gradient**다.

가중치 $W_{ij}$는 이제 독립된 변수가 아니라 centroid를 가리키는 값이다: $W_{ij} = C_{I_{ij}}$. centroid $C_k$ 하나를 바꾸면 index가 $k$인 가중치가 **전부 같이** 바뀐다. 그래서 chain rule에 의해

$$\frac{\partial L}{\partial C_k} = \sum_{i,j} \frac{\partial L}{\partial W_{ij}} \cdot \frac{\partial W_{ij}}{\partial C_k} = \sum_{i,j} \frac{\partial L}{\partial W_{ij}} \cdot \mathbb{1}(I_{ij} = k)$$

$\mathbb{1}(\cdot)$은 조건이 맞으면 1, 아니면 0이다. 즉 "같은 색끼리 더하기"가 정확한 미분이다. Deep Compression 논문의 식도 이것이다.

- 이 구조는 2장의 **weight sharing**과 똑같다. Conv 필터 하나를 모든 위치에서 재사용하면, 필터 가중치의 gradient는 모든 위치에서 온 gradient의 **합**이다. K-means 양자화는 "가중치 여러 개가 값 하나를 공유하도록 만드는 것"이라 gradient도 같은 방식으로 모인다.
- 평균을 쓰면 묶음 크기로 나누는 것이라, 큰 묶음의 learning rate만 작게 만든 것과 같다. 틀린 것은 아니지만 정확한 gradient는 아니다.

(보충)
k-meanss는 보통 맨 처음 한 번만 합니다
┌─────────────┬───────────────────────────────────────┬────────────────────────────────────┐
│             │            1단계: k-means              │         2단계: fine-tuning          │
├─────────────┼───────────────────────────────────────┼────────────────────────────────────┤
│ 줄이려는 것.   │ err = (원래 가중치 - centroid)^2의 합     │ 모델의 loss (예: 분류를 틀린 정도)       │  
├─────────────┼───────────────────────────────────────┼────────────────────────────────────┤
│ 방법         │ 묶고 평균 내기 반복                        │ backprop, lr                       │
├─────────────┼───────────────────────────────────────┼────────────────────────────────────┤
│ 바뀌는 것     │ 인덱스와 centroid                        │ centroid만 (인덱스는 고정)            │
└─────────────┴───────────────────────────────────────┴────────────────────────────────────┘


양자화 한 뒤에는 가중치가 centroid를 토대로 가져온 값이기에, centroid  ->  W  ->  loss 순으로 영향을 준다. 
그래서 chain rule이 위처럼 나오는것. 
w / centroids는 centroid를 움직였을떄, 만약 똑같이 가중치가 움직이면 이건 기울기가 1이거, 반면 안움직이면 그대로니까 0.. 

**index는 바뀔 수 있나?** [43:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2608s) 강사는 "가중치가 크게 움직이면 다른 묶음으로 옮겨 갈 수도 있다"고 답한다. 위 식은 index를 고정한 채 centroid만 움직이는 꼴이다. index를 다시 계산할지는 구현의 선택이고, Lab 2에서 직접 보게 된다.

### 6.5 결과: pruning과 같이 쓰면 훨씬 작아진다

[37:36](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2256s) ~ [38:44](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2324s), 슬라이드 31~33

![정확도 손실 vs 압축 후 크기, AlexNet (슬라이드 33)](assets/efficientml-l5-s33-kmeans-accuracy.png)

가로축은 **압축 후 크기 ÷ 원래 크기**다(작을수록 많이 압축). 학생이 이 축의 뜻을 물었고 [38:44](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2324s), 답은 "100 MB가 10 MB가 되면 10%, 32-bit를 8-bit로 바꾸면 25%"다.

그래프에서 눈으로 읽으면, 정확도를 약 0.5% 잃는 지점이

- quantization만: 원래 크기의 약 8%
- pruning만: 약 7%
- **pruning + quantization: 약 3%** (35배 정도 압축)

pruning과 quantization은 줄이는 대상이 달라서(개수 vs 개당 bit) 효과가 곱해진다.

### 6.6 pruning을 먼저 한다

[40:34](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2434s) ~ [43:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2608s), 슬라이드 34~36

순서는 **pruning → quantization**이다 [40:34](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2434s). 쓸모없는 가중치를 먼저 지우면 양자화할 가중치 수가 줄고, centroid를 남은 중요한 가중치에 쓸 수 있어 양자화 오차도 준다.

| 슬라이드 34: pruning 후 (양자화 전) | 슬라이드 36: 양자화 + 재학습 후 |
|---|---|
| ![](assets/efficientml-l5-s34-weight-before.png) | ![](assets/efficientml-l5-s36-weight-after-retrain.png) |

- 왼쪽: magnitude pruning이 0 근처 가중치를 지워서 **0 근처가 비고 봉우리가 둘**이다 [41:08](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2468s). (3장에서 본 "절댓값이 작으면 지운다"의 결과가 분포에 그대로 보인다.)
- 오른쪽: 값이 연속이 아니라 **막대 몇 개(centroid)** 로 바뀌었다. 슬라이드 35(재학습 전)와 비교하면 막대 위치가 조금 옮겨졌다 [42:54](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2574s). §6.4의 fine-tuning이 centroid를 움직인 흔적이다.

"양자화가 pruning보다 나은 경우가 있나?"라는 질문에 [42:19](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2539s) 강사는 "둘 다 쓰는 것이 가장 좋다. 하드웨어에 낮은 정밀도 연산 장치가 없다면 pruning만 할 수 있다. 반대로 pruning을 못 할 이유는 거의 없다. channel pruning처럼 규칙적으로 자르면 남은 가중치가 여전히 dense라 어떤 하드웨어든 빨라진다"고 답한다.

### 6.7 몇 bit가 필요한가

[44:04](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2644s) ~ [45:11](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2711s), 슬라이드 37

![층 종류별로 필요한 bit 수 (슬라이드 37)](assets/efficientml-l5-s37-how-many-bits.png)

AlexNet에서 **Conv 층은 4 bit까지는 정확도가 유지되고 3 bit부터 급격히 떨어진다. FC 층은 2 bit까지 버틴다** [44:37](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2677s). 요즘 LLM(Transformer)은 4 bit면 정확도를 꽤 잘 유지한다.

- (보충) FC가 더 버티는 이유: 2장에서 계산했듯 AlexNet parameter의 96%가 FC 3개에 몰려 있다. 그만큼 **중복이 많아** 몇 개가 부정확해도 티가 덜 난다. Conv는 parameter가 4%뿐인데 연산의 92%를 한다. 값 하나하나가 많은 출력에 재사용되니 오차의 영향이 크다.
- (보충) 4장 AMC가 "층마다 pruning 비율이 달라야 한다"를 찾았듯, **양자화 bit 수도 층마다 달라야 한다**는 결론이 나온다. 이것이 mixed-precision 양자화이고, 뒤 강의에서 강화학습으로 층별 bit 수를 고르는 방법(HAQ)으로 이어진다.
- K는 hyperparameter다 [47:23](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2843s). 위 그래프처럼 bit를 줄여 가며 정확도가 꺾이는 지점을 찾아 정한다 (Conv는 4 bit = K 16, FC는 2 bit = K 4).

---

## 7. Huffman coding과 Deep Compression

### 7.1 Huffman coding

[45:11](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2711s) ~ [45:45](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2745s), 슬라이드 38

슬라이드 36에서 보듯 centroid마다 쓰이는 횟수가 다르다. **자주 나오는 index에는 짧은 code, 드물게 나오는 index에는 긴 code**를 주면 평균 bit 수가 준다. 길이가 다른 code(variable-length coding)를 쓰는 대표 방법이 Huffman coding이다.

(보충) 숫자 예: centroid 4개가 쓰이는 비율이 50%, 25%, 15%, 10%라고 하자.

```
빈도가 가장 작은 둘을 계속 합친다
  0.15 + 0.10 = 0.25
  0.25 + 0.25 = 0.50
  0.50 + 0.50 = 1.00
합친 순서를 거꾸로 따라가며 왼쪽 0, 오른쪽 1을 붙이면
  index A (50%) : 0        1 bit
  index B (25%) : 10       2 bit
  index C (15%) : 110      3 bit
  index D (10%) : 111      3 bit
평균 = 0.5x1 + 0.25x2 + 0.15x3 + 0.10x3 = 1.75 bit  (고정 길이면 2 bit)
```

어떤 code도 다른 code의 앞부분이 아니어서(prefix-free) 구분 기호 없이 이어 붙여도 하나로만 읽힌다. Huffman coding은 **저장할 때만** 쓴다. 실행할 때는 풀어서 고정 길이 index로 되돌린다.

- (보충) 슬라이드 39의 "Encode Index"는 3장의 **압축 저장**에서 나온 "남은 가중치의 위치 정보"다. pruning으로 0을 빼고 저장하면 위치를 같이 저장해야 하는데, 그 위치 값들도 Huffman으로 줄인다.

### 7.2 Deep Compression의 세 단계

[45:45](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2745s) ~ [46:51](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2811s), 슬라이드 39~40

![Deep Compression 파이프라인 (슬라이드 39)](assets/efficientml-l5-s39-deep-compression.png)

| 단계 | 하는 일 | 누적 압축 (정확도 유지) |
|---|---|---|
| ① Pruning | 연결을 자르고 재학습, 반복 (3~4장) | 9~13배 |
| ② Quantization | K-means로 묶고 codebook 재학습, 반복 (§6) | 27~31배 |
| ③ Huffman coding | 가중치 index와 위치 index를 가변 길이로 (§7.1) | **35~49배** |

| 모델 | 원래 → 압축 후 | 배율 (검산) | 정확도 (원래 → 압축 후) |
|---|---|---|---|
| LeNet-300 | 1070 KB → 27 KB | 40배 (39.6) | 98.36% → 98.42% |
| LeNet-5 | 1720 KB → 44 KB | 39배 (39.1) | 99.20% → 99.26% |
| AlexNet | 240 MB → 6.9 MB | 35배 (34.8) | 80.27% → 80.30% |
| VGGNet | 550 MB → 11.3 MB | 49배 (48.7) | 88.68% → 89.09% |
| GoogleNet | 28 MB → 2.8 MB | 10배 | 88.90% → 88.92% |
| ResNet-18 | 44.6 MB → 4.0 MB | 11배 (11.2) | 89.24% → 89.28% |

정확도는 LeNet이 MNIST, 나머지가 ImageNet Top-5다. 정확도가 오히려 조금 오른 경우도 있다. 압축이 regularization처럼 작용한 것으로 본다. GoogleNet과 ResNet은 처음부터 FC가 작은 구조라 배율이 10배 정도로 작다. 가장 많이 줄어드는 것은 FC가 큰 AlexNet, VGG다 (§6.7과 같은 이유).


순서 : PRuning을 먼저 하는게 이득이다. 
양자화부터 하면, 불필요한 가중치들도 양자화 과정을 거치게된다. 
또, pruning하면서 양자화된 중요한 것들도 없애는 문제가 발생할 수 있다. 
### 7.3 처음부터 작은 모델도 줄어드나: SqueezeNet

[46:51](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2811s) ~ [47:56](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2876s), 슬라이드 41~42

**SqueezeNet**은 AlexNet과 정확도가 같으면서 parameter가 50배 적게 설계한 모델이다 (4.8 MB). 기본 블록 **Fire module**은 1×1 conv로 채널을 먼저 줄이고(squeeze, 64 → 16), 1×1과 3×3 conv로 다시 넓혀(expand, 64 + 64) 이어 붙인다. 2장에서 본 ResNet bottleneck처럼 "비싼 3×3을 채널이 적은 곳에서 돌린다"는 생각이다.

| 모델 | 방법 | 크기 | AlexNet 대비 | Top-1 / Top-5 |
|---|---|---|---|---|
| AlexNet | - | 240 MB | 1배 | 57.2% / 80.3% |
| AlexNet | SVD | 48 MB | 5배 | 56.0% / 79.4% |
| AlexNet | Deep Compression | 6.9 MB | 35배 | 57.2% / 80.3% |
| SqueezeNet | - | 4.8 MB | 50배 | 57.5% / 80.3% |
| SqueezeNet | Deep Compression | **0.47 MB** | **510배** | 57.5% / 80.3% |

이미 작은 모델도 10배 더 줄어든다. **설계로 줄이는 것(SqueezeNet, 이후 NAS 강의)과 압축으로 줄이는 것(pruning, quantization)은 서로 대신하지 않고 곱해진다.** 0.47 MB면 MCU의 1 MB Flash에도 들어간다 (2장의 STM32F746 예).

---

## 8. ★ K-means 양자화로 계산하기: 그래도 쓸모 있는 이유

[47:56](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2876s) ~ [49:00](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2940s), 슬라이드 43

![K-means 양자화된 층의 계산 (슬라이드 43)](assets/efficientml-l5-s43-kmeans-compute.png)

실행할 때는 index로 codebook을 찾아 **float 가중치로 되살린 뒤(decode)** 보통의 float conv를 한다. 입력, 가중치, bias, 출력이 전부 float이다. 그래서 슬라이드의 결론은 "**K-means 양자화는 저장 공간만 줄인다. 계산과 메모리 접근은 여전히 float이다**"이다.

그런데 강사는 바로 이어서 이렇게 말한다 [48:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2908s). "그래도 요즘 Transformer와 LLM에서는 아주 쓸모 있다. 사용자 한 명이 글을 생성하는 단계는 **완전히 memory-bound이지 compute-bound가 아니다**. 계산은 FP16으로 해도 괜찮고, 메모리를 FP16 대비 4배 줄이는 것이 크게 도움이 된다."

(보충) memory-bound와 compute-bound — 2장 latency 식의 연장

2장에서 $\text{Latency} \approx \max(T_\text{operation}, T_\text{memory})$로 정리했다. 둘 중 어느 쪽이 큰지 가르는 숫자가 **arithmetic intensity**(산술 강도)다.
( arithmetic intensity: 재료 1 byte로 몇 번 계산하나 ) 

( operation 과 memory는 동시에 진행되기에, 전체 시간은 둘 중 더 느린 시간이 정한다) 

$$\text{arithmetic intensity} = \frac{\text{연산 수 (FLOP)}}{\text{메모리에서 옮긴 byte 수}}$$

하드웨어에도 같은 단위의 기준점이 있다: **최대 연산 속도 ÷ 메모리 대역폭**. H100이면 $989 \text{ TFLOP/s} \div 3.35 \text{ TB/s} \approx 295$ FLOP/byte다 (숫자는 [CS231n L11 노트 §2](../../AI/computer-vision/cs231n-lecture11-large-scale-distributed-training.md)). byte 하나를 가져올 때마다 295번 넘게 계산해야 연산기가 쉬지 않는다. 즉, 1 byte 동안 295이기에, 295보다 작으면 memory bound, 크면 compute-bound다 

```
arithmetic intensity
     낮음 ------------------------ 기준점(295) ------------------------ 높음
     memory-bound                                              compute-bound
     연산기가 데이터를 기다린다                                  메모리가 연산기를 기다린다
     -> 옮기는 byte를 줄여야 빨라진다                            -> 연산을 줄이거나 싸게 해야 빨라진다
     (LLM 토큰 생성, batch 1)                                    (큰 batch의 CNN, LLM의 prompt 처리)
```

**LLM이 토큰 하나를 만들 때** 층마다 $y = Wx$를 한다. $W$가 $d \times d$이고 FP16이면

- 옮기는 양: 가중치 $2d^2$ byte (입력 $x$는 $d$개뿐이라 무시) 
- 연산: $d^2$번 곱하고 더하기 = $2d^2$ FLOP
- arithmetic intensity = **1 FLOP/byte**. 기준점 295보다 300배 낮다. 연산기는 99% 넘게 놀고 있다. (fp16이니 옮기는거에 2bytes, 계산에 곱하기 1번 + 더하기 1번이니 2 FLOP -> 비율은 1FLOP/Byte

그래서 시간은 거의 "가중치 전체를 메모리에서 한 번 읽는 시간"이다. 예로 7B 모델은 FP16 가중치가 14 GB라 H100에서도 토큰 하나에 최소 $14 / 3350 \approx 4.2$ ms가 든다. 가중치를 4-bit로 줄이면 3.5 GB를 읽으면 되니 이론상 약 4배 빨라진다. 읽어 온 뒤 FP16으로 되살리는 계산이 추가되지만, 어차피 놀던 연산기가 하는 일이라 거의 공짜다. (KV cache 읽기는 빼고 가중치만 센 어림값이다.)

정리하면 **K-means(또는 weight-only) 양자화는 "계산"은 못 줄이지만 "옮기는 byte"를 줄인다. memory-bound인 곳에서는 그것이 곧 속도다.** LLM의 weight-only 양자화(AWQ, GPTQ, llama.cpp의 Q4 형식 등)가 노리는 것이 이 효과다. 반대로 큰 batch의 CNN처럼 compute-bound인 곳에서는 float 계산이 그대로 남아 속도 이득이 거의 없다. 그래서 계산까지 정수로 바꾸는 다음 절의 linear 양자화가 필요하다.

- (보충) 겨울방학 계획의 llama.cpp 실험(Q4, Q8별 토큰/초)에서 이것을 직접 확인할 수 있다. memory-bound라면 **토큰/초가 모델 파일 크기에 거의 반비례**해야 한다. 그렇지 않으면 다른 병목(연산, 스레드)이 있다는 뜻이다.

---

## 9. ★ Linear 양자화

### 9.1 정의: 정수를 실수로 옮기는 일차식

[49:00](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2940s) ~ [51:49](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3109s), 슬라이드 46~49, 논문: [Jacob et al., CVPR 2018]

이번에는 **가중치를 정수로 저장하고, 계산도 정수 연산으로 한다.** 저장과 계산을 둘 다 줄이는 것이 목표다 [49:00](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2940s). 강사의 말로는 "휴대폰에서 돌아가는 앱이 AI를 쓴다면 거의 확실히 linear 양자화를 쓰고 있다."

$$r = S\,(q - Z)$$

| 기호 | 뜻 | 형식 |
|---|---|---|
| $r$ | 원래 실수 값 (real) | float |
| $q$ | 양자화된 정수 | $N$-bit 정수 |
| $Z$ | **zero point**. 실수 0에 대응하는 정수 | $N$-bit 정수 |
| $S$ | **scale**. 정수 한 칸이 실수로 얼마인지 | float |

정수를 실수로 옮기는 **일차식(affine mapping)** 이다. 정수 격자를 $Z$만큼 밀고 $S$배로 늘려서 실수 범위에 겹친다.

![정수 범위와 실수 범위의 대응 (슬라이드 49)](assets/efficientml-l5-s49-linear-mapping.png)

$N$-bit 부호 있는 정수의 범위 (§2.1의 2의 보수):

| bit | $q_{\min}$ | $q_{\max}$ |
|---|---|---|
| 2 | −2 | 1 |
| 4 | −8 | 7 |
| 8 | −128 | 127 |
| $N$ | $-2^{N-1}$ | $2^{N-1} - 1$ |

### 9.2 scale $S$ 구하기

[52:26](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3146s) ~ [53:32](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3212s), 슬라이드 50~51

실수 범위의 양 끝이 정수 범위의 양 끝에 맞아야 한다.

$$r_{\max} = S(q_{\max} - Z), \qquad r_{\min} = S(q_{\min} - Z)$$

두 식을 빼면 $Z$가 지워진다.

$$S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}} \qquad \left(= \frac{\text{실수 범위의 폭}}{\text{정수 범위의 폭}}\right)$$

예: 4×4 행렬, 2-bit. $r_{\max} = 2.12$, $r_{\min} = -1.08$이므로 $S = \dfrac{2.12 - (-1.08)}{1 - (-2)} = \dfrac{3.2}{3} \approx 1.07$

### 9.3 zero point $Z$ 구하기

[53:32](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3212s) ~ [54:07](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3247s), 슬라이드 52~53

$r_{\min} = S(q_{\min} - Z)$를 $Z$에 대해 풀고, **정수여야 하므로 반올림한다.**

$$Z = \text{round}\left(q_{\min} - \frac{r_{\min}}{S}\right)$$

예: $Z = \text{round}\left(-2 - \dfrac{-1.08}{1.07}\right) = \text{round}(-0.99) = -1$

이 $S = 1.07$, $Z = -1$로 만든 결과가 슬라이드 47이다 (스크립트 §7로 검산했다).

```
q (2-bit)           S(q - Z) = 1.07 x (q + 1)        오차 (원래 - 되살린 값)
 1 -2  0 -1          2.14 -1.07  1.07  0.00          -0.05  0.09  0.41  0.09
-1 -1 -2  1    ->    0.00  0.00 -1.07  2.14    ->     0.05 -0.14 -0.01 -0.02
-2  1 -1 -2         -1.07  2.14  0.00 -1.07           0.16 -0.22  0.00  0.04
 1 -1  0  0          2.14  0.00  1.07  1.07          -0.27  0.00  0.46  0.42
```

### 9.4 (보충) 거꾸로: 실수를 정수로 바꾸는 식

슬라이드는 $q \to r$ 방향만 적었다. 실제로 양자화할 때는 반대 방향을 쓴다.

$$q = \text{clamp}\Big(\text{round}\big(r / S\big) + Z,\ q_{\min},\ q_{\max}\Big)$$

- 예: $2.09 / 1.07 = 1.96 \to 2$, $2 + (-1) = 1$. 슬라이드의 왼쪽 위 칸과 같다.
- **clamp**(범위 밖이면 끝값으로 자르기)가 필요한 이유: $S$를 정할 때 본 값보다 큰 값이 나중에 들어오면(activation은 입력마다 다르다) 정수 범위를 넘는다. 넘친 값은 끝값에 붙인다. 일부러 $r_{\max}$를 실제 최댓값보다 작게 잡고 드문 큰 값을 잘라 정밀도를 얻는 방법(clipping)이 다음 강의에 나온다.

### 9.5 (보충) $Z$가 정수여야 하는 이유: 0은 정확해야 한다

슬라이드 48의 설명은 "$Z$는 실수 $r = 0$이 정수로 **정확히** 표현되게 한다"이다. $q = Z$이면 $r = S \cdot 0 = 0$이 오차 없이 나온다. $Z$를 실수로 두면 0을 표현하는 정수가 없어서 0이 항상 조금씩 틀린다. 0이 정확해야 하는 곳이 많다.

- **Conv의 zero padding**: 가장자리에 채우는 0이 0이 아니면 모든 경계 출력이 틀어진다.
- **ReLU 출력**: activation의 상당수가 정확히 0이다.
- **pruning된 가중치**: 3~4장에서 0으로 만든 가중치가 양자화 뒤 0이 아니게 되면 sparsity가 깨진다.

### 9.6 (보충) K-means와 linear는 칸을 어디에 두는가

같은 2-bit인데 평균 오차가 K-means(§6.1)는 0.061, linear(§9.3)는 0.150이다. 1.48, 1.53, 1.49가 linear에서는 1.07로, K-means에서는 1.50으로 간다. **linear는 칸 간격이 일정하고, K-means는 가중치가 몰린 곳에 칸을 둔다.**

![K-means 격자와 linear 격자](assets/efficientml-l5-kmeans-vs-linear.png)

위 그림은 pruning된 가중치처럼 봉우리가 둘인 분포를 4-bit(16칸)로 만든 것이다. linear 격자(파랑)는 가중치가 거의 없는 양 끝에도 칸을 쓰고, K-means(빨강)는 봉우리에 칸을 몰아 둔다. 오차(MSE)가 5.7배 차이 난다. 그래도 linear를 쓰는 이유는 다음 절에 있다. **격자가 고르면 곱셈을 정수로 할 수 있다.** K-means의 index끼리는 곱할 수 없다 (index 3 × index 2는 아무 뜻이 없다).

---

## 10. ★ 정수만으로 하는 행렬곱

### 10.1 유도

[54:07](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3247s) ~ [55:49](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3349s), 슬라이드 54

강사가 "lab에서 그대로 코드로 옮길 것이니 남은 20분은 유도에 집중하라"고 한 부분이다 [54:43](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3283s).

$Y = WX$의 세 행렬에 모두 $r = S(q - Z)$를 넣는다.

$$S_Y(q_Y - Z_Y) = S_W(q_W - Z_W) \cdot S_X(q_X - Z_X)$$

$S_Y$로 나누고 $Z_Y$를 넘긴다.

$$q_Y = \frac{S_W S_X}{S_Y}\,(q_W - Z_W)(q_X - Z_X) + Z_Y$$

괄호를 푼다.

$$q_Y = \frac{S_W S_X}{S_Y}\,\big(q_W q_X - Z_W q_X - Z_X q_W + Z_W Z_X\big) + Z_Y$$

### 10.2 각 항은 언제, 얼마에 계산하나

[55:49](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3349s), 슬라이드 55

(보충) 행렬로 쓰면 $Z$ 항이 무엇인지 더 분명하다. 출력 한 칸 $Y_{ik} = \sum_j W_{ij} X_{jk}$ ($j$는 $K$개)에서

$$\sum_j (q_{W,ij} - Z_W)(q_{X,jk} - Z_X) = \underbrace{\sum_j q_{W,ij}\, q_{X,jk}}_{\text{정수 행렬곱}} - Z_W \underbrace{\sum_j q_{X,jk}}_{\text{입력의 열 합}} - Z_X \underbrace{\sum_j q_{W,ij}}_{\text{가중치의 행 합}} + K Z_W Z_X$$

| 항 | 계산 시점 | 비용 |
|---|---|---|
| $q_W q_X$ | 실행 중 | **$N$-bit 정수 곱, 32-bit 정수 누적.** 계산의 거의 전부 |
| $-Z_W q_X$ | 실행 중 (입력마다 열 합이 다르다) | 추가 덧셈 → §11에서 $Z_W = 0$으로 없앤다 |
| $-Z_X q_W$ | **미리** (가중치는 고정, $Z_X$도 미리 정한 상수) | 0 |
| $+Z_W Z_X$ | **미리** | 0 |
| $\times\, S_W S_X / S_Y$ | 값은 미리, 곱은 실행 중 | 고정소수점 곱 + shift (§10.4) |
| $+Z_Y$ | 실행 중 | $N$-bit 정수 덧셈 |

- (보충) "$Z_X$를 미리 안다"는 것은 **activation의 scale과 zero point를 실행 전에 정해 둔다**는 뜻이다. 실제 입력을 보기 전에 정하므로, 대표 입력 몇 백 장을 미리 흘려 보고 범위를 재 둔다. 이것이 calibration이고 다음 강의 내용이다 (슬라이드 63의 예고).

### 10.3 (보충) 누적은 왜 32-bit인가

int8 × int8의 결과는 최대 $128 \times 128 = 16384 = 2^{14}$이라 곱 하나에 이미 15~16 bit가 필요하다. 그걸 $K$개 더하면 $\log_2 K$ bit가 더 필요하다.

| 더하는 곱의 수 $K$ | 예 | 최악의 합 | 필요한 bit (부호 포함) |
|---|---|---|---|
| 9 | 3×3 conv, 입력 채널 1개 | 147,456 | 19 |
| 576 | 3×3 conv, 입력 채널 64개 | 9,437,184 | 25 |
| 4608 | 3×3 conv, 입력 채널 512개 | 75,497,472 | 28 |

16-bit 누적기는 금방 넘친다. 32-bit면 충분히 남는다. 그래서 하드웨어의 INT8 연산기는 거의 다 "8-bit 곱, 32-bit 누적" 구조이고, §1의 에너지 비교에서 MAC을 int8 곱 + int32 덧셈으로 센 이유도 이것이다. 무작위 층으로 돌려 본 실제 누적값은 ±10만 정도로 int32 한계(±21억)에 한참 못 미쳤다 (스크립트 §8).

### 10.4 scale 곱도 정수로: 고정소수점 곱 + bit shift

[56:22](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3382s) ~ [57:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3448s), 슬라이드 56

$M = S_W S_X / S_Y$는 float이다. 여기서 float 곱을 하면 "정수만으로"가 깨진다. 경험적으로 $M$은 항상 0과 1 사이라서 [56:22](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3382s)

$$M = 2^{-n} M_0, \qquad M_0 \in [0.5,\ 1)$$

로 쓸 수 있다. $M_0$ 곱은 **고정소수점 곱**(§2.2)으로, $2^{-n}$은 **오른쪽 bit shift** $n$칸으로 한다. float 연산기가 전혀 필요 없다.

(보충) 숫자로 따라가기 (스크립트 §8의 무작위 층)

```
M = S_W*S_X/S_Y = 0.00127575
  = 0.6532 x 2^-9                      (0.5 이상이 될 때까지 2를 곱한 횟수 n = 9)
M0를 31-bit 고정소수점 정수로 저장:  0.6532 x 2^31 = 1402703442

누적값 acc = 50000 일 때
  float로 하면:  50000 x 0.00127575 = 63.79
  정수로 하면:  (50000 x 1402703442) >> (31 + 9)
              = 70135172100000 / 2^40 = 63.79  -> 반올림해서 64
```

int32 × int32 곱을 64-bit로 받고 shift 하나면 끝난다. MCU나 NPU처럼 float 연산기가 없거나 느린 하드웨어에서도 그대로 돈다.

---

## 11. Symmetric 양자화: $Z_W = 0$

[57:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3448s) ~ [59:11](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3551s), 슬라이드 57~60

가중치는 대체로 **0을 중심으로 한 종 모양 분포**다 [57:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3448s). 그러면 실수 0을 정수 0에 그대로 두어도($Z_W = 0$) 손해가 별로 없다. 실수 범위를 $[-|r|_{\max},\ |r|_{\max}]$로 대칭으로 잡는다.

![Symmetric 양자화, full range mode (슬라이드 59)](assets/efficientml-l5-s59-symmetric.png)

$r_{\min} = S(q_{\min} - Z)$에 $r_{\min} = -|r|_{\max}$, $Z = 0$, $q_{\min} = -2^{N-1}$을 넣으면

$$S = \frac{|r|_{\max}}{2^{N-1}}$$

이다. $S$를 구하는 식이 훨씬 간단해지고, 무엇보다 10.2 표의 실행 중 추가 항 $-Z_W q_X$가 사라진다 [58:04](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3484s).

$$q_Y = \frac{S_W S_X}{S_Y}\,\big(q_W q_X - Z_X q_W\big) + Z_Y$$

(보충) full range와 restricted range

- 슬라이드의 "full range mode"는 $q_{\min} = -128$에 맞춘다. 그러면 $+|r|_{\max}$는 $+128$로 가야 하는데 int8의 최대는 127이라 **양수 쪽 끝 한 칸은 잘린다**.
- 그래서 실제 프레임워크는 가중치를 **$[-127, 127]$로만 쓰고 $S = |r|_{\max} / 127$로 잡는 경우가 많다(restricted range).** −128 한 칸을 버리는 대신 양쪽이 정확히 대칭이 된다. TFLite의 int8 규격도 가중치를 이렇게 정한다.

**activation은 대칭으로 하면 안 된다** — 영상 마지막 질문 [63:13](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3793s)

학생이 범위를 옮기는 것에 대해 묻자 강사는 "왼쪽(음수)에 아무것도 없는 데이터를 대칭으로 하면 범위의 절반을 버린다"고 답한다. ReLU 뒤의 activation이 그렇다. 전부 0 이상이라 음수 칸은 한 번도 쓰이지 않는다.

![ReLU 출력을 4-bit로: asymmetric vs symmetric](assets/efficientml-l5-sym-vs-asym.png)

(보충) 4-bit로 직접 해 보면 symmetric은 16칸 중 8칸만 쓰고, 오차(MSE)가 asymmetric의 3.6배다 (스크립트 §9). 그래서 보통은 **가중치는 symmetric($Z_W = 0$), activation은 asymmetric($Z_X \ne 0$)** 으로 한다. 위 식에서 $Z_W$ 항만 지우고 $Z_X$ 항을 남긴 것이 바로 이 조합이다.

---

## 12. bias를 넣은 FC 층과 Conv 층

### 12.1 FC 층: $Y = WX + b$

[59:11](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3551s) ~ [61:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3688s), 슬라이드 61~64

bias에도 $r = S(q - Z)$를 넣고 $Z_W = 0$을 쓰면

$$S_Y(q_Y - Z_Y) = S_W S_X\,(q_W q_X - Z_X q_W) + S_b\,(q_b - Z_b)$$

bias도 0 근처 종 모양이라 $Z_b = 0$으로 둔다. 그리고 **$S_b = S_W S_X$로 강제한다** [59:47](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3587s). 그러면 $S_W S_X$로 묶인다.

$$S_Y(q_Y - Z_Y) = S_W S_X\,(q_W q_X - Z_X q_W + q_b)$$

$q_b - Z_X q_W$는 전부 미리 아는 값이라 하나로 묶는다: $q_\text{bias} = q_b - Z_X q_W$

$$q_Y = \frac{S_W S_X}{S_Y}\,\big(q_W q_X + q_\text{bias}\big) + Z_Y$$

```
q_Y =  S_W*S_X/S_Y  x  ( q_W q_X  +  q_bias )  +  Z_Y
       ----------       --------     ------       ---
       N-bit로           N-bit 곱     32-bit       N-bit
       rescale           32-bit 누적  (미리 계산)   덧셈
```

(보충) 왜 $S_b = S_W S_X$로 맞추나 — 정수끼리 더하려면 단위가 같아야 한다

누적값 $q_W q_X$의 한 칸은 실수로 $S_W S_X$다. bias를 같은 단위로 양자화해 두면 누적기에 **그냥 정수로 더할 수 있다.** 단위가 다르면 더하기 전에 한쪽을 rescale해야 한다. 대신 $S_W S_X$는 아주 작은 수라(스크립트 예에서 $3.4 \times 10^{-5}$) $q_b = b / (S_W S_X)$는 큰 정수가 된다. 그래서 **$q_b$와 $q_\text{bias}$는 32-bit로 저장한다** (슬라이드 64의 주석). bias는 출력 채널 수만큼뿐이라 32-bit여도 크기 부담은 없다.

### 12.2 Conv 층

[61:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3688s) ~ [63:13](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3793s), 슬라이드 65~66

Conv도 선형 연산이라 곱 자리에 Conv를 넣으면 유도가 똑같다 [61:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3688s).

$$q_Y = \frac{S_W S_X}{S_Y}\,\Big(\text{Conv}(q_W, q_X) + q_\text{bias}\Big) + Z_Y, \qquad q_\text{bias} = q_b - \text{Conv}(q_W, Z_X)$$

![양자화된 Conv 층의 계산 흐름 (슬라이드 66)](assets/efficientml-l5-s66-quantized-conv.png)

```
q_X (int8) --+
             +--> Conv --int32--> (+) --int32--> (x M) ----> (+) --> clamp --> q_Y (int8)
q_W (int8) --+    int8 곱          ^             M0, >>n      ^
                  int32 누적        |                          |
                               q_bias (int32)                Z_Y
```

- 슬라이드 66 오른쪽 그림의 출력이 "quantized outputs $q_W$"로 적혀 있는데 $q_Y$의 오타다.
- (보충) 마지막 **clamp**는 int8 범위 $[-128, 127]$로 자르는 것이다. 여기서 아래쪽 끝을 $Z_Y$로 올리면(실수 0 아래를 자르면) **그게 곧 ReLU**다. ReLU6이면 위쪽 끝도 실수 6에 해당하는 정수로 자른다. 그래서 양자화된 모델에서 ReLU는 따로 계산하지 않고 이 clamp에 합쳐진다. Notion 2장에 적은 "ReLU는 위가 뚫려 있어 양자화가 어렵고 ReLU6은 6으로 막혀 있다"는 메모가 여기서 이어진다. 범위가 6으로 정해져 있으니 $S_Y$를 미리 정하기 쉽다.
- (보충) 추론용 모델에서 BatchNorm은 따로 남지 않는다. BN은 학습이 끝나면 채널마다 "곱하고 더하는" 일차식이라 앞 Conv의 가중치와 bias에 합칠 수 있다(BN folding). 합친 뒤에 양자화한다.

(보충) 실제 규격과 비교: TFLite의 int8 양자화가 이 강의의 식을 거의 그대로 쓴다. 이 강의의 논문(Jacob et al.)이 Google에서 TFLite 양자화를 만든 논문이기 때문이다.

| 강의 | TFLite int8 규격 |
|---|---|
| 가중치 $Z_W = 0$ | 가중치 symmetric, $Z = 0$, 범위 $[-127, 127]$ |
| activation $Z_X \ne 0$ | activation asymmetric int8 |
| $Z_b = 0$, $S_b = S_W S_X$, 32-bit | bias int32, $Z = 0$, scale = 입력 scale × 가중치 scale |
| $S$는 텐서 하나에 하나 | 가중치는 **출력 채널마다** $S$를 따로 둔다 (다음 강의의 per-channel) |

(보충) 스크립트 §8에서 무작위 FC 층(입력 512, 출력 64)을 이 순서대로 정수만으로 계산해 float 결과와 비교했다. 평균 상대 오차 1.3%였다. $q_\text{bias}$를 미리 계산한 것과 매번 $Z_X$ 항을 계산한 것이 bit까지 같다는 것도 확인했다.

---

## 13. 결과: INT8은 이미 표준이다

[63:45](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3825s) ~ [64:54](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3894s), 슬라이드 67

![INT8 결과 (슬라이드 67)](assets/efficientml-l5-s67-int8-results.png)

| 모델 | float | 8-bit 정수 |
|---|---|---|
| ResNet-50 | 76.4% | 74.9% |
| Inception-V3 | 78.4% | 75.4% |

오른쪽 그래프는 Snapdragon 835(Pixel 2의 휴대폰 칩)에서 MobileNet 여러 크기를 돌린 것이다. 가로가 latency, 세로가 정확도라 **왼쪽 위로 갈수록 좋다.** 8-bit(네모)가 float(동그라미)보다 일관되게 왼쪽 위에 있다. 같은 latency면 더 정확하고, 같은 정확도면 더 빠르다 [63:45](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3825s).

강사의 정리: "8-bit 양자화는 이제 아주 성숙했다. 대부분의 하드웨어에 8-bit 정수 연산기가 있다. 휴대폰, MCU, 엣지 기기에서 신경망을 돌린다면 아주 중요한 기술이다" [64:21](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3861s).

- (보충) 표에서 1.5~3%p가 떨어진 것은 텐서마다 scale 하나만 쓰는 단순한 방식 기준으로 보면 된다. 다음 강의의 기법(채널별 scale, 범위 clipping, 양자화를 고려한 학습)으로 이 차이를 더 줄인다.

---

## 14. (보충) 내 실험과 이어지는 곳

| 어디서 | 이 강의의 어느 부분 | 확인할 것 |
|---|---|---|
| 대회 E2: Pi 4에서 PyTorch / ONNX Runtime / NCNN × FP32·INT8 | §9~12 (linear, int8 곱 + int32 누적) | 변환이 **static**(calibration으로 activation $S, Z$를 미리 정함)인지 **dynamic**(실행 중에 잼)인지. 모델 파일이 약 4배 작아졌는지 |
| 같은 실험의 속도 | §8, §10 | Pi 4의 Cortex-A72는 int8 내적 전용 명령(ARMv8.2의 SDOT)이 없는 세대라 INT8 속도 이득이 최신 칩보다 작을 수 있다. 숫자로 재 봐야 안다 |
| DEEPX DX-M1 (INT8 PTQ만 지원, calibration 이미지 약 100장) | §10.2의 "activation $S, Z$를 미리 정한다", §12의 계산 흐름 | NPU 안에서 도는 것이 §12.2의 그림이다. calibration 이미지가 실제 환경과 다르면 activation 범위가 틀려 정확도가 떨어진다 (다음 강의) |
| llama.cpp Q4/Q8 실험 | §8 memory-bound | 토큰/초가 모델 파일 크기에 반비례하는지 |
| Lab 2 | §6 (K-means), §9~12 (linear) | §6.4의 gradient 합, §10의 유도를 코드로 옮긴다 |

---

## 15. 요약

**한 문장**: 가중치와 activation을 적은 bit의 값으로 바꾸면 모델이 작아지고 에너지가 준다. K-means 양자화는 가중치를 대표값 몇 개로 묶어 저장 공간만 줄이고(계산은 float), linear 양자화는 $r = S(q - Z)$로 정수 격자에 올려 저장과 계산을 모두 정수로 바꾼다 [65:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3928s).

**수 표현**

| 형식 | 지수/가수 | 범위 | 1 근처 간격 | 쓰는 곳 |
|---|---|---|---|---|
| FP32 | 8 / 23 | $\pm 3.4 \times 10^{38}$ | $10^{-7}$ | 기준 |
| FP16 | 5 / 10 | $\pm 65504$ | $10^{-3}$ | 추론, loss scaling과 함께 학습 |
| BF16 | 8 / 7 | FP32와 같음 | $8 \times 10^{-3}$ | 학습 |
| FP8 E4M3 | 4 / 3 | $\pm 448$ | $0.125$ | forward |
| FP8 E5M2 | 5 / 2 | $\pm 57344$ | $0.25$ | gradient |
| INT8 | - | $-128 \sim 127$ | 일정 ($S$) | 엣지 추론 |
| FP4 E2M1 / INT4 | 2/1, 0/3 | $\pm 6$ / $-8 \sim 7$ | | LLM 가중치 |

**양자화 두 가지**

| | K-means 기반 | Linear |
|---|---|---|
| 저장 | $N$-bit index + float codebook | $N$-bit 정수 + $S$, $Z$ |
| 계산 | decode 후 float | 정수 곱, 32-bit 누적, 고정소수점 rescale |
| 격자 | 가중치가 몰린 곳에 촘촘히 | 간격 일정 |
| 같은 bit의 오차 | 작다 | 크다 |
| 빨라지는 곳 | memory-bound (LLM 토큰 생성) | compute-bound까지 |
| 재학습 | centroid를 gradient **합**으로 갱신 | (다음 강의: QAT) |
| 핵심 식 | $\partial L / \partial C_k = \sum_{I_{ij}=k} \partial L / \partial W_{ij}$ | $q_Y = \frac{S_W S_X}{S_Y}(q_W q_X + q_\text{bias}) + Z_Y$ |

**반복해서 나온 생각 네 가지**

1. **지수 bit는 범위, 가수 bit는 정밀도.** 8-bit, 4-bit에서는 이 배분이 곧 설계다. 범위가 필요한 gradient는 E5M2, 정밀도가 필요한 가중치는 E4M3다.
2. **pruning과 quantization은 곱해진다.** 개수를 줄이고 개당 bit를 줄인다. Huffman까지 하면 35~49배다.
3. **계산을 줄이는 것과 옮기는 byte를 줄이는 것은 다르다.** K-means 양자화는 뒤쪽만 하지만, LLM처럼 memory-bound인 곳에서는 그것만으로 빨라진다.
4. **정수만으로 계산하려면 미리 할 수 있는 것은 전부 미리 한다.** $Z_W = 0$, $Z_b = 0$, $S_b = S_W S_X$, $q_\text{bias}$는 모두 실행 중 추가 연산을 없애려는 선택이다.

**다음 강의 (Lec 6, Quantization Part II)**: 영상에서 예고한 것은 **binary/ternary 양자화**(1~2 bit) [64:54](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3894s)와 **activation의 zero point를 정하는 법**(슬라이드 63)이다.

**다시 볼 때 확인할 곳**

| 시간 | 확인할 것 |
|---|---|
| [1:41](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=101s) | 슬라이드 3의 곱셈 "16×"는 숫자로 18.5배다 (§1) |
| [9:08](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=548s) ~ [10:57](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=657s) | subnormal의 최솟값·최댓값. 말로 빨리 지나가니 슬라이드 12, 14를 §3.4 표와 같이 본다 |
| [26:06](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=1566s) | 슬라이드 21의 E2M1 `0111` = 1은 오타, 실제로 6이다 (§4.3) |
| [39:20](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2360s) | "합이냐 평균이냐" 질문. 강사는 경험적으로 답했고, chain rule로는 합이 정확하다 (§6.4) |
| [48:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=2908s) | "memory-bound라 FP16 계산이어도 괜찮다"는 한 문장. 이 강의에서 LLM과 가장 직접 이어지는 말이다 (§8) |
| [53:32](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3212s) | "Q min is −1.08"이라고 말하지만 $r_{\min}$(실수 최솟값)이다. $Z$의 답은 슬라이드 53대로 −1이다 (§9.3) |
| [54:43](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3283s) ~ [61:28](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3688s) | 정수 행렬곱 유도 전체. Lab 2 전에 슬라이드 54~64를 한 장씩 넘기며 §10~12와 같이 본다 |
| [63:13](https://www.youtube.com/watch?v=ymAzUz3qlIA&t=3793s) | "절반을 버린다"는 답. activation을 asymmetric으로 하는 이유다 (§11 그림) |
| 슬라이드 66 | 출력 "$q_W$"는 $q_Y$의 오타다 (§12.2) |
