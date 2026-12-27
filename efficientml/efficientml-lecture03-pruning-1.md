# EfficientML Lecture 3 — Pruning and Sparsity Part I

- 영상: [EfficientML.ai Lecture 3 - Pruning and Sparsity Part I (MIT 6.5940, Fall 2024)](https://www.youtube.com/watch?v=EjsB0WgIfUM) (57:56). 강사는 Song Han 교수다. 이 강의의 핵심 논문들(Han et al. 2015, Deep Compression, EIE)을 직접 쓴 사람이다.
- 슬라이드: [Lec03-Pruning-I.pdf](https://www.dropbox.com/scl/fi/6qspcmk8qayy7mft737gh/Lec03-Pruning-I.pdf?rlkey=9jpifc92be0sitiknpbhn9ggf&dl=0), 74쪽. [강의 페이지](https://hanlab.mit.edu/courses/2024-fall-65940)에서 받았다.
- 표기: `[mm:ss]`는 영상 시간이고, 누르면 그 시점부터 재생된다. 자막을 30초 단위로 묶어 시간을 찍었기 때문에 **실제 시점보다 최대 30초 앞**에서 시작할 수 있다. "슬라이드 N"은 PDF 아래쪽에 적힌 번호다.
- pruning은 정할 것이 네 가지다. **① granularity(어떤 모양으로), ② criterion(무엇을), ③ ratio(얼마나), ④ fine-tuning(어떻게 회복하나)**. 이번 강의는 ①, ②와 시연이고, ③, ④와 하드웨어는 [Lec 4 노트](efficientml-lecture04-pruning-2.md)다.
- 이 노트에서 특히 깊게 다룬 부분: **① 가중치를 90% 지워도 메모리가 10배 줄지 않는 이유(§3.2)**, **② OBD 식 유도와, 실제로 magnitude보다 나은지 비교(§4.4)**, **③ regression 방식에서 W를 다시 푸는 효과(§5.3)**, **④ 반복 pruning의 이득이 정말 "반복" 덕분인가(§2.3)**.
- `(보충)`은 강의에 없는 내용을 덧붙인 것이다. 숫자 검산과 실험, 직접 그린 그림은 [assets/efficientml-l3-generate-plots.py](assets/efficientml-l3-generate-plots.py)로 만들었다 (`/usr/local/bin/python3`로 실행, 30초 정도 걸린다).

---

## 0. 강의 전체 흐름 한눈에

| 시간 | 내용 | 노트 |
|---|---|---|
| [1:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=90s) | MLPerf: pruning으로 Llama 2 70B가 2.5배 | §1.1 |
| [3:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=180s) | 메모리 접근은 연산보다 훨씬 비싸다 | §1.2 |
| [4:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=241s) | pruning을 식으로 쓰기, 정할 것 네 가지 | §2.1 |
| [5:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=330s) | 사람 뇌에서도 pruning이 일어난다 | §2.2 |
| [7:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=420s) | AlexNet 실험: 자르기 → 다시 학습 → 반복 | §2.3 |
| [10:33](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=633s) | 모델별 결과, caption 예시 | §2.4 |
| [13:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=781s) | 연구와 산업의 흐름 | §2.5 |
| [15:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=930s) | **granularity**: fine-grained와 coarse-grained | §3.1 |
| [19:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1141s) | fine-grained의 장단점 | §3.2 |
| [20:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1200s) | **pattern-based, 2:4 sparsity** | §3.3 |
| [22:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1350s) | **channel pruning**, 균일 축소와 비교 | §3.4 |
| [26:03](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1563s) | **criterion**: 무엇을 지우나 | §4.1 |
| [27:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1652s) | magnitude (L1, L2) | §4.2 |
| [29:31](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1771s) | scaling factor, BN의 γ 재사용 | §4.3 |
| [32:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1950s) | 2차 미분: Optimal Brain Damage | §4.4 |
| [34:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2072s) | 뉴런 지우기 = 행 지우기, **APoZ** | §5.1~5.2 |
| [38:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2312s) | **regression-based**: 층 출력만 맞추기 | §5.3 |
| [44:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2640s) | MNIST 시연: 70%, 90%, 99% | §6 |
| [54:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=3241s) | 질문: 학습률, 작은 모델을 처음부터 학습하면? | §7 |

---

## 1. 왜 pruning인가

### 1.1 MLPerf 사례

[1:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=90s) ~ [3:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=180s), 슬라이드 5

![MLPerf open division의 pruning 결과 (슬라이드 5)](assets/efficientml-l3-s05-mlperf.png)

MLPerf는 AI 하드웨어의 "올림픽"이다. **closed division**은 모델을 바꿀 수 없고 양자화만 된다. **open division**은 pruning처럼 모델을 바꾸는 기법도 쓸 수 있다. 같은 H200 GPU 하나에서 Llama 2 70B가 4,488 → 11,189로 **2.5배** 빨라졌고, 정확도는 99%를 유지했다.

- **depth pruning**: 층 80개 → 32개
- **width pruning**: FFN 중간 차원을 절반인 14,336으로

(보충) 숫자 확인

- 슬라이드의 원래 차원 "28,762"는 **28,672**의 오타로 보인다. 14,336의 정확히 두 배가 28,672다.
- 층이 2.5배 줄고 FFN 폭이 2배 줄었는데 속도는 2.5배다. 폭 pruning은 FFN만 줄이고 attention은 그대로이며, 실제 처리량은 연산량에만 비례하지 않는다.
- 둘 다 구조째 지우는 coarse-grained pruning이다(§3.4). 남는 모델이 그냥 작은 dense 모델이라 GPU에서 바로 빨라진다.

### 1.2 메모리가 비싸다

[3:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=180s) ~ [4:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=241s), 슬라이드 6

![연산과 메모리 접근의 에너지 (슬라이드 6)](assets/efficientml-l3-s06-energy.png)

| 연산 (45nm) | 에너지 |
|---|---|
| 32-bit int 덧셈 | 0.1 pJ |
| 32-bit float 곱셈 | 3.7 pJ |
| 32-bit SRAM 읽기 | 5 pJ |
| **32-bit DRAM 읽기** | **640 pJ** |

DRAM 읽기 한 번이 float 곱셈 약 170번 값이다. 그래서 목표는 연산 수보다 먼저 **옮길 데이터(모델 크기, activation 크기)를 줄이는 것**이다. 모델이 SRAM에 다 들어갈 만큼 작아지면 가중치 읽기가 640 → 5 pJ로 바뀐다. 이 생각이 Lec 4의 EIE로 이어진다.

---

## 2. ★ Pruning이란

### 2.1 식으로 쓰기

[4:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=241s) ~ [5:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=330s), 슬라이드 8~9

$$\arg\min_{W_P} L(x; W_P) \quad \text{subject to} \quad \lVert W_P \rVert_0 \le N$$

$\lVert W_P \rVert_0$은 **0이 아닌 가중치의 개수**다. "0이 아닌 가중치를 $N$개까지만 쓸 수 있을 때 loss를 가장 작게 하라"는 뜻이다.

(보충) 왜 정확히 풀지 않고 경험 규칙을 쓰나 — 어느 가중치를 남길지는 조합 문제다. 가중치 $n$개에서 $N$개를 고르는 방법은 $\binom{n}{N}$가지이고, $\lVert\cdot\rVert_0$는 미분도 안 된다. 그래서 강의의 나머지는 전부 이 문제를 **근사하는 방법**이다. criterion은 "무엇을 고를까"를, fine-tuning은 "고른 뒤 값을 다시 맞추기"를 맡는다.

### 2.2 뇌에서도 일어난다

[5:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=330s) ~ [6:31](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=391s), 슬라이드 15

뉴런 하나당 synapse 수가 신생아 2,500개 → 2~4세 15,000개 → 성인 7,000개로 변한다. 늘었다가 줄어든다. 신경망도 비슷하게 **크게 학습한 뒤 줄인다**. 이유는 §7의 질문에서 다시 나온다.

### 2.3 ★ 자르기 → 다시 학습 → 반복

[7:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=420s) ~ [10:33](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=633s), 슬라이드 17~20

![AlexNet의 pruning ratio와 정확도 손실 (슬라이드 20)](assets/efficientml-l3-s20-iterative-curve.png)

| 방법 | 정확도 손실이 거의 없는 한계 (AlexNet) |
|---|---|
| 자르기만 (보라) | 약 50% |
| 자르고 fine-tuning (초록) | 약 80% |
| 조금씩 자르고 fine-tuning을 반복 (빨강) | **약 90%** |

가중치 분포도 같이 본다 [7:31](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=451s). 학습 직후에는 0 근처에 몰린 종 모양이다. 자르면 0 근처가 비어 봉우리가 둘이 되고, 다시 학습하면 경계가 부드러워진다. [Lec 5 §6.6](efficientml-lecture05-quantization-1.md#66-pruning을-먼저-한다)에서 K-means 양자화를 할 때 본 봉우리 둘짜리 분포가 여기서 나온다.

(보충) 직접 해 보면 — 8×8 손글씨 숫자(scikit-learn digits)로 64-128-64-10 MLP를 학습하고 층마다 같은 비율로 잘랐다. seed 5개 평균이고, 자르기 전 정확도는 97.8%다 (스크립트 §3).

![pruning, fine-tuning, 반복 비교](assets/efficientml-l3-finetune-curve.png)

| pruning ratio | 80% | 90% | 95% | 97% | 98% |
|---|---|---|---|---|---|
| 자르기만 | 93.2 | 72.3 | 41.2 | 27.9 | 20.2 |
| + fine-tuning 30 epoch | 97.2 | 96.8 | 95.2 | 91.7 | 74.8 |
| 반복 (단계마다 30 epoch) | 97.4 | 96.9 | 96.4 | 95.7 | 92.3 |
| 한 번에 자르고 **반복과 같은 총 epoch** | 97.5 | 97.2 | 96.5 | 94.6 | 82.2 |

- 강의와 같은 순서가 나온다. fine-tuning의 효과가 가장 크다.
- 마지막 줄이 중요하다. 반복은 학습도 더 많이 한다. epoch를 맞추면 **95%까지는 차이가 없고**, 97~98%에서만 반복이 앞선다. 반복의 이득은 아주 많이 자를 때 나타난다. 98%는 seed마다 편차가 커서(표준편차 5~8%p) 방향만 참고한다.

![자르기 전후의 가중치 분포](assets/efficientml-l3-weight-hist.png)

### 2.4 결과

[10:33](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=633s) ~ [13:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=781s), 슬라이드 21~22

| 모델 | 이전 | 이후 | 파라미터 감소 | MAC 감소 |
|---|---|---|---|---|
| AlexNet | 61 M | 6.7 M | 9배 | 3배 |
| VGG-16 | 138 M | 10.3 M | 12배 | 5배 |
| GoogleNet | 7 M | 2.0 M | 3.5배 | 5배 |
| ResNet50 | 26 M | 7.47 M | 3.4배 | 6.3배 |
| SqueezeNet | 1 M | 0.38 M | 3.2배 | 3.5배 |

- **파라미터 감소와 MAC 감소는 다르다** [11:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=661s). AlexNet은 파라미터가 FC 층에 몰려 있는데, FC 가중치는 추론 한 번에 한 번만 곱해진다. 그래서 FC를 많이 지워도 MAC은 덜 준다. conv 가중치는 위치마다 다시 쓰이므로 하나를 지우면 MAC이 여러 번 준다.
- 처음부터 작게 설계한 SqueezeNet도 3.2배 더 준다.
- (보충) 표의 반올림된 값으로 나누면 VGG-16은 13.4배, SqueezeNet은 2.6배라 슬라이드의 배수와 조금 어긋난다. 특히 SqueezeNet은 이전 크기 "1 M"이 반올림된 값이라(원래 약 1.2 M) 그렇다.

이미지 설명(NeuralTalk LSTM)은 90%까지 문장이 멀쩡하고, 95%에서는 "빨간 옷 선수가 달린다"가 "빨간 셔츠와 검고 흰 검은 셔츠를 입은 남자"로 무너진다 [12:31](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=751s). **한계를 넘으면 갑자기 무너진다**는 것을 시연(§6)에서도 본다.

### 2.5 연구와 산업

[13:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=781s) ~ [15:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=930s), 슬라이드 23~25

1989년 Optimal Brain Damage에서 시작해 2015~2016년 Deep Compression과 EIE 이후 논문이 급증했다. 산업에서는 NVIDIA A100이 **2:4 sparsity**를 하드웨어로 지원한다(이론 2배, BERT 실측 1.5배).

---

## 3. ★ Granularity: 어떤 모양으로 자르나

### 3.1 fine-grained와 coarse-grained

[15:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=930s) ~ [19:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1141s), 슬라이드 27~33

![conv 층의 다섯 가지 granularity (슬라이드 33)](assets/efficientml-l3-s33-granularity.png)

conv 가중치는 $[c_o, c_i, k_h, k_w]$ 4차원이라 자르는 단위를 여러 가지로 고를 수 있다. 왼쪽일수록 자유롭고, 오른쪽일수록 규칙적이다.

| 단위 | 지우는 것 | 압축률 | 가속 |
|---|---|---|---|
| fine-grained | 가중치 하나씩 | 가장 높음 | 전용 하드웨어 필요 |
| pattern-based | kernel 안의 정해진 모양 | ↓ | 하드웨어나 컴파일러가 패턴을 알면 |
| vector-level | kernel의 한 줄 | ↓ | ↓ |
| kernel-level | $k_h \times k_w$ 하나 | ↓ | ↓ |
| channel-level | 채널 전체 | 가장 낮음 | **어떤 하드웨어든 바로** |

이유는 GPU가 여러 thread로 **같은 일을 동시에** 하기 때문이다 [16:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=961s). 0의 위치가 제각각이면 thread마다 할 일이 달라진다. 행을 통째로 지우면 남은 것은 그냥 작은 dense 행렬이다.

(보충) 같은 50%를 지워도 잃는 것이 다르다 — 정규분포 $1024 \times 1024$ 가중치에서 절반을 지웠을 때 사라지는 제곱합이다 ([Lec 4 스크립트](assets/efficientml-l4-generate-plots.py) §4).

| 자르는 방법 | 잃는 제곱합 |
|---|---|
| 아무 데나 작은 것부터 | 7.1% |
| 2:4 (4개 중 작은 2개) | 13.2% |
| 행 통째로 | 48.3% |

모든 행의 크기가 비슷한 무작위 행렬이라 행 단위가 특히 불리하게 나온다. 실제 학습된 모델은 채널마다 중요도가 달라 이보다 낫지만, 순서는 같다.

### 3.2 Fine-grained: 90%를 지워도 메모리는 10배 줄지 않는다

[19:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1141s) ~ [20:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1200s), 슬라이드 35~37

원하는 가중치를 골라 지우니 압축률이 가장 높다(§2.4 표). 대신 EIE 같은 전용 하드웨어에서는 빠르지만 일반 GPU에서는 어렵다.

(보충) **0을 빼고 저장하면 "이 값이 원래 어디 있었나"를 같이 저장해야 한다.** 값이 $b_w$ bit, 위치가 $b_i$ bit, sparsity가 $s$면

$$\text{압축 배수} = \frac{b_w}{(1 - s)(b_w + b_i)}$$

| 값 + index | 본전이 되는 sparsity | 50%일 때 | 90%일 때 |
|---|---|---|---|
| 32 + 16 bit | 33% | 1.33배 | 6.7배 |
| 32 + 4 bit | 11% | 1.78배 | 8.9배 |
| 4 + 4 bit | 50% | 1.00배 | **5.0배** |

![index 비용을 넣은 압축 배수](assets/efficientml-l3-index-overhead.png)

- 양자화로 값이 작아질수록 index 비중이 커진다. 4-bit 가중치에 4-bit index면 절반을 지워도 **전혀 이득이 없다**.
- Lec 4에서 EIE가 "연산은 10배, 메모리는 5배" 줄었다고 한다. 4 + 4 bit, 90%의 5.0배와 맞는다.
- mask를 곱해 0으로 만들기만 하고 dense로 저장하면 **메모리도 속도도 그대로**다. PyTorch의 `torch.nn.utils.prune`이 바로 이 상태다. 실제 이득은 sparse 형식으로 저장하거나 구조째 잘라야 생긴다.

### 3.3 Pattern-based: N:M sparsity

[20:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1200s) ~ [22:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1350s), 슬라이드 39~42

![2:4 sparsity와 압축 저장 (슬라이드 41)](assets/efficientml-l3-s41-nm-sparsity.png)

pattern-based pruning은 몇 가지 정해진 모양만 허용한다. 대표가 **2:4 sparsity**다. 연속한 4개마다 2개가 0이라 sparsity는 항상 50%다.

- 남은 값마다 4자리 중 어디였는지 저장한다. 4가지니까 **2 bit**면 된다 [21:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1292s).
- 묶음마다 남는 개수가 똑같다. 행렬을 절반 폭으로 딱 맞게 접을 수 있고, 모든 연산 장치가 같은 양의 일을 한다.
- 정확도는 거의 그대로다. ResNet-50이 76.1 → 76.2다.

(보충) 표기 주의 — 슬라이드는 "M개 중 N개가 **지워진다**"고 쓰지만 논문에서는 보통 "M개 중 N개가 **남는다**"로 쓴다. 2:4는 어느 쪽이든 같지만 1:4는 뜻이 반대가 된다.

### 3.4 Channel pruning

[22:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1350s) ~ [26:03](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1563s), 슬라이드 44~46

![균일 축소와 AMC 비교 (슬라이드 46)](assets/efficientml-l3-s46-amc-vs-uniform.png)

채널을 통째로 지운다. 채널 수가 적은 dense 모델이 남으므로 **CPU든 GPU든 그대로 빨라진다**. 대신 압축률이 낮다. 강사는 MobileNet류에서 약 30%라고 말한다 [23:31](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1411s).

층마다 얼마나 줄일지도 정해야 한다. 모든 층을 똑같이 30% 줄이는 것(uniform shrink)보다 **층마다 다르게** 줄이는 편이 같은 latency에서 정확도가 높다. 그 비율을 찾는 법이 [Lec 4 §2](efficientml-lecture04-pruning-2.md)다. LLM은 관례상 모든 블록의 크기가 같은데, 효율을 끝까지 뽑으려면 그럴 필요가 없다고도 한다 [24:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1470s).

(보충) 채널을 지우면 **두 층이 같이** 바뀐다. 층 $l$의 출력 채널을 지우면 층 $l+1$의 같은 입력 채널도 필요 없다. 폭을 전부 $\alpha$배로 하면 가중치와 MAC이 약 $\alpha^2$배가 되는 이유다. residual 연결이 있으면 더해지는 층끼리 남긴 채널이 같아야 해서, ResNet에서는 묶어서 지워야 한다.

(보충) NPU에 올릴 때 — channel pruning한 모델은 크기만 다른 보통 모델이라 어떤 컴파일러든 받을 수 있다. fine-grained나 2:4는 하드웨어가 지원하지 않으면 0을 그대로 곱한다. DEEPX 같은 NPU에서 pruning을 쓰려면 sparsity 지원 여부를 먼저 문서로 확인하고, 확인이 안 되면 channel pruning부터 하는 것이 안전하다.

---

## 4. ★ Criterion: 어느 synapse를 지우나

### 4.1 직관

[26:03](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1563s) ~ [27:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1652s), 슬라이드 49

$$y = \text{ReLU}(10x_0 - 8x_1 + 0.1x_2)$$

하나만 지워야 한다면 0.1이다. **덜 중요한 것을 지울수록** 정확도가 잘 유지된다. 문제는 중요도를 어떻게 재느냐다.

(보충) 이 직관에는 "입력 $x_0, x_1, x_2$의 크기가 비슷하다"는 가정이 숨어 있다. $x_2$가 늘 1000쯤이면 0.1이 가장 중요하다. BN처럼 입력 크기를 고르게 해 주는 층이 있으면 이 가정이 잘 맞는다.

### 4.2 Magnitude

[27:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1652s) ~ [29:31](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1771s), 슬라이드 50~53

![행 단위 L1 norm pruning (슬라이드 51)](assets/efficientml-l3-s51-l1-row.png)

$$W = \begin{bmatrix} 3 & -2 \\ 1 & -5 \end{bmatrix}$$

| 단위 | 중요도 | 지우는 것 |
|---|---|---|
| 하나씩 | $\lvert w \rvert$ = 3, 2, 1, 5 | 2와 1 |
| 행, L1 | $\sum \lvert w_i \rvert$ = 5, 6 | 첫 행 |
| 행, L2 | $\sqrt{\sum w_i^2}$ = √13, √26 | 첫 행 |

일반적으로 $L_p$ norm을 쓴다. 가장 단순한데도 학계와 산업에서 오래 잘 쓰인다 [28:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1680s).

### 4.3 Scaling factor

[29:31](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1771s) ~ [32:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1950s), 슬라이드 54~56

![BN의 γ를 채널 중요도로 재사용 (슬라이드 56)](assets/efficientml-l3-s56-bn-scaling.png)

채널마다 학습되는 scaling factor를 하나씩 곱하고, 학습하면서 0 쪽으로 밀어 준다. 학습이 끝나면 **factor가 작은 채널**을 지운다(그림에서 0.10, 0.29). 새로 만들 필요 없이 BN에 이미 있는 $\gamma$를 쓰면 된다.

$$z_o = \gamma\, \frac{z_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} + \beta$$

이것이 **Network Slimming**(Liu et al., ICCV 2017)이다.

(보충) 왜 filter의 norm 대신 $\gamma$인가 — BN은 앞 conv 출력을 평균 0, 분산 1로 만든다. conv 가중치를 10배 키워도 BN이 지워 버리므로 **filter norm은 출력 크기를 말해 주지 못한다**. 정규화 뒤에 곱해지는 $\gamma$가 실제 출력 크기다. 채널을 지울 때는 남은 $\beta$가 상수로 더해지던 것도 사라지므로 fine-tuning이 필요하다.

### 4.4 2차 미분: Optimal Brain Damage

[32:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1950s) ~ [34:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2072s), 슬라이드 57~62

![Optimal Brain Damage (슬라이드 62)](assets/efficientml-l3-s62-obd.png)

가중치를 $\delta W$만큼 바꿀 때 loss 변화를 Taylor 전개한다.

$$\delta L = \sum_i g_i\, \delta w_i + \frac12 \sum_i h_{ii}\, \delta w_i^2 + \frac12 \sum_{i \ne j} h_{ij}\, \delta w_i \delta w_j + O(\lVert \delta W \rVert^3)$$

세 가지를 가정해 항을 지운다.

1. loss가 거의 2차 함수다 → 3차 이상 항을 버린다.
2. 학습이 수렴했다 → gradient $g_i \approx 0$이라 1차 항을 버린다.
3. 가중치를 지운 효과가 서로 독립이다 → 교차 항을 버린다.

$w_i$를 0으로 만들면 $\delta w_i$의 크기가 $w_i$이므로

$$\text{importance}_{w_i} = \frac12 h_{ii} w_i^2$$

(보충) magnitude와의 관계 — $h_{ii}$는 loss 골짜기가 그 방향으로 **얼마나 가파른가**다. 모든 $h_{ii}$가 같다면 순서가 $w_i^2$, 즉 magnitude와 같아진다. **magnitude pruning은 골짜기가 모든 방향으로 똑같이 휘었다고 가정한 OBD**인 셈이다.

문제는 Hessian 계산이다. 가중치가 $n$개면 $n \times n$ 행렬이라 전체를 구할 수 없다. 대각만 근사로 구한다.

(보충) 정말 magnitude보다 나은가 — §2.3의 MLP에서 $h_{ii}$를 Fisher 정보의 대각으로 근사해 비교했다(fine-tuning 없이 자른 직후, seed 5개 평균, 스크립트 §4).

| 자른 비율 | 50% | 70% | 80% | 90% |
|---|---|---|---|---|
| magnitude: loss 증가 | 0.002 | 0.022 | **0.118** | **0.717** |
| OBD: loss 증가 | **0.001** | 0.022 | 0.172 | 0.857 |
| 무작위: loss 증가 | 1.314 | 2.101 | 2.286 | 2.318 |

- 둘 다 무작위보다 훨씬 낫다. 하지만 OBD가 magnitude를 이기는 것은 조금 자를 때뿐이고, **많이 자르면 오히려 진다**.
- 많이 자르면 $\delta W$가 커서 가정 1(2차 근사)과 3(독립)이 깨지기 때문으로 보인다. 작은 모델 하나의 결과라 일반화할 수는 없다. 강사도 "어느 기준이 가장 좋다는 결론은 없고, 실험해 봐야 한다"고 말한다 [32:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1950s).
- 교차 항까지 쓰는 후속 방법이 Optimal Brain Surgeon이고, 이를 LLM 크기에서 층 단위로 푸는 것이 슬라이드 참고문헌의 **SparseGPT**다. 양자화의 GPTQ도 같은 계열이다.

---

## 5. Criterion: 어느 뉴런(채널)을 지우나

### 5.1 뉴런 하나 = 가중치 행 하나

[34:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2072s) ~ [35:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2132s), 슬라이드 63

![뉴런 pruning은 coarse-grained pruning이다 (슬라이드 63)](assets/efficientml-l3-s63-neuron-pruning.png)

linear 층에서 출력 뉴런을 지우면 가중치 행렬의 행 하나가, conv 층에서 출력 채널을 지우면 filter 하나가 없어진다. 뉴런 pruning은 **coarse-grained 가중치 pruning**이다.

### 5.2 APoZ: 0을 자주 내는 채널

[35:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2132s) ~ [38:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2312s), 슬라이드 64~66

![Average Percentage of Zeros (슬라이드 66)](assets/efficientml-l3-s66-apoz.png)

ReLU는 0을 많이 만든다. 표본 몇 개를 흘려 채널마다 **0의 평균 비율(APoZ)** 을 세고, 가장 큰 채널을 지운다.

| | 표본 1의 0 | 표본 2의 0 | APoZ |
|---|---|---|---|
| channel 0 | 5 | 6 | 11/32 |
| channel 1 | 5 | 7 | 12/32 |
| channel 2 | 6 | 8 | **14/32 → 지움** |

- 분모는 batch 2 × 4 × 4 = 32다.
- 이 표의 값들은 **가중치가 아니라 activation**이다 [38:02](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2282s). 강사가 쉬는 시간 뒤에 다시 강조한다. magnitude는 가중치만 보면 되지만 APoZ는 **데이터를 실제로 흘려야** 한다.

(보충) 데이터를 써서 통계를 모으는 것은 [Lec 6 §3.3](efficientml-lecture06-quantization-2.md#33-학습이-끝난-뒤-calibration)의 calibration과 같은 절차다. 표본이 실제 입력을 대표해야 한다는 조건도 같다. GELU나 SiLU처럼 정확히 0을 거의 내지 않는 activation에서는 쓸 수 없다.

### 5.3 ★ Regression-based: 층 하나의 출력만 맞추기

[38:32](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2312s) ~ [44:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2640s), 슬라이드 67~72

![regression-based channel pruning (슬라이드 72)](assets/efficientml-l3-s72-regression.png)

LLM에서 전체 loss를 계속 계산하면 너무 비싸다. 대신 **그 층의 출력이 덜 변하게** 자른다. 역전파를 끝까지 하지 않아도 된다.

행렬곱은 입력 채널별 외적의 합이다.

$$Z = XW^\top = \sum_{c=0}^{c_i - 1} X_c W_c^\top$$

입력 채널 $c$를 지우면 이 합에서 항 하나가 빠진다. 출력 $Z$의 크기($b \times c_o$)는 그대로라 자르기 전후를 바로 비교할 수 있다. 채널마다 스위치 $\beta_c$를 단다.

$$\arg\min_{W, \beta} \Big\lVert Z - \sum_{c} \beta_c X_c W_c^\top \Big\rVert_F^2 \quad \text{s.t.} \quad \lVert \beta \rVert_0 \le N_c$$

$\beta_c = 0$이면 채널 $c$를 지운 것이다. 두 단계를 번갈아 푼다.

1. $W$를 고정하고 $\beta$를 풀어 **채널을 고른다**.
2. $\beta$를 고정하고 $W$를 풀어 **남은 채널로 출력을 다시 맞춘다**.

(보충) 2단계가 얼마나 도움이 되나 — 서로 상관된 입력 채널 32개를 만들어 16개로 줄였다. 상대 오차 $\lVert Z - \hat Z\rVert / \lVert Z \rVert$다 (스크립트 §5).

| 방법 | 상대 오차 |
|---|---|
| 가중치 norm으로 고르고 그대로 | 0.676 |
| 가중치 norm으로 고르고 W를 다시 풂 | 0.418 |
| 복원 오차로 고르고 W를 다시 풂 | **0.321** |

- $W$를 푸는 것은 보통의 **최소제곱**이라 역전파 없이 한 번에 답이 나온다.
- 효과가 있는 이유는 채널들이 서로 비슷한 정보를 담기 때문이다. 지운 채널의 몫을 비슷한 채널이 대신한다. 채널이 완전히 독립이면 2단계의 이득은 거의 없다.

---

## 6. 시연: MNIST에서 70%, 90%, 99%

[44:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2640s) ~ [54:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=3241s)

| 자른 비율 | 자른 직후 | fine-tuning 2 epoch 뒤 |
|---|---|---|
| 0% | 98.9% | - |
| 70% | 94.6% | 98.85% |
| 90% | 약 20% | 98.35% |
| 99% | 약 10% (찍는 수준) | **33%** |

90%에서는 자른 직후 거의 망가졌는데 2 epoch 만에 돌아온다. **자른 직후 정확도가 낮다고 실패한 것은 아니다.** 99%에서는 모든 숫자를 2로 답했고, 다시 학습해도 회복되지 않았다.

---

## 7. 질문과 답

- **처음 학습과 fine-tuning은 무엇이 다른가?** [54:34](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=3274s) 학습률을 10배 낮추고 epoch도 5에서 2로 줄였다. 이미 거의 수렴한 모델이기 때문이다.
- **처음부터 작은 모델을 오래 학습하면 안 되나?** [55:02](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=3302s) 경험상 큰 모델을 pruning하는 쪽이 낫다. 차원이 많으면 local minimum이나 안장점에서 빠져나갈 방향이 더 있다. **여분은 학습에 필요하고, 학습이 끝나면 지울 수 있다.**
- **SVD(low-rank)와는?** [56:37](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=3397s) 서로 독립적인 기법이라 같이 쓸 수 있다.

(보충) 두 번째 답에는 반론이 있다. *Rethinking the Value of Network Pruning*(Liu et al., ICLR 2019)은 **구조째 자르는 pruning**에서는 남은 구조를 처음부터 다시 학습해도 비슷한 정확도가 나온다고 보고했다. 이 관점에서 channel pruning은 가중치가 아니라 **좋은 구조를 찾는 것**, 즉 NAS에 가깝다. Lottery Ticket Hypothesis(Frankle & Carbin, ICLR 2019)는 잘라낸 sparse 모델도 **원래 초깃값에서 시작하면** 잘 학습된다고 했다.

---

## 8. 정리

**Granularity**: 자유로울수록 많이 지우고, 규칙적일수록 쉽게 빨라진다. 2:4는 그 중간이다.

**Criterion**

| 기준 | 중요도 | 데이터 필요 | 대상 |
|---|---|---|---|
| magnitude | $\lvert w \rvert$, L1, L2 | 아니오 | 가중치, 행, 채널 |
| scaling | BN의 $\gamma$ | 학습 중에 | 채널 |
| OBD | $\frac12 h_{ii} w_i^2$ | 예 | 가중치 |
| APoZ | 0의 비율 (클수록 지움) | 예 | 뉴런, 채널 |
| regression | 층 출력의 복원 오차 | 예 | 채널 |

**기억할 것 네 가지**

1. **sparsity가 곧 속도는 아니다.** 0을 건너뛰는 하드웨어가 있거나 구조째 잘라야 한다.
2. **sparsity가 곧 압축률도 아니다.** index 비용이 붙는다.
3. **fine-tuning이 가장 큰 차이를 만든다.**
4. 단순한 magnitude가 강한 기준선이다. 복잡한 방법은 이것과 비교해 본 뒤에 쓴다.

**양자화 강의에서 다시 나오는 곳**: 봉우리 둘짜리 분포([Lec 5 §6.6](efficientml-lecture05-quantization-1.md#66-pruning을-먼저-한다)), granularity(Lec 6 §2), fine-tuning으로 회복(Lec 6 §6 QAT), 층마다 다른 민감도(Lec 6 §10 HAQ).

**다음 강의**: 층마다 얼마나 자를지, 어떻게 fine-tuning할지, 하드웨어가 sparsity를 어떻게 쓰는지 → [Lec 4 노트](efficientml-lecture04-pruning-2.md)

**다시 볼 때 확인할 곳**

| 시간 | 확인할 것 |
|---|---|
| [8:31](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=511s) ~ [10:03](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=603s) | 세 곡선이 오른쪽 위로 옮겨 가는 과정 (§2.3) |
| [20:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1230s) ~ [22:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1321s) | 2:4 패턴과 "index에 왜 2 bit인가" (§3.3) |
| [33:00](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=1980s) ~ [34:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2041s) | Taylor 항을 하나씩 지우는 이유 (§4.4) |
| [38:02](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2282s) | APoZ의 표가 가중치가 아니라 activation이라는 정정 (§5.2) |
| [41:01](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2461s) ~ [43:33](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=2613s) | 외적의 합과 $\beta$ (§5.3) |
| [2:30](https://www.youtube.com/watch?v=EjsB0WgIfUM&t=150s) | 자막은 층 수가 "8 to 32"로 나오지만 슬라이드대로 **80 → 32**다 (§1.1) |
