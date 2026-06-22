# TinyGPT

`Introduction.ipynb`에서 구현한 GPT 구조를 바탕으로, Arthur Conan Doyle의 셜록 홈즈 작품들의 문체를 모방하는 GPT를 학습합니다.

## v1 — char-level, 단일 작품 (최종 결과물)

**이 v1 모델(`tinygpt_sherlock.pt`)이 최종 결과물입니다.**

### 데이터셋

- 원본: `The Adventures of Sherlock Holmes by Arthur Conan Doyle.html` (Project Gutenberg HTML eBook)
- 전처리: PG 헤더/목차/라이선스 보일러플레이트 제거, HTML 태그 제거 후 본문 12개 챕터만 추출 → `DataSet_adventures_only.txt`
- 크기: 561,182자, char-level vocab_size = 87
- 분할: train 90% (505,063자) / val 10% (56,119자)

### 모델 구조 / 학습 설정 (CPU 학습용, 2 vCPU 환경 실측 기준)

CPU 전용 환경(GPU 없음, 2 vCPU)에서 학습이 가능하도록, 원래 설정(emb_dim=128, num_layers=4)보다 가벼운 하이퍼파라미터로 조정했습니다.

| 하이퍼파라미터 | 값 |
|---|---|
| `block_size` (context length) | 32 |
| `emb_dim` | 64 |
| `num_heads` | 4 |
| `num_layers` | 2 |
| `dropout` | 0.1 |
| `batch_size` | 256 |
| optimizer | AdamW, lr=3e-4 |
| 모델 파라미터 수 | 약 113,000개 |

### 실제 학습 결과

1차로 5 epoch 학습(2,093초 ≈ 34.9분, 체크포인트 `tinygpt_sherlock_epoch5.pt`)한 뒤, 4단계 평가에서 비문이 많다고 판단되어 epoch 17까지 추가 학습했습니다.

| epoch | train loss | val loss | 소요 시간 |
|---|---|---|---|
| 0 | 2.2198 | 1.8301 | 421.8s |
| 1 | 1.8110 | 1.6841 | 416.2s |
| 2 | 1.7135 | 1.6165 | 417.5s |
| 3 | 1.6600 | 1.5796 | 420.2s |
| 4 | 1.6244 | 1.5534 | 417.5s |
| 5 | 1.5979 | 1.5352 | 433.8s |
| 6 | 1.5777 | 1.5191 | 424.8s |
| 7 | 1.5608 | 1.5072 | 424.1s |
| 8 | 1.5468 | 1.4971 | 418.1s |
| 9 | 1.5352 | 1.4896 | 417.7s |
| 10 | 1.5251 | 1.4835 | 417.2s |
| 11 | 1.5165 | 1.4765 | 420.1s |
| 12 | 1.5088 | 1.4708 | 419.6s |
| 13 | 1.5019 | 1.4697 | 418.9s |
| 14 | 1.4960 | 1.4636 | 418.8s |
| 15 | 1.4906 | 1.4613 | 414.5s |
| 16 | 1.4859 | 1.4588 | 419.1s |
| 17 | 1.4814 | 1.4559 | 431.6s |

val loss는 계속 감소했지만(개선 폭은 둔화), epoch 17에서 학습을 종료했습니다. 최종 체크포인트는 `tinygpt_sherlock.pt`로 저장되어 있습니다. 생성 결과에 존재하지 않는 단어 철자(예: `carresty`, `writive`)가 자주 섞여 나와, 완성도를 더 높이기 위해 v2로 구조 확장을 시도했습니다.

## v2 — BPE 서브워드 + 확장 데이터셋 + 더 큰 모델 (중단)

이 sandbox 환경(CPU 2 vCPU)이 1 epoch(약 80분)를 완료하기 전에 반복적으로 재시작되어, 여러 차례 재시도했음에도 v2 체크포인트를 단 한 번도 완성하지 못했습니다. 추가 학습을 포기하고 v1을 최종 결과물로 확정했습니다. 아래는 시도했던 설계와 실측 기록입니다.

### 변경 사항

| 항목 | v1 | v2 |
|---|---|---|
| 데이터셋 | Adventures 1편 (56만자) | Conan Doyle 셜록 홈즈 8편 (311만자) |
| 토큰화 | char-level (vocab=87) | **BPE 서브워드** (vocab=1500, `bpe_tokenizer.json`) |
| 모델 크기 | 113K 파라미터 | 347K 파라미터 |

### 데이터셋 확장

기존 *The Adventures of Sherlock Holmes*에 같은 작가의 공개 도메인 작품 7편을 Project Gutenberg에서 추가했습니다.

- A Study in Scarlet, The Sign of the Four, The Memoirs of Sherlock Holmes, The Hound of the Baskervilles, The Return of Sherlock Holmes, His Last Bow, The Valley of Fear
- 전처리: `*** START/END OF THE PROJECT GUTENBERG EBOOK ***` 사이 본문만 추출, `[Illustration: ...]` 블록 제거, 줄바꿈 줄임(원본의 줄바꿈은 보존하지 않고 문단 단위로 재구성)
- 최종 `DataSet.txt`: 3,110,439자 (기존 561,182자의 약 5.5배)
- v1에서 쓰인 단일 작품본은 `DataSet_adventures_only.txt`로 보존

### 왜 char-level이 아니라 BPE인가

char-level 모델은 한 글자씩 예측하므로, 문장 하나를 완성하려면 수십 번의 예측이 연쇄적으로 맞아야 하고, 이 과정에서 존재하지 않는 단어가 쉽게 생성됩니다. BPE(서브워드) 토큰화로 바꾸면 모델이 항상 어휘에 있는 단위만 조합하게 되어 철자 오류가 구조적으로 줄어듭니다.

**단어 단위(whitespace 토큰화)는 시도해보고 폐기했습니다**: 이 데이터셋(705,570 단어 토큰, 19,751 종)에서 vocab=8,000 단어로도 커버리지 97.5%였지만, 실측 결과 softmax(출력층) 비용 때문에 1 epoch에 **3.9시간**이 걸려 비현실적이었습니다. GPT-2 방식 byte-level BPE(vocab=1,500)는 `<unk>` 없이 모든 문자를 항상 커버하면서도 출력층 비용을 크게 낮춥니다.

### 하이퍼파라미터 선택 (CPU 실측 기반, 2 vCPU)

여러 vocab/모델 크기 조합을 실측한 결과:

| 설정 | 파라미터 수 | epoch당 시간 |
|---|---|---|
| 단어 단위, vocab=8,000, emb=128/layers=4 | 2.86M | 235.5분 (폐기) |
| BPE vocab=1,500, emb=64/layers=2 | 297K | 86.2분 |
| **BPE vocab=1,500, emb=64/layers=3 (채택)** | **347K** | **약 80분** (실측 0.676초/step × 7,030 step) |
| BPE vocab=1,500, emb=96/layers=3 | 631K | 135.8분 |
| BPE vocab=1,500, emb=128/layers=4 | 1.19M | 219.6분 |

| 하이퍼파라미터 | 값 |
|---|---|
| 토큰화 | BPE, vocab_size=1500 |
| `block_size` | 64 |
| `emb_dim` | 64 |
| `num_heads` | 4 |
| `num_layers` | 3 |
| `batch_size` | 128 |
| optimizer | AdamW, lr=3e-4 |
| 전체 토큰 수 | 999,878 (train 7,030 step/epoch, val 781 step/epoch) |

### 학습 시도 및 중단 이유

- 계획: 최대 15 epoch, val loss가 4 epoch 연속 0.001 이상 개선되지 않으면 자동 조기 종료, 매 epoch 체크포인트(`tinygpt_sherlock_bpe.pt`) 저장
- 자동 이어하기(resume) 기능까지 추가해 3차례 재시도했지만, 매번 컨테이너가 1 epoch(약 80분) 완료 전에 재시작되어 단 한 번도 체크포인트가 저장되지 못함
- 이 환경에서는 80분 이상 걸리는 단일 epoch 자체가 안정적으로 끝나지 않는다고 판단, v2를 포기하고 v1을 최종 결과물로 채택
- `_bpe_train.py`, `bpe_tokenizer.json`, `DataSet.txt`(확장판)는 더 안정적인 환경(GPU/장시간 실행 가능한 서버)에서 재시도할 수 있도록 보존

## 진행 순서

1. ~~데이터셋 결정~~ (완료 — `DataSet.txt`, v2용으로 확장한 8편본은 보존하되 미사용)
2. ~~학습 전 기초 LLM 구조 구현~~ (완료 — `TinyGPT.ipynb`)
3. ~~데이터셋으로 학습 진행~~ (완료 — `tinygpt_sherlock.pt`, v2는 환경 제약으로 중단)
4. ~~키워드 제공 시 출력되는 결과값으로 학습 결과 평가~~ (완료)

## 사용법 — 터미널에서 텍스트 생성

```bash
python3 generate.py "Holmes"
```

**옵션**

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `prompt` (필수) | - | 시작 키워드/문구 |
| `--checkpoint` | `tinygpt_sherlock.pt` | 불러올 체크포인트 경로 |
| `--max-new-tokens` | `300` | 생성할 글자 수 |
| `--temperature` | `1.0` | 낮추면 보수적·반복적, 높이면 다양하지만 비문 위험 ↑ |

**예시**

```bash
python3 generate.py "London" --max-new-tokens 200 --temperature 0.8
```


<img width="1359" height="464" alt="image" src="https://github.com/user-attachments/assets/e5f31b2e-47d2-4a3d-a98f-efbc874ebcdf" />
