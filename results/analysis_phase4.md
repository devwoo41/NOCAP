# Phase 4 결과 분석 — SST-3 훈련 → DynaSent 벤치마크 (1차, 2026-11-24)

설정: SST-3 train 8,544 / valid 1,101 / test 2,210. DynaSent r1 test 3,600 + r2 test 720 (mixed 제외). BERT-base 전체 파인튜닝(3 epoch). Qwen2.5-3B 는 LoRA r=16(attention q/k/v/o), bf16, 2 epoch, batch 16×accum 2 = **유효 배치 32**... 정확히는 bs 16 × grad_accum 2 (SupCon 은 micro-batch 16 안에서만 계산됨). SupCon 층 18/36, τ=0.1, λ=1.0. supcon-only 는 훈련 후 인코더 고정 + 마지막 층 선형 head(CE). 3 seeds (42, 1, 2). GPU: RTX PRO 6000 Blackwell 96GB, LLM run 당 2~3분.

## 결과 (seed 3개 평균 ± 표준편차)
| model | n seeds | SST-3 test F1 | DynaSent all F1 | DynaSent r1 F1 | DynaSent r2 F1 | neutral recall (DynaSent) |
|---|---|---|---|---|---|---|
| Qwen2.5-3B CE (LoRA) | 3 | 0.720 ± 0.012 | **0.612 ± 0.003** | 0.620 ± 0.004 | 0.573 ± 0.034 | 0.509 ± 0.109 |
| Qwen2.5-3B CE+SupCon L18 (LoRA) | 3 | 0.715 ± 0.003 | **0.598 ± 0.024** | 0.601 ± 0.025 | 0.578 ± 0.028 | 0.439 ± 0.090 |
| BERT-base CE | 3 | 0.670 ± 0.006 | **0.556 ± 0.011** | 0.560 ± 0.012 | 0.525 ± 0.007 | 0.508 ± 0.030 |
| Qwen2.5-3B SupCon L18 → frozen + head(마지막 층) | 3 | 0.650 ± 0.010 | **0.456 ± 0.011** | 0.459 ± 0.010 | 0.441 ± 0.025 | 0.239 ± 0.060 |

원자료: `summary.csv`, 집계: `summary_by_model.csv` (`analyze_results.py`).

## 관찰
1. **LLM CE 가 BERT 를 확실히 이긴다.** DynaSent F1 +5.6pt (0.612 vs 0.556), SST-3 test +5pt. 분산도 작다(0.003). 같은 3진 라벨 공간에서의 공정 비교이므로, Phase 3 에서 못 했던 "인코더 차이" 주장을 여기서 할 수 있다.
2. **SupCon 은 이 설정에서는 도움이 안 됐다.** CE+SupCon 은 CE 보다 DynaSent −1.4pt(분산 0.024 안이라 유의하지 않음), neutral recall 은 −7pt. SupCon-only(마지막 층 head)는 0.456 으로 BERT 보다도 낮고 neutral recall 이 0.24 로 무너진다.
3. **SupCon 손실이 거의 안 내려갔다.** 2.46 → 2.29 (micro-batch 16 에서 무작위 ≈ ln 15 = 2.71, 완벽 군집 ≈ ln(양성 수≈5) ≈ 1.6). 학습 신호가 약하거나 모델이 18층 기하를 바꿀 용량이 부족했다는 뜻.
4. **CE+SupCon 에서 손실 균형이 깨져 있다.** 총 손실 ≈ 3.2 중 CE ≈ 0.7, SupCon ≈ 2.5 → λ=1 에서 SupCon 항이 지배. 그런데도 SupCon 자체는 안 내려갔으니 gradient 가 CE 를 방해만 했을 가능성.
5. **neutral 이 가장 불안정한 클래스.** CE 의 neutral recall 이 seed 에 따라 0.42~0.63. Phase 3 의 "neutral 이 문제" 서사와 일치하며, 모델 비교는 macro-F1 과 neutral recall 을 같이 봐야 한다.
6. SupCon-only 의 공정한 평가는 **SupCon 을 건 18층 위의 head** 다(마지막 층은 SupCon 이 직접 건드리지 않음). 이 수치는 각 run 의 `metrics.json["head_on_supcon_layer"]` 에 있으나 아직 로컬로 복사되지 않았다 → 회수 필요.

## 원인 후보와 다음 실험 (`run_supcon_tuning.ipynb`, run 당 3분)
| 후보 | 근거 | 실험 |
|---|---|---|
| 배치가 작다 (micro-batch 16, 양성 ≈5) | 대조 학습은 배치 크기에 민감 | A: bs 32×2 로 SupCon 계산 배치 32 (CE 대조군 포함) |
| λ 과대 | 손실 3.2 중 SupCon 2.5 | B: λ ∈ {0.1, 0.3} |
| 층 18 이 아니라 설정 자체가 문제일 수 있음 | 표준 SupCon+CE(마지막 층)는 CE 이상이어야 정상 | C: L36 sanity check |
| LoRA(attention, r16) 용량 부족 | 18층 표현을 재편하려면 MLP 도 필요할 수 있음 | D: `--lora_mlp`, `--no_lora`(전체 FT, 96GB 가능) |

이 그리드에서 CE 와 같거나 나은 SupCon 설정을 찾은 뒤에 Phase 5(층 스윕)를 돌려야 스윕이 의미가 있다. 못 찾으면 "SupCon 이 이 과제에서 일반화를 돕지 않는다" 자체가 결과가 되며, Phase 6 프로빙과의 정렬 분석은 "층별 분리 가능성 vs SupCon 효과 없음" 으로 서술한다.

## 추가 분석 (run 폴더 회수 후, 2026-11-24)
원자료: 각 run 의 `metrics.json`, `predictions_dynasent.csv`; 병합본 `dynasent_predictions_merged.csv`(모델별 seed 다수결 예측).

### A. SupCon-only 의 공정한 점수 = SupCon 을 건 18층 위의 head
| seed | head on L36 (summary 값) | **head on L18** | L18 neutral recall |
|---|---|---|---|
| 42 | DynaSent F1 0.464 | **0.533** | 0.52 |
| 1 | 0.460 | **0.513** | 0.76 |
| 2 | 0.443 | **0.435** | 0.25 |
| 평균 | 0.456 | **0.494** | 0.51 |

18층 head 가 36층 head 보다 평균 +3.8pt 높다. SupCon 이 18층의 기하는 조금 바꿨지만, 그 변화가 마지막 층까지 전파되지 않았고(LoRA attention-only), 절대 수준도 BERT(0.556)·CE(0.612)에 못 미친다. seed 간 neutral recall 이 0.25~0.76 으로 요동치는 것은 SupCon 이 neutral 군집을 안정적으로 만들지 못했다는 뜻이다.

### B. 혼동 행렬 (DynaSent, 3 seeds 합산, 행 = gold, 행 백분율)
| 모델 | neg → (neg/neu/pos) | neu → (neg/neu/pos) | pos → (neg/neu/pos) |
|---|---|---|---|
| BERT CE | 64 / 22 / 14 | 33 / **51** / 16 | 23 / 25 / 52 |
| Qwen CE | 69 / 23 / 8 | 27 / **51** / 22 | 14 / 22 / 64 |
| Qwen CE+SupCon L18 | 65 / 22 / 13 | 23 / **44** / 33 | 12 / 16 / 72 |
| Qwen SupCon L18 (L36 head) | 55 / 19 / 26 | 34 / **24** / 42 | 24 / 13 / 64 |

- CE+SupCon 은 positive recall 을 64→72% 로 올리는 대신 neutral 의 1/3 을 positive 로 보낸다(22→33%). λ=1 SupCon 이 neutral 과 positive 경계를 positive 쪽으로 밀었다.
- SupCon-only 는 neutral 을 거의 포기한다(24%). 대조 학습이 neutral 을 "양극 사이의 모호한 영역" 으로 두어 군집을 만들지 못한 것으로 보인다.
- 모든 모델에서 neutral 이 가장 낮은 행이고, 오류는 neg↔neu 혼동(27~34%)이 가장 많다.

### C. 문장 단위 비교 (모델별 seed 다수결, DynaSent 4,320문장)
- 다수결 정확도: Qwen CE 0.633 > CE+SupCon 0.611 > BERT 0.559 > SupCon-only 0.477.
- Qwen CE 가 맞고 BERT 가 틀린 문장 874 vs 반대 554 → 순이익 320문장(7.4%p). BERT 가 놓치는 전형: 오타·구어("The gnocchi was simply suburb"), 가격 비교처럼 세계 지식이 필요한 긍정, "I wish it did because that is what this store deserves" 같은 간접 표현.
- CE vs CE+SupCon: 344 vs 250 으로 CE 우위. 바뀐 문장은 대부분 neutral→positive 방향.
- 네 모델이 모두 틀린 "hard core" 734문장(17%): neutral 320 / positive 241 / negative 173. 예: "Cheap drinks."(gold positive, 모델 negative — "cheap" 다의성, Phase 3 범주 6과 동일), "And taste very blend."(오타 bland), "ahhh the hype."(맥락 의존). DynaSent r1 자체가 RoBERTa 를 틀리게 만든 문장만 모은 적대적 세트라는 점을 감안해야 한다.

### D. 결론 (1차)
1. 3진 라벨 공간에서 LLM(Qwen2.5-3B, LoRA)은 BERT 보다 일관되게 낫다(+5.6pt, 문장 단위 순이익 320).
2. 현재 설정의 SupCon 은 generalization 을 돕지 않으며, 그 원인은 학습 신호 부족(손실 미감소, 작은 배치)과 손실 균형(λ=1)으로 좁혀진다. 18층 head 가 36층 head 보다 나은 것은 SupCon 이 "무언가는 했다" 는 증거이므로, 튜닝 그리드(배치·λ·층·용량)로 설정을 고친 뒤 스윕으로 넘어간다.
3. neutral 처리 능력이 모델 간 차이와 seed 분산의 핵심이다. 이후 모든 표에 neutral recall 을 병기한다.

## E. SupCon 튜닝 그리드 결과 (`run_supcon_tuning.ipynb`, 유효 배치 64, seed 42, 2026-11-24)

`summary.csv` 기준(`python Drive_TETO/analyze_results.py` 의 tuning grid 표). 모든 run 은 `--bs 32 --grad_accum 2`(SupCon 양성 쌍은 micro-batch 32 안에서), 2 epoch, seed 42 하나. DynaSent all macro-F1 이 주 지표.

| run | SST-3 test F1 | DynaSent F1 | Δ vs CE LoRA bs64 | neutral recall | SupCon 층 head DynaSent F1 |
|---|---|---|---|---|---|
| CE LoRA bs64 (대조군) | 0.7020 | 0.5817 | — | 0.551 | — |
| CE+SupCon L18 λ1 LoRA | 0.6957 | 0.5814 | −0.000 | 0.384 | — |
| CE+SupCon L18 λ0.3 LoRA | 0.7037 | 0.5899 | +0.008 | 0.566 | — |
| CE+SupCon L18 λ0.1 LoRA | 0.7179 | 0.5986 | +0.017 | 0.544 | — |
| CE+SupCon **L36** λ0.3 LoRA | 0.7246 | 0.6099 | +0.028 | 0.606 | — |
| CE+SupCon L18 λ0.3 LoRA+MLP | 0.7191 | 0.6011 | +0.019 | 0.565 | — |
| CE **full FT** bs64 | (0.7243) | (0.5947) | (+0.013) | ? | — |
| CE+SupCon L18 λ0.3 **full FT** | 0.7105 | **0.6280** | **+0.046** | 0.622 | — |
| SupCon-only L18 LoRA (head L36 / L18) | 0.6453 / 0.6924 | 0.5023 / 0.4888 | −0.079 | 0.368 | 0.4888 |
| SupCon-only L36 LoRA | 0.6822 | 0.5284 | −0.053 | 0.403 | (= L36) |
| SupCon-only L18 full FT (head L36 / L18) | 0.6657 / 0.7073 | 0.5148 / 0.5265 | −0.067 | 0.437 | 0.5265 |

괄호의 CE full FT 값은 Colab 화면 출력(`RESULT ... sst3_test f1=0.7243 dynasent_all f1=0.5947 (r1 0.5931, r2 0.6024)`)에서 옮긴 **잠정치**다. 이 run 의 `metrics.json` 은 Drive 에 있지만 summary.csv 행은 VM 디스크 포화 때 유실됐다 — run 폴더를 가져오면 `analyze_results.py` 가 자동으로 행을 복원한다.

### 관찰
1. **배치 64 는 그 자체로 손해였다.** 2 epoch 고정이라 optimizer step 이 534→267 로 반 토막 나면서 CE 대조군이 0.6126(bs32, seed 42) → 0.5817 로 3pt 떨어졌다(SST-3 도 0.731→0.702, 과소적합). 따라서 이 그리드의 절대값은 1차 결과와 직접 비교하면 안 되고, **같은 bs64 안에서 CE 대조군(0.5817) 대비 Δ** 로 읽어야 한다. 최종 설정에서는 step 수를 되돌려야 한다(`--bs 32 --grad_accum 1`: micro-batch 32 로 양성 쌍은 유지하면서 534 step, 또는 bs64 + 4 epoch).
2. **λ 는 작을수록 좋다, 단 효과는 seed 잡음 안.** λ 1 → 0.3 → 0.1 이 Δ −0.0 → +0.8 → +1.7pt 로 단조. λ=1 은 neutral recall 을 0.38 로 떨어뜨리는 1차의 부작용(neutral→positive)을 그대로 재현했고, λ ≤ 0.3 에서 사라진다. 1차에서 CE+SupCon 의 seed 표준편차가 0.024 였으므로 2pt 이내 차이는 seed 3개 없이는 결론 불가.
3. **마지막 층(L36) 이 중간 층(L18) 보다 낫다 — sanity check 통과, 그러나 가설에는 역풍.** 표준 SupCon+CE(L36, λ0.3)가 CE 대비 +2.8pt 로 LoRA 설정 중 최고였고, SupCon-only 도 L36(0.528) > L18(0.502). LoRA 용량에서는 "SupCon 이 가장 효과적인 층" 이 중간이 아니라 끝 쪽일 가능성이 크다. Phase 5 스윕은 후반 층(24~36)을 반드시 촘촘히 포함해야 하며, "중간 층이 최적" 이라는 사전 가정은 버린다.
4. **용량이 가장 큰 변수.** 같은 L18·λ0.3 에서 attention-only LoRA +0.8 → LoRA+MLP +1.9 → full FT **+4.6pt**(0.6280). full FT CE+SupCon 은 1차 CE LoRA bs32 3-seed 평균(0.612)과 그 best seed(0.6146)도 넘는 **프로젝트 최고값**이며, 잠정 CE full(0.5947) 대비로도 +3.3pt 다. 흥미롭게도 SST-3(in-domain) F1 은 0.7105 로 LoRA 들(0.72~0.73) 보다 낮다 → SupCon 의 이득이 in-domain 적합이 아니라 **분포 밖(DynaSent) 강건성** 에서 나온다는 해석과 맞는다. neutral recall 0.62 는 전체 최고.
5. **SupCon-only 는 여전히 분류기로는 부족.** 0.50~0.53 으로 CE 계열(0.58~0.63)보다 5~8pt 낮다. micro-batch 32 에서 SupCon 손실의 무작위 기준선은 ln(31)≈3.43 인데 L36 LoRA 3.18→3.02, L18 full FT 3.18→2.89 로 full FT 가 표현을 더 많이 바꾸지만 바닥(≈1.6)과는 멀다. LoRA 에서는 L18 head 가 SST-3 는 더 잘 맞추고(0.692 vs 0.645) DynaSent 는 더 못 맞춰(0.489 vs 0.502) SST-3 기하에 과적합, full FT 에서는 L18 head 가 둘 다 낫다(0.707/0.527). 이 프로젝트에서 SupCon 은 CE 의 **보조 정규화** 로 자리 잡는다.
6. 비용: LoRA run 1.3~2.6분, full FT 3.2~3.6분(96GB GPU). full FT 로 층 10개 × seed 3 = 약 1.8시간이면 스윕이 가능하다.

### Phase 5 스윕을 위한 설정 제안 (사용자 결정 필요)
- 손실: `ce_supcon`, λ = 0.3 (0.1 도 후보; 층 효과가 보이려면 대비 신호가 어느 정도 있어야 해 0.3 을 1순위).
- 배치: `--bs 32 --grad_accum 1` (micro 32, 534 step, 2 epoch) — bs64 과소적합 회피.
- 적응 방식: **full FT**(효과가 가장 크고 run 당 3.6분) 를 1순위, LoRA+MLP 를 2순위. 대조군 CE 도 같은 방식으로 3 seeds.
- 층: {4, 8, 12, 14, 16, 18, 20, 24, 28, 32, 36} (동기 논문의 3B L13 부근을 촘촘히 + 후반 층).
- seed 3개(42, 1, 2). 단일 seed 차이 2pt 는 잡음이다.
