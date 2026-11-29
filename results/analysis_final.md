# TETO 최종 정리 (Phase 7) — LLM 감성 표현 학습: 무엇을 했고 무엇을 알았나 (2026-11-25)

> 모든 수치는 `Drive_TETO/Result/`(Colab 실행 결과)와 `results/phase3/` 의 파일에서 나왔다. 세부 분석: `analysis_phase4.md`(Phase 4 + 튜닝), `analysis_phase5_6.md`(층 스윕·프로빙), `analysis_repr.md`(표현 분석), `01_Reddit/analysis_bert_sst2_vs_claude.md`(Phase 3). 그림: `figures/sweep_vs_probe.png`, `figures/repr_gap_vs_probe.png`, `results/phase3/figures/*.png`.

## 0. 한 줄 결론
3진 라벨 공간에서 Qwen2.5-3B 는 BERT 보다 DynaSent 에서 5.6pt 높지만(0.612 vs 0.556), **중간 층에 거는 SupCon(latent representation learning)은 어떤 층·λ·용량에서도 CE 단독을 넘지 못했다.** 표현 분석이 그 이유를 보여준다: CE 는 상위 층(L32~36)만 바꾸고, SupCon 은 자기가 걸린 층만 λ 에 비례해 바꾸며 그 변화는 위로 전달되지 않는다. 학습하지 않은 모델에서 감성이 가장 잘 읽히는 층은 L20~30(최고 L24)이고 마지막 층이 가장 나쁘지만, "SupCon 이 가장 효과적인 층" 은 존재하지 않아 두 층의 일치 가설은 이 설정에서 검증 불가였다 — 대신 **SupCon 의 효과는 '감성이 어디에 있는가' 가 아니라 'readout 과 얼마나 가까운가' 로 결정된다** 는 것이 드러났다.

## 1. 설정 요약
| 항목 | 값 |
|---|---|
| 데이터 | Reddit 300문장(영화 150·상품 150, Playwright HTML → 정규식), SST-5 → SST-3(train 8,544 / valid 1,101 / test 2,210), DynaSent v1.1 r1+r2 test 4,320(mixed 제외) |
| 라벨 공간 | negative / neutral / positive |
| 모델 | bert-base-uncased(전체 FT), Qwen/Qwen2.5-3B(36층, hidden 2048; LoRA r16 attention 또는 전체 FT) |
| 손실 | CE(마지막 층 mean-pool head), SupCon(Khosla, in-batch, τ 0.1, projection MLP→128, 층 L 의 mean-pool), CE+λ·SupCon |
| 평가 | SST-3 test(in-domain), DynaSent macro-F1(분포 밖), neutral recall; seed 42/1/2 |
| 환경 | Colab Pro+ RTX PRO 6000 (96GB); LLM run 2.6분(LoRA) / 4.4분(full FT) |

## 2. Phase 1~3 — Reddit 300문장, Claude 라벨, BERT-SST-2 의 한계
- Claude Fable 5.1 3진 라벨: pos 126 / neu 91 / neg 83, mixed 27, confidence 평균 0.83.
- BERT-base-SST-2(2진): 극성 209문장에서 acc 0.904 / F1 0.902(영화 0.941, 상품 0.870). **neutral 91문장은 모두 강제 극성** 판정이고 그 confidence 평균이 0.923(78% 가 ≥0.9) — 2진 모델은 neutral 을 "모르는 것" 이 아니라 "확신하며 틀린다". 3진으로 환산한 정확도 0.630, 최선의 confidence 임계 규칙도 0.683.
- 극성 반전 20건은 7범주(반어, 양보 but/until, 부정·완서법, 감정≠평가, 어휘 단서 없음, 도메인 다의어, 범위)로 정리(`01_Reddit/analysis_bert_sst2_vs_claude.md`).
- 해석: Phase 3 는 "인코더가 부족하다" 의 직접 근거라기보다 **"neutral 라벨 공간의 부재 + 과신"** 의 근거다. 인코더 비교는 같은 3진 공간의 Phase 4 에서.

## 3. Phase 4 — SST-3 학습 → DynaSent (3 seeds)
| 모델 | SST-3 test F1 | **DynaSent F1** | neutral recall |
|---|---|---|---|
| BERT-base CE | 0.670 ± 0.006 | 0.556 ± 0.011 | 0.51 |
| Qwen2.5-3B CE (LoRA) | 0.720 ± 0.012 | **0.612 ± 0.003** | 0.51 ± 0.11 |
| Qwen2.5-3B CE+SupCon@L18 λ1 (LoRA) | 0.715 ± 0.003 | 0.598 ± 0.024 | 0.44 |
| Qwen2.5-3B SupCon-only@L18 → frozen + head (LoRA) | 0.650 ± 0.010 | 0.456 ± 0.011 (L18 head 0.494) | 0.24 |

- LLM > BERT +5.6pt: 문장 단위로 Qwen 이 맞고 BERT 가 틀린 874 vs 반대 554(순이익 320); BERT 가 놓치는 전형은 오타, 세계 지식, 간접 표현.
- 4모델 모두 틀린 "hard core" 734문장(17%, neutral 320) — DynaSent r1 자체가 RoBERTa 를 틀리게 만든 문장만 모은 적대 세트.
- λ=1 SupCon 은 neutral→positive 로 밀어냄(neutral recall 0.51→0.44); SupCon 손실은 거의 안 내려감(2.46→2.29, 무작위 2.71).

### 3b. SupCon 튜닝 그리드 (유효 배치 64, seed 42; `analysis_phase4.md` §E)
CE LoRA bs64 0.582 대비: λ1 ±0 → λ0.3 +0.8 → λ0.1 +1.7; L36 λ0.3 +2.8; LoRA+MLP +1.9; **full FT CE+SupCon@L18 λ0.3 0.628 (+4.6)**. 그러나 bs64/2 epoch 은 step 이 반 토막 나 대조군이 과소적합(CE bs32 0.613 → bs64 0.582)이었고, 이 +4.6 은 Phase 5 에서 재현되지 않았다. 교훈: 그리드는 같은 step 수의 대조군과, 단일 seed 2pt 는 잡음.

## 4. Phase 5 — SupCon 층 스윕 (full FT, λ0.3, bs32×1, 11층 × 3 seeds)
| | DynaSent F1 |
|---|---|
| CE only (control, 3 seeds) | **0.615 ± 0.005** |
| CE+SupCon, 최고 층 (L32, L4) | 0.614 |
| CE+SupCon, 최저 층 (L18, L20, L36) | 0.599 |

같은 seed 끼리 짝지은 Δ 는 11개 층 모두 ≤0(−0.001~−0.017). 층 간 차이(1.5pt)는 seed 표준편차(0.006~0.023) 안. SST-3 도 동일(0.715~0.729 vs 0.724). SupCon 을 더하면 neutral recall 의 seed 분산이 0.06 → 0.13~0.23 으로 커진다. **어떤 층도 유의하게 좋지 않으므로 "SupCon 이 가장 효과적인 층" 을 정의할 수 없다.**

## 5. Phase 6 — frozen Qwen2.5-3B 층별 선형 프로브 (L2 로지스틱 회귀, 결정적)
| 풀링 | DynaSent best | band(≥ best−0.05) | SST-3 best | L36 |
|---|---|---|---|---|
| mean | **L24 0.547** | L20~30 | L21 0.666 | 0.481 |
| last token | L29 0.554 | L17~36 | L25 0.684 | 0.527 |

감성은 중후반 층(깊이 55~80%)에서 가장 선형적으로 읽히고 마지막 층이 가장 나쁘다(동기 논문과 같은 방향; 3진·mean 풀링이라 논문의 L13 보다 뒤). Spearman(프로브 곡선, 스윕 곡선) = −0.05(mean) / 0.18(last): **정렬 없음**. 단, 이는 가설 기각이 아니라 전제(SupCon 의 층 효과 존재) 불성립이다. (처음 쓴 Adam 프로브는 head seed 만 바꿔도 ±0.05~0.09 흔들려 결정적 프로브로 교체했다 — 프로브는 convex·결정적으로.)

## 6. 표현 분석 — 체크포인트가 latent space 를 어떻게 바꿨나 (LoRA 17개, L18/24/32/36)
중심화 코사인 gap(같은 감성 안 − 다른 감성 간 평균 코사인, SST-3 test):

| | L18 | L24 | L32 | L36 |
|---|---|---|---|---|
| base | 0.003 | 0.004 | 0.025 | 0.022 |
| CE | 0.004 | 0.012 | 0.127 | **0.198** |
| CE+SupCon@L18 λ1 | 0.021 | 0.020 | 0.144 | 0.212 |
| SupCon-only@L18 | **0.045** | 0.019 | 0.046 | 0.045 |
| SupCon-only@L36 | 0.004 | 0.009 | 0.160 | **0.225** |

1. CE 는 L32~36 만 바꾼다(L18 은 base 와 같다). 그 분리는 in-domain 전용(DynaSent gap 은 1/4.5).
2. SupCon@L18 은 L18 을 λ 에 비례해 바꾸고(0.005/0.007/0.014/0.023/0.045) **위로 전달되지 않는다**: CE+SupCon 의 L32/36 = CE. → CE+SupCon ≈ CE 의 기하학적 이유.
3. SupCon 을 readout 층(L36)에 걸면 CE 급으로 분리한다(0.225). 대비 손실이 약한 것이 아니라 **적용 층과 readout 의 거리** 가 문제.
4. neutral 은 뭉치지 않는다(클래스 내 코사인 0.012 vs 극성 0.13~0.14)이고 negative 쪽으로 끌린다(중심 코사인 0.42→0.63). 실루엣 ≤0.02: 어떤 모델도 클러스터를 만들지 않고 선형 방향만 만든다.
5. 결정적 프로브: SupCon@L18 은 L18 의 in-domain 판독성을 +2.2pt 올리지만 L36 은 CE 와 같다; 파인튜닝은 OOD 선형 판독성의 최대값(base L24 0.547)을 올리지 못한다; 모델 자체 head(0.61)와 새 프로브(0.53)의 8pt 간격은 co-adaptation 에서 온다.

## 7. 종합 해석
- **왜 3진 LLM 이 BERT 보다 나은가**: 같은 라벨 공간에서도 +5.6pt, 특히 세계 지식·오타·간접 표현. 그러나 neutral 은 LLM 에게도 가장 어렵고(hard core 의 44%), 기하적으로 끝까지 뭉치지 않는다.
- **왜 중간 층 SupCon 이 안 먹히는가**: (i) CE 가 상위 층에 독립적으로 분리를 만들고, (ii) SupCon 이 중간 층에 만든 방향은 그 위 18개 블록이 증폭하지 않으며, (iii) DynaSent 의 오류는 표현 기하가 아니라 라벨 경계·세계 지식 문제라 "같은 감성끼리 모으기" 가 닿지 않는다. 이 세 가지는 각각 Phase 5(성능), 표현 분석(기하), Phase 4 §C(오류 분석)에서 나왔다.
- **원래 가설("감성이 가장 잘 표현된 층 = SupCon 이 가장 효과적인 층")에 대한 답**: 전자는 있다(L20~30). 후자는 이 아키텍처(마지막 층 CE head + 중간 층 SupCon)에서는 존재하지 않는다. SupCon 의 층 효과를 보려면 readout 을 SupCon 층 위에 두거나(SupCon-only + 해당 층 head: L36 에서 CE 급 분리 확인) readout 거리를 설계 변수로 삼아야 한다.
- **방법론 교훈**: 보조 손실의 층 효과는 주손실이 지배하지 않는 설계로 재야 한다; 그리드는 같은 step 수의 대조군과 비교; 단일 seed 2pt 는 잡음; 프로브는 결정적으로.

## 8. 한계
모델 1개(Qwen2.5-3B)·학습 세트 1개(SST-3)·seed 3개; SupCon 은 single-view in-batch(증강 없음), 2 epoch; 튜닝 그리드는 단일 seed; 프로브는 in-domain 데이터로 맞추므로 OOD 판독성을 과소평가; DynaSent 는 적대 세트라 절대 수치가 낮음; Claude 라벨은 사람 검증 전; full FT 체크포인트는 저장하지 않아 표현 분석은 LoRA 체크포인트로만.

## 9. 남은 선택지 (사용자 결정)
A. SupCon-only 층 스윕 + 해당 층 head(readout 거리 0) — "층 L 의 표현이 얼마나 분리되는가" 를 프로브 곡선과 같은 단위로 비교(11층 × 3 seeds ≈ 2.2h).
B. readout 거리 실험: L24 에서 모델을 자르고 head 를 두는 CE / CE+SupCon@L24 (frozen 최적 층을 readout 으로).
C. two-view SupCon(dropout 2회) 로 양성 쌍 증가.
D. 결과 정리 종료(이 문서 + 그림 3장) → 논문 작성(`Paper/`, 사용자).

## 10. 산출물
| 종류 | 경로 |
|---|---|
| 데이터 | `01_Reddit/data/raw/reddit_sentences.jsonl`, `01_Reddit/data/labeled/reddit_claude_labels.jsonl`, Colab `Data/sst3/`, `Data/dynasent/` |
| 학습·평가 코드 | `Drive_TETO/Train/{train_bert,train_llm,probe_layers,repr_analysis,test_plumbing}.py`, 노트북 `run_all / run_supcon_tuning / run_sweep / run_repr_analysis.ipynb` |
| 결과 | `Drive_TETO/Result/summary.csv`(58 run), `Result/<run>/{metrics.json,history.csv,predictions_dynasent.csv}`, `Result/probe_*/`, `Result/repr_analysis/`, `results/phase3/*.json` |
| 분석 | `Result/analysis_phase4.md`, `analysis_phase5_6.md`, `analysis_repr.md`, `01_Reddit/analysis_bert_sst2_vs_claude.md`, 이 문서 |
| 그림 | `Result/figures/sweep_vs_probe.png`, `Result/figures/repr_gap_vs_probe.png`, `results/phase3/figures/{bert_vs_claude_overview,confusion_heatmap,confidence_by_claude_label,domain_accuracy,threshold_sweep}.png` |
| 집계 스크립트 | `Drive_TETO/{analyze_results,analyze_sweep,analyze_repr,plot_sweep_vs_probe,plot_repr}.py` |
