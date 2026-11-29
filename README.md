# NO CAP — 프로젝트 코드 (제출용)

> **NO CAP: No Observable Classification Advantage from Pairwise Sentiment Alignment**
> Decoder LLM(Qwen2.5-3B)의 중간층에 Supervised Contrastive(SupCon) 손실을 걸어 감성 표현을 정렬하면 3진 감성 분류(SST-3 → DynaSent)가 좋아지는가, 그리고 "감성이 가장 잘 읽히는 층"과 "SupCon이 가장 잘 먹히는 층"이 일치하는가를 검증한 프로젝트.

노트북은 **설명 + 실행 명령 + 핵심 함수 표시**로 얇게 두고, 로직은 전부 `src/` 의 .py 에 있다. 노트북 01~04·08 은 로컬(CPU), 05~07 은 Colab(GPU) 에서 실행한다. 셀 출력은 비워 두었다.

## 목차

| # | 노트북 | 단계 | 어디서 | 스크립트 (`src/`) | 산출물 |
|---|---|---|---|---|---|
| 01 | `01_reddit_collection.ipynb` | Reddit 감성 문장 300개 수집 (Playwright headful 브라우저 → HTML 저장 → 정규식 추출) | 로컬 | `reddit/fetch_reddit_html.py`, `reddit/extract_reddit_sentences.py` | `data/reddit/raw_html/`, `data/reddit/raw/reddit_sentences.jsonl` |
| 02 | `02_claude_labeling.ipynb` | Claude Fable 5.1 로 3진 라벨링 (+ confidence·mixed·근거), 사람 전수 검증 | 로컬 | `reddit/label_claude.py` | `results/reddit/reddit_claude_labels.jsonl` |
| 03 | `03_bert_sst2_vs_claude.ipynb` | 공개 BERT-base-SST-2(2진) vs 라벨 비교 — 극성 209문장 중 20문장 반전 (동기) | 로컬 | `reddit/eval_bert_sst2.py`, `reddit/plot_bert_vs_claude.py` | `results/phase3/` |
| 04 | `04_datasets_sst3_dynasent.ipynb` | SST-5 → SST-3, DynaSent v1.1 (mixed 제외) | 로컬/Colab | `data/make_sst3.py`, `data/make_dynasent.py` | `data/sst3/`, `data/dynasent/` |
| 05 | `05_train_ce_supcon.ipynb` | E1 주 비교 (BERT CE / Qwen CE / SupCon@L18 / CE+SupCon@L18, 3 seeds) + E2 튜닝 그리드 | **Colab** | `train/train_bert.py`, `train/train_llm.py`, `train/common.py` | `results/<run>/`, `results/summary.csv` |
| 06 | `06_layer_sweep_probing.ipynb` | E3 SupCon 층 스윕 (11층 × 3 seeds, full FT, λ=0.3) + E4 frozen 층별 probing | **Colab** | `train/train_llm.py`, `train/probe_layers.py` | `results/summary.csv`, `results/probe_*/` |
| 07 | `07_representation_analysis.ipynb` | E5 표현 기하 분석 (centred cosine gap, 실루엣, 층별 probe) — 기존 체크포인트 | **Colab** | `train/repr_analysis.py` | `results/repr_analysis/` |
| 08 | `08_results_analysis.ipynb` | 결과 집계 · seed-paired Δ · 표 · 그림 · 논문 수치 생성 | 로컬 | `analysis/*.py` | `results/summary_by_model.csv`, `sweep_*.csv`, `figures/`, `generated/numbers.json` |

## 폴더

```
Project_code/
├── 01_… ~ 08_….ipynb        # 위 표
├── src/
│   ├── reddit/              # Phase 1~3: 수집·추출·라벨링·BERT 비교·그림
│   ├── data/                # Phase 4: SST-3, DynaSent 생성
│   ├── train/               # Phase 4~6: 학습(CE/SupCon/CE+SupCon), 층 스윕, frozen probing, 표현 분석, test_plumbing
│   └── analysis/            # Phase 7: 집계·그림·논문 수치
├── configs/reddit_fetch.json
├── data/                    # 생성 데이터 (01, 04 가 만든다). reddit/raw/ 의 추출 결과만 포함
├── results/                 # 실험 결과 (Colab 에서 내려받은 것): summary.csv, <run>/{metrics.json, history.csv}, probe_*/, repr_analysis/, phase3/, reddit/, figures/
├── requirements.txt         # 로컬
└── requirements-colab.txt   # Colab
```

모든 스크립트는 프로젝트 루트를 자기 위치(`src/<stage>/x.py` → 두 단계 위)에서 찾으므로, 이 폴더를 그대로 Google Drive `MyDrive/Project_code` 에 올려도 경로를 바꿀 필요가 없다.

## 실행

```bash
# 로컬
pip install -r requirements.txt
python -m playwright install chromium          # 01 재수집 시에만
jupyter lab                                     # Project_code/ 에서 열기
```

Colab: 폴더를 Drive 에 올린 뒤 05 → 06 → 07 노트북의 첫 셀(`drive.mount` + `pip install -r requirements-colab.txt`)부터 순서대로 실행한다. 각 run 은 `results/<run>/metrics.json` 이 있으면 건너뛴다(`--force` 로 재실행, `--quick` 으로 소형 점검, `--resume` 으로 끊긴 LoRA run 재개). `results/` 를 로컬로 복사하면 08 로 분석한다.

스크립트나 노트북 명령을 고쳤으면 Colab 에 올리기 전에 모델 없이 전 경로를 검사한다:

```bash
python src/train/test_plumbing.py      # 모든 노트북의 !python src/train/… 명령을 가짜 encoder 로 실행 (CPU, 수 초)
```

## 포함하지 않은 것

- Reddit 원본 HTML(118MB), 모델 가중치·LoRA 어댑터·체크포인트, run 별 `predictions_dynasent.csv`(합본 `results/dynasent_predictions_merged.csv` 는 포함).
- 비밀정보: Claude 라벨링은 로그인된 Claude Code CLI(`claude -p`)를 쓴다. SDK 백엔드를 쓰려면 `.env` 에 `ANTHROPIC_API_KEY` 를 둔다(커밋 금지).

## 주요 결과 (`results/generated/numbers.json`, 3 seeds 평균 ± sd, DynaSent macro-F1)

| 모델 | DynaSent F1 |
|---|---|
| BERT-base CE | 0.556 ± 0.011 |
| Qwen2.5-3B CE (LoRA) | 0.612 ± 0.003 |
| Qwen2.5-3B CE + SupCon@L18 (λ=1) | 0.598 ± 0.024 |
| Qwen2.5-3B SupCon-only@L18 | 0.456 ± 0.011 |

층 스윕(11층 × 3 seeds, full FT, λ=0.3): 어느 층도 CE 대조군 0.615 ± 0.005 을 넘지 못함(seed-paired Δ −1.7 ~ −0.1pt). Frozen probe 는 L24 에서 최고(0.547), 마지막 층이 가장 낮음(0.481). 표현 분석: CE 는 L32–36 만, SupCon 은 자기 층만 바꾸고 위로 전달되지 않음.
