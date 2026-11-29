# BERT-base-SST-2 vs Claude Fable 5.1 labels (n=300)

- model: `textattack/bert-base-uncased-SST-2` | generated: 2026-11-23T06:13 | json: `results/phase3/bert_sst2_vs_claude_20261123-0613.json`
- Claude label distribution: {'positive': 126, 'neutral': 91, 'negative': 83} (mixed flagged: 27)
- BERT prediction distribution (all): {'positive': 151, 'negative': 149}

## Positive/negative subset (Claude != neutral)

| n | accuracy | macro-F1 | mean BERT conf |
|---|---|---|---|
| 209 | 0.904 | 0.902 | 0.966 |

Confusion (rows=Claude neg/pos, cols=BERT neg/pos): [[77, 6], [14, 112]]

## Neutral subset (Claude = neutral) - BERT is forced to pick a polarity

| n | BERT pred dist | mean conf | conf>=0.9 | conf>=0.99 |
|---|---|---|---|---|
| 91 | {'positive': 33, 'negative': 58} | 0.923 | 78.02% | 41.76% |

## 3-class view

- BERT 3-class accuracy with no neutral option: **0.630** (ceiling = 1 - neutral share = 0.697)
- Best confidence-threshold rule (conf < thr -> neutral): thr=0.98 acc3=0.683 macroF1=0.664

## Most confident disagreements (BERT conf desc)

| BERT conf | BERT | Claude | sentence | Claude rationale |
|---|---|---|---|---|
| 0.999 | positive | neutral | I was so excited for it too, I thought the trailers were great. | Praises trailers but 'was so excited' implies later disappointment; polarity balanced. |
| 0.999 | positive | neutral | He receives prophecies, gets this extraordinary journey, and ultimately has a relatively happy ending, while his men don’t. | Plot summary without evaluative attitude. |
| 0.999 | positive | neutral | I mean, I dont mind CG, just make a good movie. | Expresses a preference/demand, not a clear evaluation of a specific target; mildly implicit complaint. |
| 0.999 | positive | neutral | I also introduced my teenage daughters to your work through X-Men and Split. | Factual statement about introducing daughters to films; implicit fondness not explicit. |
| 0.999 | negative | neutral | When people are discussing bad films/bad scenes, it's often said that X scene or film was acted by the actor as well as they could, but the writing was just atrocious and dragged it down. | Generic description of how people discuss bad films; no evaluation of a specific target. |
| 0.999 | negative | neutral | What do you mean regular ear plugs are worthless? | Question challenging someone else's claim; no clear own evaluation. |
| 0.999 | positive | neutral | Ethan Hawke is the protagonist though and I don't consider him a bad person in that role. | Mild defense of a character; mostly descriptive opinion, no strong polarity. |
| 0.999 | positive | neutral | Happy Death Day, Werewolves Within, Companion! | Just a list of movie titles; no explicit evaluation. |
| 0.999 | negative | positive | They could've CGI'ed all of it and instead went old school for the love of the game. | Admiring the choice of practical effects 'for the love of the game'. |
| 0.998 | positive | neutral | For example, Andrei Tarkovsky actually enjoyed the first Terminator movie! | Factual report of another person's enjoyment; speaker's own stance unclear. |
| 0.998 | negative | neutral | Are we pretending that CGI is easy? | Rhetorical question defending CGI difficulty; no clear sentiment target. |
| 0.998 | negative | neutral | The boring answer is that Samsung faces pressure from both Chinese brands (which often undercut its pricing) and Apple (where a big iPhone refresh spurred sales). | Factual market analysis of Samsung's competitive pressures, no evaluative stance. |
| 0.998 | negative | neutral | He doesn't want to give credit for the horse, or am I misrembering it? | Factual question about a plot detail; no clear sentiment. |
| 0.997 | positive | neutral | I think this kind of character really works best in a series/long form, with time to “get to know” them more deeply. | Analytical opinion about format suitability; no clear evaluative polarity toward a specific target. |
| 0.997 | negative | neutral | Films/scenes with great writing let down by bad acting? | Question soliciting examples; no evaluation of a specific target. |
| 0.997 | negative | neutral | The question is whether he’s worse , or rather whether his men are truly as bad as he is. | Poses a question about characters; no evaluative stance expressed. |
| 0.997 | positive | neutral | I don’t want to click the article , but is this a great option for someone like me. | Question seeking information; no evaluation given, only mild reluctance to click. |
| 0.996 | negative | neutral | look for clock radios. you don't care about the radio functions but any decent clock radio separates out weekends from weekdays. | Practical recommendation with factual feature description; no evaluative sentiment. |
| 0.996 | negative | neutral | They can't decide if I'm male or female I guess. | Mild observation about inconsistent treatment; no clear evaluative polarity expressed. |
| 0.996 | positive | negative | The dynamic island, glowing apple logo and upgraded screen are amazing and super cool upgrades but not for a THOUSAND euro more than the regular MacBook Pro. | Praises upgrades strongly, but concluding verdict rejects the price; 'but' clause dominates toward negative value judgment. |
| 0.996 | negative | neutral | If they already have a framework agreement, best milk it for what it's worth because demand for high end smartphones is at some point going to go down with price increases. | Business strategy speculation; no clear evaluative attitude expressed. |
| 0.996 | positive | neutral | So I bought this and I now understand one thing so clearly. | Setup statement; no evaluation expressed, polarity unclear. |
| 0.996 | negative | neutral | The root cause is the hinge . | Factual diagnosis of a problem's cause; no explicit evaluative attitude. |
| 0.996 | negative | neutral | Potential Windows killer what happens when they release desktop PCs and all in ones? | Speculative question about future products; no clear evaluation expressed. |
| 0.996 | negative | neutral | Even wanted Vision Pro to be cheap & wanted to fast track a affordable, more portable Vision headset. | Describes someone's wishes/plans for a product; no clear evaluation expressed. |

## Interpretation

**요약: BERT-base-SST-2 는 극성이 분명한 문장은 잘 맞히지만(90.4%), Reddit 실데이터의 30% 를 차지하는 neutral 문장에 대해 '없는 극성'을 높은 확신으로 지어낸다. 실패의 본질은 극성 혼동이 아니라 (1) neutral 클래스의 부재와 (2) 그 부재를 confidence 로도 감지할 수 없는 과신(miscalibration)이다.**

1. **극성 문장(n=209)에서는 유능하다.** Claude 라벨 기준 정확도 0.904, macro-F1 0.902, 혼동행렬 [[77, 6], [14, 112]]. 오류는 pos→neg(14) 가 neg→pos(6) 보다 많다. 영화 도메인 0.941 vs 상품 도메인 0.870 으로, SST-2(영화 리뷰) 와의 도메인 차이가 상품 문장에서 드러난다.
2. **neutral 문장(n=91, 전체의 30.3%)에서 강제 극성 + 과신.** BERT 는 이 문장들을 negative 58 / positive 33 으로 나누면서 평균 confidence 0.923, 78% 가 ≥0.9, 42% 가 ≥0.99 였다. 즉 "감성이 없다"는 사실이 출력 분포에 전혀 반영되지 않는다. 사실 진술(시장 분석, 줄거리 요약, 영화 제목 나열), 질문/수사의문("Are we pretending that CGI is easy?"), 타인의 평가 전달("Tarkovsky actually enjoyed the first Terminator movie!") 이 모두 0.99 이상으로 극성 판정됐다.
3. **confidence 임계값으로는 neutral 을 복구할 수 없다.** conf < thr → neutral 규칙을 0.50~0.98 까지 스윕했을 때 최선은 thr=0.98 에서 3진 정확도 0.683 / macro-F1 0.664 (임계값 없음 0.630). 극성 문장의 confidence(평균 0.966) 와 neutral 문장의 confidence(0.923) 가 거의 겹치기 때문이다. 따라서 "2진 모델 + 저신뢰=neutral" 같은 후처리로는 3진 문제를 풀 수 없고, neutral 을 학습한 모델(SST-3)이 필요하다.
4. **mixed 문장(n=27)은 동전 던지기.** 긍·부정이 균형을 이룬 문장을 BERT 는 positive 14 / negative 13 으로 가르면서도 평균 confidence 0.929 를 냈다. 혼합 감성은 2진 출력 공간에 표현 자체가 불가능하다.
5. **반어·맥락 의존 문장도 취약.** "They could've CGI'ed all of it and instead went old school for the love of the game." (Claude: positive) 를 0.999 로 negative, 반어적 칭찬·실망 암시 문장들에서 표면 어휘에 끌려간 판정이 반복된다.

**Phase 4 이후와의 연결:** 위 결과는 (a) SST-3(neutral 포함) 로 학습해야 할 이유, (b) 분류기 출력이 아니라 representation 자체가 감성 정보를 어떻게 담는지(neutral 이 latent space 에서 분리되는지) 를 봐야 할 이유를 준다. DynaSent 역시 neutral 이 1/3 이므로, Phase 4 의 BERT-SST-3 / LLM-CE / SupCon 비교는 이 neutral 처리 능력을 직접 측정하게 된다.

## Case studies: 불일치 7사례 (BERT conf = max softmax, Claude conf = 라벨러 자기 확신)

| # | 문장 | Claude | BERT | 실패 메커니즘(추정) |
|---|---|---|---|---|
| 1 | The boring answer is that Samsung faces pressure from both Chinese brands (which often undercut its pricing) and Apple (where a big iPhone refresh spurred sales). | neutral 0.88 | negative 0.998 | 사실 서술. "boring / pressure / undercut" 같은 부정 어휘가 있지만 화자의 평가 대상이 없다. 어휘 극성의 합으로 판정. |
| 2 | Are we pretending that CGI is easy? | neutral 0.70 | negative 0.998 | 수사의문. 발화 행위(질문·반박)를 평가 진술로 취급. "pretending" 이 부정 단서로 작동. |
| 3 | For example, Andrei Tarkovsky actually enjoyed the first Terminator movie! | neutral 0.65 | positive 0.998 | 감성 보유자(holder) 오인. "enjoyed" 는 타르콥스키의 감정이지 화자의 평가가 아니다. 2진 모델은 "누구의 감성인가"를 구분하지 않는다. |
| 4 | They could've CGI'ed all of it and instead went old school for the love of the game. | positive 0.82 | negative 0.999 | 어휘 앵커 없는 화용적 칭찬. 긍정 단어가 하나도 없고 "could've … instead" 대조 구조만 있다. 감탄의 의도는 세계 지식(실사 효과 선호)에서 온다. |
| 5 | Specs are great until you actually have to live with the screen. | negative 0.85 | positive 0.912 | "until" 반전. 표면은 "great", 담화 구조는 "스펙은 좋지만 실사용은 나쁘다". 구성적(compositional) 극성 반전을 놓침. |
| 6 | The dynamic island, glowing apple logo and upgraded screen are amazing and super cool upgrades but not for a THOUSAND euro more than the regular MacBook Pro. | negative 0.55 (mixed) | positive 0.996 | 양보-판정(concession-but-verdict) 구조. 긍정 어휘의 질량이 크지만 결론은 "그 값엔 아니다". BERT 는 어휘 양, Claude 는 결론절을 본다. |
| 7 | damn it's almost like multibillion dollar corporations know what they're doing for the past 30 years. but that's not the case, this teenager is a genius. | negative 0.80 | positive 0.773 | 반어. "know what they're doing / genius" 의 문자적 극성과 의도가 반대. BERT confidence 가 상대적으로 낮은(0.77) 것은 표면 단서가 충돌한 흔적. |

- **보류 사례(라벨 자체가 불확실)**: "The best thing to happen to Android foldables is the iPhone Duo." Claude positive 0.50, BERT negative 0.982. r/Android 맥락에서는 반어(안드로이드 폴더블이 형편없다는 비꼼)일 가능성이 있어 Claude 라벨도 의심스럽다. Claude 를 ground truth 로 쓰는 한계를 보여주는 사례로, 사람 검증 서브셋의 필요성을 뒷받침한다.

### 사례가 가리키는 네 가지 실패 유형
1. **대상/입장 부재 (사례 1·2·3)**: 사실 서술, 질문, 타인 감정 보고. 문장에 극성 어휘는 있으나 화자의 평가가 없다. 2진 모델은 "평가가 없음"을 출력할 수 없고, 어휘 극성으로 채운다. → 라벨 공간 문제이면서, 표현이 "입장 없음"을 인코딩하는지는 Phase 3b 프로브로 확인 가능.
2. **어휘 앵커 없는 화용적 극성 (사례 4)**: 감성이 단어가 아니라 세계 지식·의도에서 나온다. SST-2 의 짧은 리뷰 문장 분포에서는 드문 유형.
3. **구성적 반전·양보 구조 (사례 5·6)**: "until", "but" 뒤의 판정절이 극성을 결정한다. 어휘 합산 방식은 긍정 단어 수에 끌려간다.
4. **반어 (사례 7)**: 문자적 극성과 의도가 반대. BERT 의 confidence 가 낮아지는 유일한 유형으로, 표면 단서 충돌은 감지되지만 해석은 못 한다.

유형 1 은 "neutral 라벨 공간" 서사를, 유형 2~4 는 "표현(맥락·구성·화용)" 서사를 지지한다. 즉 Phase 3 의 불일치는 두 종류가 섞여 있으며, 논문 서사에서는 이를 분리해 다루는 것이 안전하다.

## 극성 반전(positive<->negative) 20사례의 범주화
neutral 을 제외하고 Claude 와 BERT 의 극성이 정반대인 문장은 20개(pos→BERT neg 14, neg→BERT pos 6). 모두 읽고 7개 범주로 나눴다. 각 범주의 대표 사례:

| # | 범주 | 대표 문장 | Claude | BERT | 메커니즘 |
|---|---|---|---|---|---|
| 1 | **반어·빈정거림** (3건) | damn it's almost like multibillion dollar corporations know what they're doing for the past 30 years. but that's not the case, this teenager is a genius. | negative 0.80 | positive 0.773 | "genius / know what they're doing" 의 문자적 극성이 의도와 반대. 같은 범주: "bare minimum effort… eventually they'll catch up"(빈정, neg→pos 0.964), "best thing to happen to Android foldables is the iPhone Duo"(반어 의심, 라벨 불확실) |
| 2 | **양보-판정 구조 (but / until)** (4건) | Specs are great until you actually have to live with the screen. | negative 0.85 | positive 0.912 | 앞절의 긍정 어휘가 판정절을 압도. 같은 범주: "…amazing and super cool upgrades but not for a THOUSAND euro more"(0.996), "Sure, performance is more limited… but majority of people are plenty happy"(pos→neg 0.751), "so much of the story is poorly thought out, but… looks good for a minute?"(neg→pos 0.905). 마지막 절을 따르는 것도 아니어서(앞 두 사례는 결론절 무시, 뒤 두 사례는 결론절 채택) 규칙이 아니라 어휘 질량으로 결정됨 |
| 3 | **부정 연산자·이중부정(litotes)** (4건) | Not very memorable but it wasn't awful. | negative 0.60 (mixed) | positive 0.852 | "wasn't awful" 의 이중부정을 긍정으로. 같은 범주: "hardly a bad deal"(pos→neg 0.844), "kids are now allowed to get decent backpacks that don't need to be replaced"(pos→neg 0.718), "Don't leave during the end credits or you will miss a great bit"(pos→neg 0.995: 금지·'miss' 가 긍정 내용을 덮음) |
| 4 | **감정 어휘 ≠ 평가** (3건) | I ugly cried so hard and wish I could unsee the movie so I could see it again for the first time. | positive 0.92 | negative 0.934 | 슬픔·"unsee" 같은 부정 감정어로 최고의 찬사를 표현. 같은 범주: "The vitriol against the movie still baffles me"(비판자를 비판 → 옹호, 0.995), "trackpad is incredible to ever bother touching the screen"(0.901) |
| 5 | **어휘 앵커 없는 화용적 칭찬** (1건) | They could've CGI'ed all of it and instead went old school for the love of the game. | positive 0.82 | negative 0.999 | 긍정 단어가 없다. 실사 효과를 높이 사는 세계 지식과 "could've … instead" 대조 구조에서만 감탄이 읽힌다. BERT 는 가장 높은 확신으로 틀림 |
| 6 | **도메인 다의어·전문어** (3건) | When I hear Motorola I think of good cheap phones. | positive 0.80 | negative 0.994 | "cheap" 이 영화 리뷰(SST-2)에서는 '싸구려', 상품 문맥에서는 '가성비'. 같은 범주: "some solid openheart cables"(0.890), "one of the better open backs I've heard under $1k"(0.745). 세 건 모두 product 도메인 → 도메인 일치율 차이(0.941 vs 0.870)의 실체 |
| 7 | **평가 대상의 범위(종속절 vs 주절)** (2건) | I normally use the coiling tools that Zap Cables used to sell, which are awesome, but for this, I had to fabricate my own. | positive 0.80 | negative 0.939 | 칭찬("awesome")은 관계절에, 주절은 불편("had to fabricate my own"). Claude 는 명시된 평가를, BERT 는 주절의 고생 서사를 따름. 같은 범주: "guideline helps every display… should honestly have already been implemented"(0.991, mixed) |

**방향 비대칭.** pos→neg 오류(14건)는 범주 3·4·5·6·7 에 몰려 있다: 긍정 의도를 부정 어휘·부정 연산자·도메인 어휘로 표현한 문장들이다. neg→pos 오류(6건)는 범주 1·2 에 몰려 있다: 표면에 칭찬 어휘가 많고 의도가 비판인 문장들이다. 양쪽 모두 "표면 어휘의 극성이 이긴다"는 하나의 설명으로 묶인다. 2진 head 로는 고칠 수 없는, 표현(맥락·구성·화용) 수준의 문제이며, 이 20건이 Phase 3 에서 "인코더" 서사를 지지하는 핵심 증거다. 다만 n 이 작으므로(20/209 = 9.6%) 정량 주장보다는 질적 분석과 Phase 4 의 동일 라벨 공간 비교로 뒷받침해야 한다.
