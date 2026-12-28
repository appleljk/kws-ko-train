# 한국어 부르는 말 분류기 학습

정한 한국어 낱말 하나를 듣는 작은 분류기(TFLite)를 합성 소리로 학습하는 대본. openWakeWord 와 같은 방식 = Google speech_embedding 16칸 위에 작은 신경망 하나.

차례: `make_embedding`(임베딩 모델) → `fetch_data`(공개 자료) → `tts`(합성) → `features`(증강 · 임베딩) → `train` → `export_tflite` → `evaluate`

- 낱말 · 헷갈릴 말 = `kws/texts.json`
- 돌리기 = Actions 탭 → wake-train → Run workflow. 결과(`kws.tflite` · `info.json` · `eval.md` · `eval.json`)는 artifact 로 하루만 남고 저장소에는 안 들어간다.
- 가장 가벼운 설정(끝까지 도는지만) = `n_pos 30 · n_voices 20 · steps 200 · tts melo · neg_hours 0.2 · eval_hours 0.2 · hard_neg off` — 첫 판은 자료 받기가 시간의 대부분이고 다음부터는 캐시를 쓴다.
- 주머니 소리(`kws/pocket.py`) = 천에 막혀 높은 소리가 깎인 소리 + 옷 스치는 소리 + 걷는 소리. 맨 소리 벌은 그대로 두고 따로 더해 배우고(`pocket_rounds`), 스침만 있는 소리도 「깨면 안 되는 소리」로 넣고, 평가 표에 움직임 × 거리 아홉 꼴이 따로 나온다. 진짜 옷 소리는 FSD50K 가운데 CC0 만(`kws/fetch_cloth.py`).
- 고르는 잣대 = 검증 negative 헛깸 0.25회/시간 밑 + 헷갈릴 말 깸 12 % 밑(그 반 · 한 배 반 자리도 함께)이 되는 문턱에서 맨 소리 · 주머니 recall 의 가운데. 고른 문턱이 0.5 가 되게 치우침을 옮긴다(높든 낮든). 여러 벌의 무게는 결과의 `variants.npz` 에 남는다(`train.py --calibrate`).
- `evalpack on` = 평가 소리의 임베딩만(소리 0) 하루짜리 artifact 로 — 다른 판과 같은 재료로 견줄 때.
- 자료 없이 시험 = `pip install 'numpy<2' scipy soundfile` 뒤 `python kws/selftest.py`
- 자료 · 도구의 이용 조건 = [LICENSES.md](LICENSES.md)
