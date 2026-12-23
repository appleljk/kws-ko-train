# 한국어 부르는 말 분류기 학습

정한 한국어 낱말 하나를 듣는 작은 분류기(TFLite)를 합성 소리로 학습하는 대본. openWakeWord 와 같은 방식 = Google speech_embedding 16칸 위에 작은 신경망 하나.

차례: `make_embedding`(임베딩 모델) → `fetch_data`(공개 자료) → `tts`(합성) → `features`(증강 · 임베딩) → `train` → `export_tflite` → `evaluate`

- 낱말 · 헷갈릴 말 = `kws/texts.json`
- 돌리기 = Actions 탭 → wake-train → Run workflow. 결과(`kws.tflite` · `info.json` · `eval.md` · `eval.json`)는 artifact 로 하루만 남고 저장소에는 안 들어간다.
- 가장 가벼운 설정(끝까지 도는지만) = `n_pos 30 · n_voices 20 · steps 200 · tts melo · neg_hours 0.2 · eval_hours 0.2 · hard_neg off` — 첫 판은 자료 받기가 시간의 대부분이고 다음부터는 캐시를 쓴다.
- 자료 없이 시험 = `pip install 'numpy<2' scipy soundfile` 뒤 `python kws/selftest.py`
- 자료 · 도구의 이용 조건 = [LICENSES.md](LICENSES.md)
