# 쓰는 자료 · 도구의 이용 조건

이 저장소에는 자료 · 소리 · 모델 파일이 없다. 대본이 돌 때 원 출처에서 받는다. 확인한 날 = 2026-12-23(원문 파일 · 페이지를 직접 읽음).

## 자료 · 모델

| 이름 | 쓰는 곳 | 라이선스 | 확인한 원문 |
|---|---|---|---|
| Zeroth-Korean (SLR40) | 참조 목소리 · 한국어 negative | CC BY 4.0 | https://www.openslr.org/40/ License 칸 |
| MUSAN (SLR17) | negative · 증강 배경 | CC BY 4.0(묶음) · 파일마다 LICENSE 따로 = 대본이 읽어 NC · ND · SA 붙은 파일을 지움 | https://www.openslr.org/17/ License 칸 |
| RIRS_NOISES 가운데 simulated_rirs (SLR28) | 울림 증강 · 평가 | Apache 2.0 | https://www.openslr.org/28/ License 칸 |
| FSD50K 가운데 소리마다 CC0 로 적힌 옷 스침 · 발소리만 | 주머니 소리 증강 · negative · 평가 | 고른 소리 = CC0 1.0(대본이 소리마다 적힌 줄을 읽어 거름) · 묶음 = CC BY 4.0 | https://huggingface.co/datasets/Fhrozen/FSD50k/blob/main/LICENSE-DATASET.md(2026-12-28 읽음 · 원 배포 = Zenodo 4060432 · 받는 판 고정) |
| Google speech_embedding/1 | 임베딩 | Apache-2.0 — openWakeWord README 가 그렇게 적음. 모델 쪽(Kaggle) License 칸 = 확인 못 함 · TF Hub 문서 파일에는 라이선스 줄이 없음 | https://raw.githubusercontent.com/dscripka/openWakeWord/368c037/README.md · https://www.kaggle.com/models/google/speech-embedding · https://raw.githubusercontent.com/tensorflow/tfhub.dev/master/assets/docs/google/models/speech_embedding/1.md |
| MeloTTS 한국어(tts=melo · melo_ov) | 합성 | MIT(코드 · 무게) · 한국어 학습 자료의 출처 = 확인 못 함 | https://github.com/myshell-ai/MeloTTS/blob/209145371cff8fc3bd60d7be902ea69cbdb7965a/LICENSE · https://huggingface.co/myshell-ai/MeloTTS-Korean |
| kykim/bert-kor-base(MeloTTS 한국어가 스스로 받음) | 합성 | Apache-2.0(저장소 LICENSE) · 상업 이용 조건은 그 저장소 README 를 볼 것 | https://github.com/kiyoungkim1/LMkor(LICENSE · README) · https://huggingface.co/kykim/bert-kor-base |
| OpenVoice V2 tone color converter(tts=melo_ov) | 음색 바꿈 | MIT(코드 · 무게) | https://github.com/myshell-ai/OpenVoice/blob/main/LICENSE · https://huggingface.co/myshell-ai/OpenVoiceV2 |
| eSpeak NG(espeakng-loader 0.2.4) | 둘째 합성기(도구로만 · 저장소에 안 담음) | GPL-3.0 | https://github.com/espeak-ng/espeak-ng/blob/master/COPYING |
| VoxCPM2(tts=voxcpm2) | 합성 | Apache-2.0(코드 · 무게) | https://github.com/OpenBMB/VoxCPM/blob/main/LICENSE · https://huggingface.co/openbmb/VoxCPM2 |

출처 표시(CC BY 4.0)
- Zeroth-Korean — Zeroth project, Lucas Jo(Atlas Guide Inc.) · Wonkyum Lee(Gridspace Inc.). https://www.openslr.org/40/ · 문장을 골라 자르고 16kHz 로 이어 붙여 씀.
- MUSAN — David Snyder, Guoguo Chen, Daniel Povey, "MUSAN: A Music, Speech, and Noise Corpus", arXiv:1510.08484. https://www.openslr.org/17/ · 파일 가운데만 잘라 크기 · 빠르기를 바꾸고 섞어 씀.
- FSD50K — Eduardo Fonseca, Xavier Favory, Jordi Pons, Frederic Font, Xavier Serra, "FSD50K: an Open Dataset of Human-Labeled Sound Events", arXiv:2010.00475. https://huggingface.co/datasets/Fhrozen/FSD50k · CC0 소리만 골라 16kHz 로 바꾸고 크기를 바꿔 섞어 씀.
- CC BY 4.0 전문: https://creativecommons.org/licenses/by/4.0/legalcode

## 다른 저장소 코드에서 옮긴 곳

| 원본 | 이 저장소의 자리 | 라이선스 | 바꾼 것 |
|---|---|---|---|
| openWakeWord 368c037 `openwakeword/train.py` · `data.py` | `kws/train.py` · `kws/features.py` · `kws/tts.py`(묶음 비) | Apache-2.0 — 전문 `licenses/Apache-2.0.txt` | 학습 고르기 · hard negative · 크기 · 울림 범위를 바꿈(각 파일 머리) |
| speechbrain 1.0.3 `processing/signal_processing.py` reverberate | `kws/features.py` reverberate | Apache-2.0 — 같은 전문 | torch → numpy |
| OpenVoice `openvoice/api.py` | `kws/tts.py` ToneColor | MIT, Copyright 2024 MyShell.ai — 전문 `licenses/OpenVoice-MIT.txt` | librosa 대신 scipy · 물표 없음 |

원문: https://github.com/dscripka/openWakeWord/blob/368c037/LICENSE · https://github.com/speechbrain/speechbrain/blob/v1.0.3/LICENSE

## 돌 때 까는 파이썬 꾸러미(PyPI 메타 칸)

| 꾸러미 | 라이선스 | 원문 |
|---|---|---|
| torch 2.5.1 · torchaudio 2.5.1 | BSD-3-Clause · BSD | https://pypi.org/project/torch/2.5.1/ · https://pypi.org/project/torchaudio/2.5.1/ |
| torch-audiomentations 0.11.0 · audiomentations 0.33.0 | MIT · MIT | https://pypi.org/project/torch-audiomentations/0.11.0/ · https://pypi.org/project/audiomentations/0.33.0/ |
| ai-edge-litert 1.4.0 | Apache 2.0 | https://pypi.org/project/ai-edge-litert/1.4.0/ |
| tensorflow-cpu 2.15.1 · tensorflow_hub 0.16.1 | Apache 2.0 | https://pypi.org/project/tensorflow-cpu/2.15.1/ · https://pypi.org/project/tensorflow-hub/0.16.1/ |
| numpy · scipy · soundfile | BSD | https://pypi.org/project/numpy/ · https://pypi.org/project/scipy/ · https://pypi.org/project/soundfile/ |
| voxcpm 2.0.3(tts=voxcpm2 일 때만) | Apache-2.0 | https://pypi.org/project/voxcpm/2.0.3/ |
| 위 꾸러미들이 딸려 까는 것(UniDic 사전 포함) | 확인 못 함(하나씩 안 봄 · 저장소에 싣지 않음) | — |
