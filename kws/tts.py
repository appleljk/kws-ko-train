# 합성 — 부르는 말 양성 · 헷갈릴 말(adversarial negative) 을 학습 · 검증 · 평가 목소리로 만듦(글 = texts.json).
#   openWakeWord 자리: train.py:669-743(양성 n_samples · 검증 n_samples_val · adversarial 같은 수 · length_scales 0.75/1/1.25)
#   엔진(다른 엔진으로 조용히 갈아타지 않음 — 못 돌면 빨강 + 잰 값):
#     voxcpm2 = OpenBMB VoxCPM2(코드 · 무게 Apache-2.0 · 2B · 48kHz 출력) — 목소리 복제(reference_wav_path = Zeroth 화자 한 줄)
#               CPU = bfloat16 그대로(voxcpm model/utils.py pick_runtime_dtype: mps 말고는 체크포인트 dtype) · torch.compile 끔(optimize=False · CPU 러너)
#     melo    = MeloTTS 한국어(MIT · 화자 하나) — 이용 조건에서 걸리는 것 = LICENSES.md
#     melo_ov = melo 출력에 OpenVoice V2 음색 바꿈(tone color converter · 코드 · 무게 MIT)을 붙임 — 표본마다 그 묶음 참조 화자(Zeroth 학습 / 검증 / 평가 화자 = 안 섞임)의 음색으로.
#               OpenVoice api.py ToneColorConverter 의 extract_se · convert 를 옮김(그 클래스는 enable_watermark 인자를 부모에 넘겨 터짐 · librosa 안 씀 · 물표(watermark) 0).
#               바꿈이 못 올라오면(설치 · 무게 받기 실패) 또는 처음 20번이 다 실패하면 = melo 단독으로 떨어져 끝까지 감(tts.json engine_used · fallback 에 까닭).
#     fake    = 시험용 가짜 소리(글마다 정해진 높낮이 줄) — 워크플로에서 안 씀 · fake_ov = fake + 음색 바꿈(떨어짐 길 시험)
#   시간 한도(--budget-min) 안에서 여섯 묶음을 같은 비로 번갈아 만듦 → 한도에 걸려도 묶음 비는 지켜짐. 표본마다 초 · RTF 를 tts.json 에(melo_ov = 합성 · 바꿈 초 따로).
#   합성 캐시: 지문 = 이 파일 · texts.json 해시 + 엔진 · n_pos · 씨앗 + 참조 목소리 파일(이름 · 바이트 해시) →
#     워크플로가 tts/(소리 · tts.json)를 actions/cache 로 저장 · 되살림. 되살린 것은 --check-cache 로 확인(지문 같음 · 한도에 안 걸림 · 떨어짐 0 · 파일 수 맞음).
#   기억 샘: torch CPU 의 oneDNN(mkldnn) 합성곱이 소리 길이(모양)마다 새 커널 · 버퍼를 쥐고 안 돌려줌 — AVX-512 CPU 에서 큼(표본마다 약 50MB) → 오래 합성하면 러너가 내려감.
#     막음 ① melo · 음색 바꿈은 torch.backends.mkldnn 끔(환경 값 WAKE_TTS_MKLDNN=1 이면 켬) + inference_mode.
#     막음 ② 안전 장치 = 합성은 늘 자식 과정이 함 · 자식은 --part-size 개(200)마다 또는 쥔 기억(RSS+스왑)이 --max-mem-mb(4500 · 첫 표본 + 1000 보다 작으면 그 값)를
#       넘거나 머신 남은 기억이 --min-avail-mb 밑(그리고 자기가 500MB 넘게 불었을 때)이면 끝 코드 75 로 끝냄 → 어미가 다음 표본부터 새 자식을 띄움(이어 하기).
#       표본마다 한 줄을 tts_run/progress.jsonl 에 → 어미가 그것으로 tts.json 을 지음. 씨앗 · 차례 · 파일 이름은 표본 번호로 정해져 끊어 돌려도 같은 결과(selftest 가 봄).
#       자식이 신호로 죽어도(기억 모자람 등) 한 표본이라도 나아갔으면 이어서 띄움 · 파이썬 오류(끝 코드 1 따위)는 그대로 실패.
#   부름: python kws/tts.py --work <작업 폴더> --engine melo_ov --n-pos 300 --budget-min 200
#         python kws/tts.py --work <작업 폴더> --engine melo_ov --n-pos 300 --fingerprint   (지문만 찍음)
#         python kws/tts.py --work <작업 폴더> --engine melo_ov --n-pos 300 --check-cache   (0 = 그대로 씀 · 1 = 다시 합성)
import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RATE, Clock, bucket, load_json, read_wav, save_json, say, sysline, wav_list, write_wav  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESTART = 75  # 자식 끝 코드 = 「끊었으니 이어서 다시 띄워 줘」


def torch_cpu(threads):
    """torch 를 CPU 합성용으로 — 실 수 · oneDNN(mkldnn) 끔(소리 길이마다 기억이 쌓임 · 머리 주석)."""
    import torch
    torch.set_num_threads(threads)
    if os.environ.get('WAKE_TTS_MKLDNN') != '1':
        torch.backends.mkldnn.enabled = False
    return torch


def mem_mb():
    """(이 과정이 쥔 기억 = RSS + 스왑 MB, 머신 남은 기억 MB)."""
    def grab(path, keys):
        out = {}
        try:
            with open(path) as f:
                for line in f:
                    k, v = line.split(':', 1)
                    if k in keys:
                        out[k] = int(v.split()[0]) // 1024
        except OSError:
            pass
        return out
    me = grab('/proc/self/status', ('VmRSS', 'VmSwap'))
    return me.get('VmRSS', 0) + me.get('VmSwap', 0), grab('/proc/meminfo', ('MemAvailable',)).get('MemAvailable', 1 << 30)


def resample(x, sr, to=RATE):
    if int(sr) == int(to):
        return np.asarray(x, np.float32)
    from scipy.signal import resample_poly
    g = np.gcd(int(sr), int(to))
    return resample_poly(x, int(to) // g, int(sr) // g).astype(np.float32)


def trim(x, top_db=35.0, pad=0.05):
    """앞뒤 조용한 데 걷음(10ms 칸 RMS · 가장 큰 칸보다 35dB 아래 = 조용) + 50ms 남김 [판단 — openWakeWord 는 piper 가 낸 그대로 씀]."""
    f = 160
    n = len(x) // f
    if n < 3:
        return x
    rms = np.sqrt(np.mean(x[:n * f].reshape(n, f) ** 2, axis=1) + 1e-12)
    on = np.where(rms > max(rms.max() * 10 ** (-top_db / 20), 1e-4))[0]
    if len(on) == 0:
        return x[:0]
    a = max(0, on[0] * f - int(pad * RATE))
    b = min(len(x), (on[-1] + 1) * f + int(pad * RATE))
    return x[a:b]


class Fake:
    """가짜 목소리 — 글자마다 정해진 높낮이(글 해시) · 목소리마다 기본 높이(참조 이름 해시) · 빠르기 흔듦. 대본 길 시험만."""
    sample_rate = RATE
    name = 'fake'
    held = []  # selftest 만: WAKE_TTS_FAKE_LEAK_MB = 표본마다 그만큼 쥐고 안 놓음(기억 문턱 · 다시 뜸 시험)

    def generate(self, text, ref, seed):
        leak = float(os.environ.get('WAKE_TTS_FAKE_LEAK_MB') or 0)
        if leak > 0:
            self.held.append(np.ones(int(leak * (1 << 20)), np.uint8))
        r = np.random.default_rng(seed)
        base = 110 + bucket(os.path.basename(ref or 'x'), 120)
        speed = r.choice([0.8, 1.0, 1.2])
        out = []
        for ch in text:
            if ch == ' ':
                out.append(np.zeros(int(0.06 * RATE / speed)))
                continue
            n = int(0.16 * RATE / speed)
            t = np.arange(n) / RATE
            f = base * (1 + bucket(ch, 7) / 4)
            env = np.sin(np.pi * np.arange(n) / n)
            out.append(0.3 * env * (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * 2.03 * f * t)))
        x = np.concatenate([np.zeros(1600)] + out + [np.zeros(1600)])
        return (x + 0.003 * r.standard_normal(len(x))).astype(np.float32), RATE


class Vox:
    def __init__(self, threads):
        import torch
        torch.set_num_threads(threads)
        from voxcpm import VoxCPM
        t = time.time()
        self.m = VoxCPM.from_pretrained('openbmb/VoxCPM2', load_denoiser=False, optimize=False, device='cpu')
        self.load_sec = round(time.time() - t, 1)
        self.sample_rate = self.m.tts_model.sample_rate
        say('voxcpm2 올림', self.load_sec, '초 · sr', self.sample_rate)

    def generate(self, text, ref, seed):
        # README 기본 값: cfg_value 2.0 · inference_timesteps 10 · max_len = LM 칸(6.25Hz) 40 = 6.4초(헛말 길게 늘어짐 막음 [판단])
        w = self.m.generate(text=text, reference_wav_path=ref, cfg_value=2.0, inference_timesteps=10, seed=seed, max_len=40)
        return np.asarray(w, dtype=np.float32), self.sample_rate


class Melo:
    name = 'melo'

    def __init__(self, threads):
        self.torch = torch_cpu(threads)
        from melo.api import TTS
        t = time.time()
        self.m = TTS(language='KR', device='cpu')
        self.spk = self.m.hps.data.spk2id['KR']
        self.load_sec = round(time.time() - t, 1)
        self.sample_rate = self.m.hps.data.sampling_rate
        self.speeds = load_json(os.path.join(HERE, 'texts.json'))['melo_speeds']

    def generate(self, text, ref, seed):
        torch = self.torch
        torch.manual_seed(seed)
        speed = self.speeds[seed % len(self.speeds)]
        w = self.m.tts_to_file(text, self.spk, None, speed=speed, quiet=True)  # melo 안에서 no_grad · del 함
        return np.asarray(w, dtype=np.float32), self.sample_rate


OV_REPO = 'myshell-ai/OpenVoiceV2'                       # Hugging Face 카드 license: mit
OV_REV = 'f36e7edfe1684461a8343844af60babc2efbb727'      # 그 저장소 커밋(2024-12-24) — 무게가 바뀌어도 같은 것을 받음


class ToneColor:
    """OpenVoice V2 음색 바꿈 — openvoice/api.py(MIT · Copyright 2024 MyShell.ai · 전문 = licenses/OpenVoice-MIT.txt) OpenVoiceBaseClass.__init__ · load_ckpt · ToneColorConverter.extract_se · convert 를 옮김.
    바뀐 점: librosa.load 대신 scipy resample_poly · 물표 0 · stft return_complex=True 의 크기(같은 값)."""

    def __init__(self, threads, state_dir=None):
        torch = torch_cpu(threads)
        from huggingface_hub import hf_hub_download
        from openvoice import utils as ovu
        from openvoice.models import SynthesizerTrn
        t = time.time()
        cfg = hf_hub_download(OV_REPO, 'converter/config.json', revision=OV_REV)
        ck = hf_hub_download(OV_REPO, 'converter/checkpoint.pth', revision=OV_REV)
        hps = ovu.get_hparams_from_file(cfg)
        m = SynthesizerTrn(len(getattr(hps, 'symbols', [])), hps.data.filter_length // 2 + 1, n_speakers=hps.data.n_speakers, **hps.model)
        sd = torch.load(ck, map_location='cpu', weights_only=False)
        missing, unexpected = m.load_state_dict(sd['model'], strict=False)
        if missing:
            raise RuntimeError('음색 바꿈 무게 빠짐 %d: %s' % (len(missing), missing[:5]))
        m.eval()
        self.m, self.hps, self.torch = m, hps, torch
        self.sr = hps.data.sampling_rate
        self.version = getattr(hps, '_version_', 'v1')
        self.unexpected = len(unexpected)
        try:  # 원본 목소리(MeloTTS KR) 음색 = OpenVoiceV2 base_speakers/ses/kr.pth(공식 예제 그대로) · 못 받으면 melo 출력에서 잼
            self.src = torch.load(hf_hub_download(OV_REPO, 'base_speakers/ses/kr.pth', revision=OV_REV), map_location='cpu', weights_only=False)
            self.src_kind = 'kr.pth'
        except Exception as e:  # noqa: BLE001
            say('kr.pth 못 받음 → melo 출력에서 원본 음색 잼', type(e).__name__)
            self.src = None
            self.src_kind = 'measured'
        # 잰 원본 음색은 이어 뜬 자식도 같은 것을 씀(끊어 돌려도 같은 소리)
        self.src_file = os.path.join(state_dir, 'src_se.pt') if state_dir else None
        if self.src is None and self.src_file and os.path.exists(self.src_file):
            self.src = torch.load(self.src_file, map_location='cpu', weights_only=False)
        self.tgt = {}
        self.load_sec = round(time.time() - t, 1)
        say('음색 바꿈 올림', self.load_sec, '초 ·', self.version, '· sr', self.sr, '· 원본 음색', self.src_kind)

    def _spec(self, x, sr):
        torch = self.torch
        d = self.hps.data
        y = torch.from_numpy(resample(x, sr, self.sr)).float().clamp(-1, 1)[None]
        p = int((d.filter_length - d.hop_length) / 2)
        y = torch.nn.functional.pad(y.unsqueeze(1), (p, p), mode='reflect').squeeze(1)
        s = torch.stft(y, d.filter_length, hop_length=d.hop_length, win_length=d.win_length, window=torch.hann_window(d.win_length),
                       center=False, pad_mode='reflect', normalized=False, onesided=True, return_complex=True)
        return torch.sqrt(s.real.pow(2) + s.imag.pow(2) + 1e-6)

    def se(self, x, sr):
        with self.torch.inference_mode():
            return self.m.ref_enc(self._spec(x, sr).transpose(1, 2)).unsqueeze(-1)

    def target(self, ref):
        if ref not in self.tgt:
            self.tgt[ref] = self.se(read_wav(ref), RATE)
        return self.tgt[ref]

    def convert(self, x, sr, ref, seed=None, tau=0.3):
        if self.src is None:
            self.src = self.se(x, sr)  # 첫 melo 출력 음색 [판단 — kr.pth 를 못 받을 때만]
            if self.src_file:
                self.torch.save(self.src, self.src_file)
        if seed is not None:  # voice_conversion 안 torch.randn = 표본 씨앗으로(앞 표본 · 과정 끊김과 무관)
            self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            spec = self._spec(x, sr)
            n = self.torch.LongTensor([spec.size(-1)])
            y = self.m.voice_conversion(spec, n, sid_src=self.src, sid_tgt=self.target(ref), tau=tau)[0][0, 0].float().numpy()
        return y, self.sr


class WithTone:
    """밑 엔진(melo · fake) + 음색 바꿈. 바꿈이 못 올라오거나 처음 20번이 다 실패 = 밑 엔진 단독(떨어짐 · 까닭 기록).
    state = 이어 뜬 자식이 앞 자식에게서 받는 것(떨어짐 까닭 · 됨 · 실패 수 · 상태 폴더) — 없으면 처음부터."""

    def __init__(self, base, threads, state=None):
        state = state or {}
        self.base = base
        self.name = getattr(base, 'name', type(base).__name__.lower())
        self.sample_rate = base.sample_rate
        self.load_sec = getattr(base, 'load_sec', 0)
        self.fallback = state.get('fallback')
        self.conv = None
        self.ok = state.get('ok', 0)
        self.fail = state.get('fail', 0)
        self.t_base, self.t_conv = [], []
        self.last = {}
        if self.fallback:
            say('앞 자식에서 음색 바꿈 떨어짐 → %s 단독' % self.name, self.fallback)
            return
        try:
            self.conv = ToneColor(threads, state.get('dir'))
            self.load_sec = round(self.load_sec + self.conv.load_sec, 1)
        except Exception as e:  # noqa: BLE001
            self.fallback = 'load: %s: %s' % (type(e).__name__, str(e)[:300])
            say('음색 바꿈 못 올림 → %s 단독' % self.name, self.fallback)

    def generate(self, text, ref, seed):
        self.last = {}
        t = time.time()
        w, sr = self.base.generate(text, ref, seed)
        self.t_base.append(time.time() - t)
        self.last['tb'] = self.t_base[-1]
        self.voice = 'base'
        if self.conv is None:
            return w, sr
        t = time.time()
        try:
            y, sr2 = self.conv.convert(np.asarray(w, np.float32), sr, ref, seed)
        except Exception as e:  # noqa: BLE001
            self.last['cf'] = 1
            if ref in self.conv.tgt:
                self.last['tv'] = os.path.basename(ref)
            self.fail += 1
            say('음색 바꿈 실패', self.fail, type(e).__name__, str(e)[:200])
            if self.fail >= 20 and self.ok == 0:
                self.fallback = 'convert: %s: %s' % (type(e).__name__, str(e)[:300])
                self.conv = None
                say('음색 바꿈 20번 다 실패 → %s 단독' % self.name)
            return w, sr
        self.t_conv.append(time.time() - t)
        self.last.update(tc=self.t_conv[-1], tv=os.path.basename(ref))
        self.ok += 1
        self.voice = 'ov'
        return y, sr2

    def info(self):
        c = self.conv
        return {'engine_used': self.name + ('_ov' if self.ok else ''), 'fallback': self.fallback, 'converted': self.ok, 'convert_fail': self.fail,
                'sec_base_mean': round(float(np.mean(self.t_base)), 2) if self.t_base else None,
                'sec_convert_mean': round(float(np.mean(self.t_conv)), 2) if self.t_conv else None,
                'sec_convert_p90': round(float(np.percentile(self.t_conv, 90)), 2) if self.t_conv else None,
                'ov': ({'repo': OV_REPO, 'revision': OV_REV, 'version': c.version, 'src_se': c.src_kind, 'target_voices': len(c.tgt),
                        'unexpected_keys': c.unexpected, 'code': ov_code()} if c else {'code': ov_code()})}


def ov_code():
    """설치된 openvoice 코드의 출처(pip direct_url.json 의 커밋) — 못 찾으면 None."""
    try:
        from importlib.metadata import distribution
        d = distribution('MyShell-OpenVoice')
        txt = d.read_text('direct_url.json')
        return __import__('json').loads(txt) if txt else d.version
    except Exception:  # noqa: BLE001
        return None


def plan(work, n_pos, seed):
    """여섯 묶음 일감 — (묶음, 글, 참조, 씨앗). 검증 = n_pos/10(30 넘게) · 평가 = n_pos/5(50 넘게) [openWakeWord 예 = 10000 : 2000]."""
    tx = load_json(os.path.join(HERE, 'texts.json'))
    rng = random.Random(seed)
    sizes = {'train': n_pos, 'val': max(30, n_pos // 10), 'test': max(50, n_pos // 5)}
    lists = []
    for g, n in sizes.items():
        refs = wav_list(os.path.join(work, 'data', 'refs', g))
        if not refs:
            raise SystemExit('참조 목소리 없음: data/refs/%s' % g)
        for kind in ('pos', 'adv'):
            jobs = []
            for i in range(n):
                if kind == 'pos':
                    text = rng.choice(tx['positive'])
                else:
                    text = rng.choice(tx['adversarial'][rng.choice(['partial', 'near', 'phrases'])])
                jobs.append(('%s_%s' % (kind, g), text, refs[i % len(refs)], rng.randrange(1 << 30), rng.choice(tx['styles'])))
            lists.append(jobs)
    merged = []
    for jobs in lists:
        for i, j in enumerate(jobs):
            merged.append(((i + 0.5) / len(jobs), j))
    merged.sort(key=lambda p: p[0])
    return [j for _, j in merged], sizes


GROUPS = ('pos_train', 'adv_train', 'pos_val', 'adv_val', 'pos_test', 'adv_test')


def fingerprint(work, engine, n_pos, seed):
    """합성 결과를 가르는 입력 전부의 해시(16자) — 같으면 같은 소리가 나옴(엔진 판은 워크플로가 고정)."""
    h = hashlib.sha256()
    for n in ('tts.py', 'texts.json'):
        with open(os.path.join(HERE, n), 'rb') as f:
            h.update(n.encode() + hashlib.sha256(f.read()).digest())
    h.update(('%s|%d|%d' % (engine, n_pos, seed)).encode())
    for g in ('train', 'val', 'test'):
        for p in wav_list(os.path.join(work, 'data', 'refs', g)):
            with open(p, 'rb') as f:
                h.update(('%s/%s' % (g, os.path.basename(p))).encode() + hashlib.sha256(f.read()).digest())
    return h.hexdigest()[:16]


def check_cache(work, engine, n_pos, seed):
    """되살린 tts/ 를 그대로 써도 되나 — 0 = 됨 · 1 = 다시 합성."""
    root = os.path.join(work, 'tts')
    t = load_json(os.path.join(root, 'tts.json'), {})
    fp = fingerprint(work, engine, n_pos, seed)
    why = []
    if not t:
        why.append('tts.json 없음')
    else:
        if t.get('fingerprint') != fp:
            why.append('지문 다름 %s ≠ %s' % (t.get('fingerprint'), fp))
        if t.get('stopped_at') is not None:
            why.append('시간 한도에 걸린 판(%s)' % t.get('stopped_at'))
        if t.get('engine_used') != engine:
            why.append('엔진 떨어짐(%s)' % t.get('engine_used'))
        for g in GROUPS:
            made = t.get('sets', {}).get(g, {}).get('made', -1)
            have = len(wav_list(os.path.join(root, g)))
            if made != have or have == 0:
                why.append('%s 파일 %d ≠ %s' % (g, have, made))
    say('합성 캐시 확인', fp, '됨' if not why else '다시 합성', why)
    return 1 if why else 0


def state_dir(work):
    """자식들이 같이 쓰는 자리(표본 줄 · 엔진 상태 · 끊은 기록) — tts/ 밖(합성 캐시에 안 들어감)."""
    return os.path.join(work, 'tts_run')


def read_progress(sd):
    """자식들이 남긴 표본 줄 — 번호마다 마지막 줄 · 번호 차례 · 죽으며 잘린 줄은 버림."""
    recs = {}
    p = os.path.join(sd, 'progress.jsonl')
    if os.path.exists(p):
        with open(p, encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                recs[r['k']] = r
    return [recs[k] for k in sorted(recs)]


def tally(recs):
    """표본 줄 → 한 과정으로 돌린 것과 같은 셈(묶음 수 · 초 · 음색 바꿈)."""
    T = {'stat': {}, 'secs': [], 'audio_sec': 0.0, 'stopped': None, 'tb': [], 'tc': [], 'tv': set(), 'ok': 0, 'cf': 0}
    for r in recs:
        if r.get('stop'):
            T['stopped'] = r['k']
            break
        s = T['stat'].setdefault(r['g'], {'made': 0, 'drop_len': 0, 'fail': 0, 'voices': {}})
        if r['r'] == 'fail':
            s['fail'] += 1
            continue
        T['secs'].append(r['dt'])
        T['audio_sec'] += r['asec']
        if r['r'] == 'drop':
            s['drop_len'] += 1
        else:
            s['made'] += 1
            s['voices'][r['voice']] = s['voices'].get(r['voice'], 0) + 1
        if 'tb' in r:
            T['tb'].append(r['tb'])
        if 'tc' in r:
            T['tc'].append(r['tc'])
            T['ok'] += 1
        if 'cf' in r:
            T['cf'] += 1
        if 'tv' in r:
            T['tv'].add(r['tv'])
    return T


def make_engine(engine, threads, state=None):
    return {'voxcpm2': Vox, 'melo': Melo, 'fake': lambda t: Fake(),
            'melo_ov': lambda t: WithTone(Melo(t), t, state), 'fake_ov': lambda t: WithTone(Fake(), t, state)}[engine](threads)


def child(a, jobs):
    """자식 = --part-from 번부터 합성 · 다 하거나 시간 한도면 끝 코드 0 · 몫(--part-size) · 기억 문턱이면 RESTART(75)."""
    sd = state_dir(a.work)
    T = tally(read_progress(sd))
    stat, secs = T['stat'], T['secs']
    est = load_json(os.path.join(sd, 'engine.json'), {})
    eng = make_engine(a.engine, a.threads, {'fallback': est.get('fallback'), 'ok': T['ok'], 'fail': T['cf'], 'dir': sd})
    out_root = os.path.join(a.work, 'tts')
    k0 = a.part_from

    def save_state():
        ov = eng.info()['ov'] if hasattr(eng, 'info') else None
        save_json(os.path.join(sd, 'engine.json'), {'tone': hasattr(eng, 'info'), 'name': getattr(eng, 'name', a.engine),
                                                    'fallback': getattr(eng, 'fallback', None), 'ov': ov})

    def end(why, k, code):
        save_state()
        m, avail = mem_mb()
        with open(os.path.join(sd, 'parts.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps({'from': k0, 'to': k, 'why': why, 'mem_mb': m, 'avail_mb': avail, 'load_sec': getattr(eng, 'load_sec', 0)}) + '\n')
        if code == RESTART:
            say('합성 끊음(%s) — %d 까지 함 · 새 과정으로 %d 부터' % (why, k, k + 1), sysline(a.work))
        sys.exit(code)

    save_state()
    prog = open(os.path.join(sd, 'progress.jsonl'), 'a', encoding='utf-8')

    def put(rec):
        prog.write(json.dumps(rec, ensure_ascii=False) + '\n')
        prog.flush()

    mem0 = None
    n = 0
    fb = getattr(eng, 'fallback', None)
    for k in range(k0, len(jobs)):
        grp, text, ref, seed, style = jobs[k]
        if time.time() > a.deadline:
            put({'k': k, 'stop': 1})
            say('시간 한도 — %d / %d 에서 멈춤' % (k, len(jobs)))
            end('budget', k - 1, 0)
        s = stat.setdefault(grp, {'made': 0, 'drop_len': 0, 'fail': 0, 'voices': {}})
        t = time.time()
        try:
            say_text = (style + text) if a.engine == 'voxcpm2' else text
            w, sr = eng.generate(say_text, ref, seed)
        except Exception as e:  # noqa: BLE001
            s['fail'] += 1
            put({'k': k, 'g': grp, 'r': 'fail'})
            say('합성 실패', grp, type(e).__name__, str(e)[:300])
            if s['fail'] > 20 and s['made'] == 0:
                save_state()
                raise
        else:
            dt = time.time() - t
            x = trim(resample(w, sr))
            dur = len(x) / RATE
            secs.append(dt)
            rec = dict({'k': k, 'g': grp, 'dt': dt, 'asec': len(w) / sr}, **getattr(eng, 'last', {}))
            lo, hi = (0.25, 2.0) if grp.startswith('pos') else (0.12, 30.0)
            if not lo <= dur <= hi:
                s['drop_len'] += 1
                rec['r'] = 'drop'
            else:
                voice = 'base' if getattr(eng, 'voice', None) == 'base' else os.path.basename(ref)[:-4]  # 음색 바꿈이 떨어진 표본 = base
                write_wav(os.path.join(out_root, grp, '%05d_%s.wav' % (k, voice)), x)
                s['made'] += 1
                s['voices'][voice] = s['voices'].get(voice, 0) + 1
                rec.update(r='made', voice=voice)
            put(rec)
            del w, x
            if k < 3 or k % 25 == 0:
                say('합성', k, '/', len(jobs), grp, '%.1f초 걸림 · 소리 %.2f초' % (dt, dur), '· 평균 %.1f초/표본' % np.mean(secs), sysline(a.work))
        if getattr(eng, 'fallback', None) != fb:  # 떨어짐은 바로 남김(자식이 신호로 죽어도 다음 자식이 앎)
            fb = eng.fallback
            save_state()
        n += 1
        if k + 1 >= len(jobs):
            break
        m, avail = mem_mb()
        mem0 = m if mem0 is None else mem0
        if n >= a.part_size:
            end('part', k, RESTART)
        if m > max(a.max_mem_mb, mem0 + 1000):
            end('mem %dMB' % m, k, RESTART)
        if avail < a.min_avail_mb and m > mem0 + 500:
            end('avail %dMB' % avail, k, RESTART)
    end('done', len(jobs) - 1, 0)


def supervise(a):
    """어미 = 자식을 차례로 띄우고(끊기면 다음 표본부터) 표본 줄로 tts.json 을 지음."""
    clk = Clock(a.work, 'tts')
    fp = fingerprint(a.work, a.engine, a.n_pos, a.seed)
    jobs, sizes = plan(a.work, a.n_pos, a.seed)
    out_root = os.path.join(a.work, 'tts')
    for g in GROUPS:  # 지난 판 찌꺼기 0(캐시 확인 = 파일 수 · made 맞춤)
        for p in wav_list(os.path.join(out_root, g)):
            os.unlink(p)
    sd = state_dir(a.work)
    shutil.rmtree(sd, ignore_errors=True)
    os.makedirs(sd)
    deadline = time.time() + a.budget_min * 60
    cmd = [sys.executable] + (['-I'] if sys.flags.isolated else []) + [
        os.path.abspath(__file__), '--work', a.work, '--engine', a.engine, '--n-pos', str(a.n_pos), '--budget-min', repr(a.budget_min),
        '--threads', str(a.threads), '--seed', str(a.seed), '--part-size', str(a.part_size), '--max-mem-mb', str(a.max_mem_mb),
        '--min-avail-mb', str(a.min_avail_mb), '--deadline', repr(deadline)]
    k = 0
    crashes = 0
    while True:
        rc = subprocess.call(cmd + ['--part-from', str(k)])
        recs = read_progress(sd)
        nxt = recs[-1]['k'] + 1 if recs else 0
        if rc == 0:
            break
        if nxt > k and (rc == RESTART or (rc < 0 and crashes < 5)):
            if rc < 0:
                crashes += 1
                say('합성 자식이 신호 %d 로 죽음 — %d 부터 새 과정' % (-rc, nxt), sysline(a.work))
                with open(os.path.join(sd, 'parts.jsonl'), 'a', encoding='utf-8') as f:
                    f.write(json.dumps({'from': k, 'to': nxt - 1, 'why': 'signal %d' % -rc}) + '\n')
            k = nxt
            continue
        raise SystemExit('합성 자식 실패(끝 코드 %s · %d 번째 표본까지 함)' % (rc, nxt))
    T = tally(read_progress(sd))
    est = load_json(os.path.join(sd, 'engine.json'), {})
    with open(os.path.join(sd, 'parts.jsonl'), encoding='utf-8') as f:
        parts = [json.loads(line) for line in f if line.strip()]
    stat, secs = T['stat'], T['secs']
    info = {
        'engine': a.engine, 'fingerprint': fp, 'n_pos': a.n_pos, 'seed': a.seed, 'planned': sizes, 'jobs': len(jobs), 'stopped_at': T['stopped'], 'budget_min': a.budget_min,
        'sets': stat, 'sec_per_sample_mean': round(float(np.mean(secs)), 2) if secs else None,
        'sec_per_sample_p90': round(float(np.percentile(secs, 90)), 2) if secs else None,
        'rtf': round(float(np.sum(secs)) / max(T['audio_sec'], 1e-6), 2) if secs else None,
        'load_sec': parts[0].get('load_sec', 0) if parts else 0, 'threads': a.threads, 'cpu': platform.processor() or platform.machine(),
        'voices_n': {g: len(v['voices']) for g, v in stat.items()},
        'est_min_all_jobs': round(float(np.mean(secs)) * len(jobs) / 60, 1) if secs else None,
    }
    if est.get('tone'):
        ov = est.get('ov') or {'code': ov_code()}
        if 'target_voices' in ov:
            ov['target_voices'] = len(T['tv'])
        tb, tc = T['tb'], T['tc']
        info.update({'engine_used': est['name'] + ('_ov' if T['ok'] else ''), 'fallback': est.get('fallback'), 'converted': T['ok'], 'convert_fail': T['cf'],
                     'sec_base_mean': round(float(np.mean(tb)), 2) if tb else None,
                     'sec_convert_mean': round(float(np.mean(tc)), 2) if tc else None,
                     'sec_convert_p90': round(float(np.percentile(tc, 90)), 2) if tc else None, 'ov': ov})
    else:
        info['engine_used'] = a.engine
    save_json(os.path.join(out_root, 'tts.json'), info)
    clk.done(parts=len(parts), part_why=[p['why'] for p in parts][:60], **{k_: v for k_, v in info.items() if k_ not in ('sets', 'ov')})
    if stat.get('pos_train', {}).get('made', 0) < 20 or stat.get('pos_test', {}).get('made', 0) < 10:
        raise SystemExit('양성 표본이 너무 적음(학습 %s · 평가 %s) — tts.json 의 초/표본을 보고 n_pos · 한도를 고침'
                         % (stat.get('pos_train', {}).get('made', 0), stat.get('pos_test', {}).get('made', 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--engine', choices=['voxcpm2', 'melo', 'melo_ov', 'fake', 'fake_ov'], default='voxcpm2')
    ap.add_argument('--n-pos', type=int, default=300)
    ap.add_argument('--budget-min', type=float, default=200)
    ap.add_argument('--threads', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--part-size', type=int, default=200, help='자식 과정 하나가 만드는 표본 수(다 하면 새 과정)')
    ap.add_argument('--max-mem-mb', type=int, default=4500, help='자식이 쥔 기억(RSS+스왑) 문턱 — 넘으면 새 과정(첫 표본 + 1000 이 더 크면 그 값)')
    ap.add_argument('--min-avail-mb', type=int, default=600, help='머신 남은 기억 문턱(자식이 첫 표본보다 500MB 넘게 불었을 때만)')
    ap.add_argument('--part-from', type=int, help=argparse.SUPPRESS)
    ap.add_argument('--deadline', type=float, help=argparse.SUPPRESS)
    ap.add_argument('--fingerprint', action='store_true', help='지문만 찍고 끝(워크플로 캐시 열쇠)')
    ap.add_argument('--check-cache', action='store_true', help='되살린 tts/ 확인만(0 = 됨)')
    a = ap.parse_args()
    if a.fingerprint:
        print(fingerprint(a.work, a.engine, a.n_pos, a.seed))
        return
    if a.check_cache:
        sys.exit(check_cache(a.work, a.engine, a.n_pos, a.seed))
    if a.part_from is None:
        supervise(a)
    else:
        child(a, plan(a.work, a.n_pos, a.seed)[0])


if __name__ == '__main__':
    main()
