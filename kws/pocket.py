# 주머니 속 소리 꼴 — 천에 막힌 소리(높은 소리 깎임) + 옷 스치는 소리 + 걷는 소리(가만히 · 천천히 · 빨리).
#   막힘 = 한 단 낮은 소리 통과를 두 번(-12dB/옥타브 · 깎이는 자리 = 두께: 두꺼운 천 700Hz ~ 얇은 천 3500Hz) [판단 · 흔한 천 감쇠 꼴].
#   스침 = 진짜 옷 소리(fetch_cloth.py · CC0)가 있으면 반은 그것 · 나머지 = 셈으로 만든 띠 잡음(150 ~ 3500Hz 언저리)을 걸음마다 부풀림.
#   걷기 = 걸음 빠르기(천천히 1.3 ~ 1.7 · 빨리 1.9 ~ 2.8 번/초)에 맞춘 스침 + 낮은 쿵(40 ~ 220Hz) · 가만히 = 드문드문 한 번씩 스침.
#   쓰는 곳: features.py — 양성 · 헷갈릴 말의 주머니 벌(맨 소리 벌은 그대로 두고 따로 더함) · negative(스침만 · 막힌 말 · 음악) · 평가 pk_* 줄.
import os
import sys

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RATE, read_wav, wav_list, write_wav  # noqa: E402

FC = (700.0, 3500.0)              # 깎이는 자리(두께)
MOTIONS = ('still', 'slow', 'fast')
STEP_HZ = {'slow': (1.3, 1.7), 'fast': (1.9, 2.8)}
SNR_DB = {'still': (5.0, 30.0), 'slow': (-3.0, 20.0), 'fast': (-6.0, 15.0)}   # 학습: 막힌 말 ÷ 스침
LEVEL_DBFS = (-42.0, -20.0)       # 학습: 다 섞은 뒤 세기(RMS)
SRCS = ('pocket_rustle', 'pocket_mix')
# 평가: 막힌 뒤 말 세기 · 스침 세기(dBFS · 마이크에 닿은 값)
EVAL_SPEECH = {'near': -30.0, 'mid': -42.0, 'far': -52.0}
EVAL_RUSTLE = {'still': -60.0, 'slow': -48.0, 'fast': -42.0}
MIC_FLOOR = -68.0
AGC_TARGET, AGC_MAX = 1000.0 / 32768, 6.0   # 듣는 쪽의 느린 크기 맞춤(말소리 세기를 이 값까지 · 많아야 6배)


def db(v):
    return 10 ** (v / 20)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2) + 1e-20))


def body(x, frame=320):
    """말소리 몸 세기 — 20ms 칸 RMS 의 큰 쪽 30 % 평균(앞뒤 조용함을 뺌)."""
    n = len(x) // frame
    r = np.sort(np.sqrt(np.mean(np.asarray(x[:n * frame], np.float64).reshape(n, frame) ** 2, axis=1)))
    return float(np.mean(r[-max(1, int(n * 0.3)):])) if n else rms(x)


def muffle(x, fc):
    a = float(np.exp(-2 * np.pi * fc / RATE))
    y = lfilter([1 - a], [1, -a], np.asarray(x, np.float64))
    return lfilter([1 - a], [1, -a], y).astype(np.float32)


def band(w, lo, hi):
    return sosfilt(butter(2, [lo, min(hi, 7800)], 'band', fs=RATE, output='sos'), w)


class Cloth:
    """진짜 옷 소리 몫 하나(train · val · test) — 없으면 빈 것(셈으로 만든 스침만)."""

    def __init__(self, work, split):
        d = os.path.join(work, 'data_cloth', split)
        self.p = {k: wav_list(os.path.join(d, k)) for k in ('cloth', 'step')}
        self.cache = {}

    def take(self, kind, n, rng):
        ps = self.p[kind]
        if not ps:
            return None
        p = ps[int(rng.integers(len(ps)))]
        x = self.cache.get(p)
        if x is None:
            x = read_wav(p)
            x = x / (body(x) + 1e-9)
            self.cache[p] = x
        if len(x) < n:
            x = np.tile(x, n // len(x) + 2)
        o = int(rng.integers(0, len(x) - n + 1))
        return x[o:o + n]


def rustle(n, motion, rng, cloth=None):
    """스침 n 샘플(RMS 1) — motion 에 맞춘 부풀림."""
    t = np.arange(n) / RATE
    real = cloth.take('cloth', n, rng) if cloth and rng.random() < 0.5 else None
    base = real if real is not None else band(rng.standard_normal(n), rng.uniform(100, 300), rng.uniform(2000, 6000))
    base = base / (rms(base) + 1e-9)
    env = np.full(n, float(rng.uniform(0.05, 0.25)))
    out = np.zeros(n)
    if motion == 'still':
        at = np.sort(rng.uniform(0, n / RATE, rng.poisson(0.35 * n / RATE)))
    else:
        hz = rng.uniform(*STEP_HZ[motion])
        at = np.arange(rng.uniform(0, 1 / hz), n / RATE, 1 / hz)
        at = at + rng.normal(0, 0.04, len(at))
    thump = rng.uniform(0.0, 1.2) if motion != 'still' else 0.0
    for k, s in enumerate(at):
        w = rng.uniform(0.05, 0.16) if motion == 'fast' else rng.uniform(0.07, 0.25)
        amp = rng.uniform(0.5, 1.3) * (1.0 if k % 2 else rng.uniform(0.6, 1.0))
        i0, i1 = max(0, int((s - 4 * w) * RATE)), min(n, int((s + 4 * w) * RATE))
        if i1 <= i0:
            continue
        env[i0:i1] += amp * np.exp(-0.5 * ((t[i0:i1] - s) / w) ** 2)
        if thump > 0:
            i = max(0, int(s * RATE))
            m = min(3200, n - i)
            if m > 200:
                q = np.arange(m) / RATE
                out[i:i + m] += thump * amp * np.sin(2 * np.pi * rng.uniform(40, 220) * q) * np.exp(-q / rng.uniform(0.015, 0.06))
    out = out + base * env
    if motion != 'still' and cloth and rng.random() < 0.4:
        st = cloth.take('step', n, rng)
        if st is not None:
            out = out + muffle(st, rng.uniform(300, 1500)) * rng.uniform(0.3, 1.5)
    return (out / (rms(out) + 1e-9)).astype(np.float32)


def fit(x):
    p = float(np.max(np.abs(x))) if len(x) else 0.0
    return (x / p * 0.99 if p > 0.99 else x).astype(np.float32)


def train_clip(x, rng, cloth, bg=None):
    """학습 소리 하나(2초) → 주머니 벌. bg = 바깥 잡음 조각(같이 막힘)."""
    m = MOTIONS[int(rng.integers(3))]
    if bg is not None:
        x = x + bg * (body(x) / (rms(bg) * db(rng.uniform(5, 25))))
    fc = float(np.exp(rng.uniform(*np.log(FC))))
    y = muffle(x, fc)
    b = body(y)
    y = y + rustle(len(y), m, rng, cloth) * (b / db(rng.uniform(*SNR_DB[m])))
    y = y + rng.standard_normal(len(y)).astype(np.float32) * (b / db(rng.uniform(15, 40)))
    return fit(y * (db(rng.uniform(*LEVEL_DBFS)) / (rms(y) + 1e-9)))


def agc(x):
    """듣는 쪽의 느린 크기 맞춤을 소리 하나에 한 값으로(말소리 몸 세기 → 목표까지만 키움)."""
    g = min(max(AGC_TARGET / (body(x) + 1e-9), 1.0), AGC_MAX)
    return fit(x * g)


def eval_clip(x, motion, dist, rng, cloth, rir=None, reverberate=None):
    """평가 소리 3초 — 말 끝 2.0 ~ 2.8초 · 거리 = 막힌 뒤 말 세기(멀면 울림도) · 스침 세기는 거리와 상관없이 그대로."""
    n = 3 * RATE
    x = x[:int(1.9 * RATE)]
    end = int(rng.integers(int(2.0 * RATE), int(2.8 * RATE)))
    y = np.zeros(n, np.float32)
    y[max(0, end - len(x)):max(0, end - len(x)) + len(x)] = x
    if dist != 'near' and rir is not None:
        y = reverberate(y, rir)[0]
    y = muffle(y, float(np.exp(rng.uniform(*np.log((1000.0, 2500.0))))))
    y = y * (db(EVAL_SPEECH[dist]) / body(y))
    y = y + rustle(n, motion, rng, cloth) * db(EVAL_RUSTLE[motion] + rng.uniform(-3, 3))
    y = y + rng.standard_normal(n).astype(np.float32) * db(MIC_FLOOR)
    return agc(y.astype(np.float32))


EVAL_SETS = tuple(('pk_%s_%s' % (m, d), m, d) for m in MOTIONS for d in EVAL_SPEECH)


def negatives(work, split, hours, paths, seed, chunk_sec=60):
    """주머니 negative — pocket_rustle(스침 · 걷기만) · pocket_mix(고른 말 · 음악 · 잡음을 막고 스침을 더함). hours = {갈래: 시간}."""
    import shutil
    cloth = Cloth(work, split)
    made = {}
    for si, src in enumerate(SRCS):
        d = os.path.join(work, 'negsel', split, src)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        n = int(np.ceil(hours.get(src, 0) * 3600 / chunk_sec)) if (src == 'pocket_rustle' or paths) else 0
        for k in range(n):
            rng = np.random.default_rng([seed, si, k])
            L = chunk_sec * RATE
            m = MOTIONS[k % 3]
            r = rustle(L, m, rng, cloth)
            if src == 'pocket_mix':
                x = read_wav(paths[int(rng.integers(len(paths)))])
                x = np.tile(x, L // max(1, len(x)) + 1)[:L]
                x = muffle(x, float(np.exp(rng.uniform(*np.log(FC)))))
                b = body(x)
                y = x + r * (b / db(rng.uniform(*SNR_DB[m]))) if b > 1e-7 else r
            else:
                y = r + rng.standard_normal(L) * db(rng.uniform(-40, -15))
            y = np.asarray(y, np.float32)
            write_wav(os.path.join(d, '%s_%05d.wav' % (m, k)), fit(y * (db(rng.uniform(*LEVEL_DBFS)) / (rms(y) + 1e-9))))
        made[src] = {'files': n, 'hours': round(n * chunk_sec / 3600, 3)}
    made['real'] = {k: len(v) for k, v in cloth.p.items()}
    return made
