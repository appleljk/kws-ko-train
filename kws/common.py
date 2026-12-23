# 부르는 말 분류기 학습 — 대본들이 같이 쓰는 값 · 작은 도구.
#   돌림 = .github/workflows/train.yml(손으로만) · 자료 없이 길만 볼 때 = fake_data.py · selftest.py.
#   본보기 = openWakeWord(github.com/dscripka/openWakeWord · 코드 Apache-2.0 · 읽은 판 368c037) openwakeword/train.py · data.py · utils.py
#     — 구조 · 증강 · 학습 값은 그 파일:줄을 각 대본 머리에 적음. 사전 학습 모델 · ACAV100M 특징(CC BY-NC-SA)은 안 씀.
#   임베딩 = assets/speech_embedding.tflite(make_embedding.py 가 공개 원본에서 만듦) · 창 · 걸음 · /32768 = embed_dump.py.
#   소리 · 받은 자료 = 작업 폴더만 · artifact · 저장소 0.
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EMBED_TFLITE = os.path.join(ROOT, 'assets', 'speech_embedding.tflite')
EMBED_DUMP = os.path.join(HERE, 'embed_dump.py')
RATE = 16000
WINDOW = 12400   # openWakeWord 76 멜 칸(utils.py:225 · 75 × 160 + 400 = 12400 샘플 · 775ms)
STEP = 1280      # openWakeWord 8 멜 칸(utils.py:225 step_size=8 · 80ms)
DIM = 96
CLIP_LEN = 32000  # openWakeWord train.py:754-758 total_length = 중간 길이 + 0.75초 · 32000 아래면 32000(2초) → 임베딩 16칸
N_FRAMES = (CLIP_LEN - WINDOW) // STEP + 1  # = 16 = openWakeWord 입력 (16, 96)
EVAL_LEN = 48000  # 평가 소리 3초(앞뒤에 다른 소리 · 창을 밀며 봄) → 28칸 · 창 13개


def frames_for(samples):
    return 0 if samples < WINDOW else (samples - WINDOW) // STEP + 1


def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def disk_free_gb(path):
    p = os.path.abspath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free / 1e9


def peak_rss_mb():
    """이 과정의 최대 RSS(MB) — Linux ru_maxrss = KB."""
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def sysline(path='.'):
    """진행 줄에 붙이는 기억 · 디스크 한 줄(러너가 말없이 내려가도 단계 기록에 꼭대기가 남게)."""
    mem = {}
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                k, v = line.split(':', 1)
                mem[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return '[기억 남음 %sMB · 스왑 씀 %sMB · 최대RSS %sMB · 디스크 남음 %.1fGB]' % (
        mem.get('MemAvailable', '?'), (mem['SwapTotal'] - mem['SwapFree']) if 'SwapTotal' in mem else '?', peak_rss_mb(), disk_free_gb(path))


class Clock:
    """단계마다 걸린 시간 — 로그 한 줄 + times/<단계>.json(작업 폴더 · 단계마다 한 장)."""

    def __init__(self, work, name):
        self.path = os.path.join(work, 'times', name + '.json')
        self.name = name
        self.t0 = time.time()
        say('== 시작', name)

    def done(self, **extra):
        sec = round(time.time() - self.t0, 1)
        save_json(self.path, dict(sec=sec, **extra))
        say('== 끝', self.name, sec, '초', extra if extra else '')
        return sec


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def bucket(key, n=100):
    """이름 → 0..n-1 고정 나눔(나눔이 돌릴 때마다 같게)."""
    return int(hashlib.sha1(key.encode('utf-8')).hexdigest()[:8], 16) % n


def read_wav(path):
    """16kHz · 한 줄 · 16비트 wav → float32(-1 ~ 1)."""
    with wave.open(path, 'rb') as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError('16kHz · 한 줄 · 16비트 wav 만: ' + path)
        return np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768.0


def write_wav(path, x):
    """float(-1 ~ 1) 또는 int16 → 16kHz 한 줄 16비트 wav(넘침은 자름)."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    if x.dtype != np.int16:
        x = (np.clip(x, -1.0, 1.0) * 32767).astype('<i2')
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(x.astype('<i2').tobytes())


def wav_list(d):
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, n) for n in os.listdir(d) if n.endswith('.wav'))


def embed_dir(src, dst, jobs=1):
    """폴더의 wav 마다 임베딩(.emb = float32 · [칸, 96]) — embed_dump.py 를 부름.
    jobs > 1 = 파일을 몇 묶음으로 나눠 동시에(러너 코어 수)."""
    names = [n for n in sorted(os.listdir(src)) if n.endswith('.wav')]
    os.makedirs(dst, exist_ok=True)
    if not names:
        return {}
    jobs = max(1, min(jobs, len(names)))
    parts = []
    if jobs == 1:
        parts = [src]
    else:
        for j in range(jobs):
            p = os.path.join(src, '.part%d' % j)
            os.makedirs(p, exist_ok=True)
            for n in names[j::jobs]:
                tgt = os.path.join(p, n)
                if not os.path.exists(tgt):
                    os.link(os.path.join(src, n), tgt)
            parts.append(p)
    procs = [subprocess.Popen([sys.executable, '-I', EMBED_DUMP, EMBED_TFLITE, p, dst, str(WINDOW), str(STEP)],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for p in parts]
    for p in procs:
        out, _ = p.communicate()
        if p.returncode != 0:
            raise RuntimeError('embed_dump 실패: ' + out[-2000:])
    if jobs > 1:
        for p in parts:
            for n in os.listdir(p):
                os.unlink(os.path.join(p, n))
            os.rmdir(p)
    res = {}
    for n in names:
        e = np.fromfile(os.path.join(dst, n[:-4] + '.emb'), dtype='<f4')
        res[n[:-4]] = e.reshape(-1, DIM)
    return res


def windows(stream, n=N_FRAMES, stride=1):
    """[T, 96] 이어진 임베딩 → [M, n, 96] 창(openWakeWord train.py:875 fp 검증 = stride 1 · :833 학습 negative = stride n)."""
    if stream.shape[0] < n:
        return np.zeros((0, n, DIM), np.float32)
    idx = np.arange(0, stream.shape[0] - n + 1, stride)
    return np.stack([stream[i:i + n] for i in idx]).astype(np.float32)
