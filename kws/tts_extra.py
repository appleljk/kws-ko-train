# 둘째 합성기 — eSpeak NG 한국어 목소리 여럿으로 부르는 말 · 헷갈릴 말을 조금 더 만듦(첫 합성기 하나의 말투만 외우지 않게).
#   글 = texts.json 그대로 · 빠르기 115 ~ 175 · 높이 35 ~ 65 흔듦. 목소리는 셋으로 나눔(학습 · 검증 · 남겨 둠) — 남겨 둔 목소리는 어디에도 안 씀(--list 로 봄).
#   평가 소리(tts/pos_test · adv_test)는 안 건드림 = 다른 판과 같은 재료로 견줌. 소리는 작업 폴더 tts2/ 에만.
#   eSpeak NG = GPL-3.0(이 저장소에 안 담음 · 만들 때 도구로만 · espeakng-loader 0.2.4 로 받음).
#   부름: python kws/tts_extra.py --work <작업 폴더> --n 400
import argparse
import ctypes as C
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RATE, Clock, say, write_wav  # noqa: E402

VOICES = ('f1 f2 f3 f4 f5 m1 m2 m3 m4 m5 m6 m7 m8 Alex Alicia Andrea Andy Annie Denis Diogo Gene Henrique Hugo Jacky Lee Marco Mario Michael Nguyen '
          'Reed adam anika announcer antonio aunty belinda benjamin boris david ed edward grandma grandpa iven kaukovalta linda marcelo max michel miguel '
          'pablo paul pedro quincy rob robert sandro shelby steph travis victor zac').split()


def split():
    """짝수 자리 = 배움(그 가운데 다섯에 하나는 검증) · 홀수 자리 = 남겨 둠."""
    a = VOICES[::2]
    return {'train': [v for i, v in enumerate(a) if i % 5 != 4], 'val': a[4::5], 'held': VOICES[1::2]}


class Speaker:
    def __init__(self):
        import espeakng_loader as el
        self.L = L = C.CDLL(el.get_library_path())
        L.espeak_Initialize.argtypes = [C.c_int, C.c_int, C.c_char_p, C.c_int]
        self.sr = L.espeak_Initialize(1, 0, el.get_data_path().encode(), 0)
        self.buf = []

        def got(w, n, _e):
            if w and n > 0:
                self.buf.append(np.ctypeslib.as_array(w, (n,)).copy())
            return 0
        self.cb = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.c_void_p)(got)
        L.espeak_SetSynthCallback(self.cb)
        L.espeak_Synth.argtypes = [C.c_char_p, C.c_size_t, C.c_uint, C.c_int, C.c_uint, C.c_uint, C.c_void_p, C.c_void_p]

    def __call__(self, text, voice, rate, pitch):
        from math import gcd
        from scipy.signal import resample_poly
        if self.L.espeak_SetVoiceByName(('ko+' + voice).encode()) != 0:
            return None
        for k, v in ((1, rate), (2, 100), (3, pitch), (4, 50)):
            self.L.espeak_SetParameter(k, int(v), 0)
        self.buf.clear()
        b = text.encode() + b'\0'
        self.L.espeak_Synth(b, len(b), 0, 0, 0, 1, None, None)
        self.L.espeak_Synchronize()
        if not self.buf:
            return None
        g = gcd(RATE, self.sr)
        x = resample_poly(np.concatenate(self.buf).astype(np.float32) / 32768, RATE // g, self.sr // g).astype(np.float32)
        m = np.abs(x).max()
        i = np.where(np.abs(x) > m * 0.01)[0]
        return x[i[0]:i[-1] + 1] / m * 0.3 if m > 0 and len(i) > RATE // 20 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work')
    ap.add_argument('--n', type=int, default=400, help='학습 부르는 말 수(헷갈릴 말도 같은 수 · 검증 = 1/10)')
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    sp = split()
    if a.list:
        print(json.dumps(sp))
        return
    clk = Clock(a.work, 'tts_extra')
    tx = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'texts.json'), encoding='utf-8'))
    kinds = list(tx['adversarial'].values())
    r = np.random.default_rng(a.seed)
    s = Speaker()
    made = {}
    for part, n in (('train', a.n), ('val', max(1, a.n // 10))):
        for grp in ('pos', 'adv'):
            d = os.path.join(a.work, 'tts2', '%s_%s' % (grp, part))
            shutil.rmtree(d, ignore_errors=True)
            k = 0
            for i in range(n):
                pool = tx['positive'] if grp == 'pos' else kinds[i % len(kinds)]
                x = s(str(r.choice(pool)), sp[part][i % len(sp[part])], r.integers(115, 176), r.integers(35, 66))
                if x is not None:
                    write_wav(os.path.join(d, '%05d.wav' % k), x)
                    k += 1
            made['%s_%s' % (grp, part)] = k
    say('둘째 합성기', made)
    if min(made.values()) == 0:
        raise SystemExit('소리가 하나도 안 나온 묶음이 있음')
    clk.done(made=made, voices=sp)


if __name__ == '__main__':
    main()
