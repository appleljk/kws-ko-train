# negative 고르기 — 받은 풀(data/ · fetch_data.py)에서 학습 · 검증 · 평가 negative 를 몫 나눔대로 고르고, 모자란 학습 몫은 증강으로 불림.
#   까닭: 자료 캐시 = neg_hours 와 무관한 풀 한 벌 → neg_hours 를 바꿔도 다시 안 받고 여기서 고름.
#   학습 몫 나눔 [판단] = 한국어 25 · MUSAN 말 10 · 음악 35 · 잡음 30 %(--mix · 헛깸이 많은 음악 · 잡음을 크게).
#     검증(fp/시간 · 모델 고름) = neg_hours/7 을 같은 비로 검증 몫에서(증강 0) · 평가 = --eval-hours 를 한국어 40 · 나머지 20 % 로 평가 몫에서(증강 0).
#   MUSAN 잡음은 통틀어 약 6시간(학습 몫 55 % ≈ 3시간) — 몫이 풀을 넘으면 있는 만큼 + 증강 변형으로 채움(진짜의 --aug-max 배까지 · 넘으면 그만큼 모자람으로 적음):
#     변형 하나 = 같은 몫(학습) 파일 하나에 빠르기 0.8 ~ 1.25(높낮이 같이 바뀜) · 크기 -35 ~ +3dB · 반은 다른 학습 몫 잡음 · 음악 조각을 0 ~ 12dB 아래로 섞음.
#     openWakeWord 는 negative(ACAV100M 특징)를 증강하지 않음(자료가 수천 시간) — 여기는 몇 시간뿐이라 늘림 [판단].
#   양성 증강 배경(features.py) = MUSAN noise · music 의 배경 몫(bg) 만 · 여기 negative = 학습 몫 만 → 같은 파일이 양성 배경과 negative 에 같이 안 듦(plan.bg_overlap = 0).
#   크기 · 울림: 양성 · 헷갈릴 말 증강 Gain = LEVEL_DB(-35 ~ 0dB · features.py) →
#     학습 negative 도 파일마다 같은 범위의 크기(파일 이름 해시로 고정)로 줄여 씀 = 「작으면 양성」 으로 배우지 않게(크기에 답 정보 0).
#     양성 울림 p0.7(features.py) → 학습 negative 말(한국어 · MUSAN 말)도 NEG_REVERB_P 만큼 학습 몫 RIR 로 울림 = 「울리면 양성」 막음 [판단 · openWakeWord 에 없음].
#     검증 · 평가 negative = 그대로(증강 0) · 변형의 크기도 같은 범위(LEVEL_DB 아래끝 ~ +3dB).
#   쓰는 곳: features.py 가 부름(import) · 시험: python kws/neg_select.py --work <작업 폴더> --neg-hours 2 (selftest 가 부름)
#   결과: <작업 폴더>/negsel/<train|val|test>/<갈래>/*.wav(검증 · 평가 = 풀 파일 굳은 연결 · 학습 = 크기 바꾼 새 파일(디스크 ≈ neg_hours × 0.115GB) · 변형은 새 파일) + negsel/plan.json
import argparse
import os
import shutil
import sys
import wave
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RATE, Clock, bucket, read_wav, save_json, say, sysline, wav_list, write_wav  # noqa: E402

SRCS = ('ko', 'musan_speech', 'musan_music', 'musan_noise')
MIX_TRAIN = 'ko:0.25,musan_speech:0.10,musan_music:0.35,musan_noise:0.30'
MIX_EVAL = 'ko:0.4,musan_speech:0.2,musan_music:0.2,musan_noise:0.2'
AUG_SRCS = ('musan_music', 'musan_noise')   # 기본 증강 갈래(모자란 곳) — --aug-srcs
LEVEL_DB = (-35.0, 0.0)   # 양성 · 헷갈릴 말 Gain(features.make_aug) = 학습 negative 크기 — 둘이 같은 범위여야 크기가 답을 안 알려 줌
NEG_REVERB_P = 0.3        # 학습 negative 말(REVERB_SRCS) 파일 가운데 울림 거는 몫 [판단]
REVERB_SRCS = ('ko', 'musan_speech')


def parse_mix(text):
    m = {k: float(v) for k, v in (x.split(':') for x in text.split(','))}
    bad = set(m) - set(SRCS)
    if bad:
        raise SystemExit('모르는 갈래 %s' % sorted(bad))
    s = sum(m.values())
    return {k: v / s for k, v in m.items()}


def wav_sec(p):
    with wave.open(p, 'rb') as w:
        return w.getnframes() / float(w.getframerate())


def pool(work, split):
    d = os.path.join(work, 'data')
    out = {'ko': wav_list(os.path.join(d, 'neg', split))}
    for cat in ('speech', 'music', 'noise'):
        out['musan_' + cat] = wav_list(os.path.join(d, 'musan', cat, split))
    return out


def bg_paths(work, split='bg'):
    """양성 증강 배경 — noise · music 배경 몫. 없으면 학습 몫으로 떨어짐(겹침 = plan 에 적음)."""
    d = os.path.join(work, 'data', 'musan')
    got = wav_list(os.path.join(d, 'noise', split)) + wav_list(os.path.join(d, 'music', split))
    if got:
        return got, split
    sp = 'train' if split == 'bg' else split
    return wav_list(os.path.join(d, 'noise', sp)) + wav_list(os.path.join(d, 'music', sp)), sp


def pick(paths, target, salt):
    """파일 이름 해시 차례(돌릴 때마다 같음)로 target 초가 찰 때까지 · 마지막 파일 하나만큼 넘을 수 있음."""
    order = sorted(paths, key=lambda p: (bucket(salt + os.path.basename(p), 1 << 30), p))
    got, sec = [], 0.0
    for p in order:
        if sec >= target:
            break
        got.append(p)
        sec += wav_sec(p)
    return got, sec


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def variant(x, partners, rng):
    """증강 변형 하나 — 빠르기 · 크기 · (반은) 다른 조각 섞기. 뜻 = 같은 소리 갈래의 새 꼴."""
    s = Fraction(float(rng.uniform(0.8, 1.25))).limit_denominator(16)
    if s != 1:
        from scipy.signal import resample_poly
        x = resample_poly(x, s.denominator, s.numerator).astype(np.float32)
    if partners and rng.random() < 0.5:
        y = read_wav(partners[int(rng.integers(len(partners)))])
        if len(y) < len(x):
            y = np.tile(y, len(x) // max(1, len(y)) + 1)
        o = int(rng.integers(0, len(y) - len(x) + 1))
        y = y[o:o + len(x)]
        px = np.sqrt(np.mean(x ** 2) + 1e-12)
        py = np.sqrt(np.mean(y ** 2) + 1e-12)
        x = x + y * (px / (py * 10 ** (float(rng.uniform(0, 12)) / 20)))
    x = x * 10 ** (float(rng.uniform(LEVEL_DB[0], LEVEL_DB[1] + 3)) / 20)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return (x / peak * 0.99 if peak > 0.99 else x).astype(np.float32)


def leveled(src, dst, rirs, reverb, key):
    """학습 negative 한 파일 — 크기 LEVEL_DB 안(이름 해시로 고정 = 돌릴 때마다 같음) · reverb 면 학습 몫 RIR 로 울림. 돌려줌 = (dB, 울림 RIR 이름 | None)."""
    rng = np.random.default_rng([bucket('level/' + key, 1 << 30)])
    db = float(rng.uniform(*LEVEL_DB))
    x = read_wav(src)
    rp = None
    if reverb and rirs and rng.random() < NEG_REVERB_P and len(x) > 0:
        from features import reverberate  # 늦게 부름(features 가 이 파일을 부름)
        rp = rirs[int(rng.integers(len(rirs)))]
        x = reverberate(x, read_wav(rp))[0]
    x = x * 10 ** (db / 20)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    write_wav(dst, (x / peak * 0.99 if peak > 0.99 else x).astype(np.float32))
    return db, (os.path.basename(rp) if rp else None)


def fill(chosen, need, partners, out_dir, aug_max, real, seed):
    """모자란 need 초를 chosen 의 변형으로 채움 — 변형 합 ≤ (aug_max - 1) × 진짜 초."""
    cap = max(0.0, (aug_max - 1.0) * real)
    goal = min(need, cap)
    made, sec, k = 0, 0.0, 0
    if not chosen or goal <= 0:
        return made, sec
    while sec < goal:
        src = chosen[k % len(chosen)]
        rng = np.random.default_rng([seed, k, bucket(os.path.basename(src), 1 << 30)])
        x = variant(read_wav(src), [p for p in partners if p != src], rng)
        write_wav(os.path.join(out_dir, 'aug%05d__%s' % (k, os.path.basename(src))), x)
        sec += len(x) / RATE
        made += 1
        k += 1
    return made, sec


def select(work, neg_hours, eval_hours, mix=MIX_TRAIN, eval_mix=MIX_EVAL, aug_max=3.0, aug_srcs=AUG_SRCS, seed=11):
    clk = Clock(work, 'neg_select')
    out = os.path.join(work, 'negsel')
    shutil.rmtree(out, ignore_errors=True)
    mix, eval_mix = parse_mix(mix), parse_mix(eval_mix)
    plan = {'neg_hours': neg_hours, 'eval_hours': eval_hours, 'mix': mix, 'eval_mix': eval_mix, 'aug_max': aug_max, 'aug_srcs': list(aug_srcs), 'splits': {},
            'level_db': list(LEVEL_DB), 'neg_reverb_p': NEG_REVERB_P, 'reverb_srcs': list(REVERB_SRCS)}
    rirs = wav_list(os.path.join(work, 'data', 'rir', 'train'))
    partners = pool(work, 'train')
    partners = partners['musan_noise'] + partners['musan_music']
    for split, hours, m, aug in (('train', neg_hours, mix, True), ('val', neg_hours / 7, mix, False), ('test', eval_hours, eval_mix, False)):
        pl = pool(work, split)
        rows = {}
        for src in SRCS:
            target = hours * 3600 * m.get(src, 0.0)
            chosen, real = pick(pl[src], target, '%s/%s/' % (split, src)) if target > 0 else ([], 0.0)
            d = os.path.join(out, split, src)
            os.makedirs(d, exist_ok=True)
            lv = []
            for p in chosen:
                if aug:  # 학습 몫 = 크기(· 말이면 울림) 바꾼 새 파일 · 검증 · 평가 = 굳은 연결(그대로)
                    lv.append(leveled(p, os.path.join(d, os.path.basename(p)), rirs, src in REVERB_SRCS, '%s/%s' % (src, os.path.basename(p))))
                else:
                    link(p, os.path.join(d, os.path.basename(p)))
            made, asec = 0, 0.0
            if aug and src in aug_srcs and real < target:
                made, asec = fill(chosen, target - real, partners, d, aug_max, real, seed)
            rows[src] = {'target_h': round(target / 3600, 3), 'pool_files': len(pl[src]), 'files': len(chosen), 'real_h': round(real / 3600, 3),
                         'aug_files': made, 'aug_h': round(asec / 3600, 3), 'short_h': round(max(0.0, target - real - asec) / 3600, 3)}
            if lv:
                dbs = [v[0] for v in lv]
                rows[src].update(level_db_min=round(min(dbs), 1), level_db_max=round(max(dbs), 1), level_db_mean=round(float(np.mean(dbs)), 1),
                                 reverb_files=sum(1 for v in lv if v[1]))
            say('negative', split, src, rows[src])
        plan['splits'][split] = rows
    bg, bg_split = bg_paths(work)
    neg_train = {os.path.basename(p) for src in SRCS for p in wav_list(os.path.join(out, 'train', src))}
    plan['bg'] = {'split': bg_split, 'files': len(bg), 'hours': round(sum(wav_sec(p) for p in bg) / 3600, 3)}
    plan['bg_overlap'] = len({os.path.basename(p) for p in bg} & {n.split('__', 1)[1] if n.startswith('aug') else n for n in neg_train})
    save_json(os.path.join(out, 'plan.json'), plan)
    clk.done(bg=plan['bg'], bg_overlap=plan['bg_overlap'], sys=sysline(work))
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--neg-hours', type=float, default=2.0)
    ap.add_argument('--eval-hours', type=float, default=4.0)
    ap.add_argument('--mix', default=MIX_TRAIN)
    ap.add_argument('--eval-mix', default=MIX_EVAL)
    ap.add_argument('--aug-max', type=float, default=3.0)
    ap.add_argument('--aug-srcs', default=','.join(AUG_SRCS))
    a = ap.parse_args()
    select(a.work, a.neg_hours, a.eval_hours, a.mix, a.eval_mix, a.aug_max, tuple(x for x in a.aug_srcs.split(',') if x))


if __name__ == '__main__':
    main()
