# 증강 + 임베딩 — 합성 소리 · negative 를 분류기 입력(임베딩 16칸 × 96)으로.
#   증강 = openWakeWord openwakeword/data.py augment_clips(558-697) 를 같은 라이브러리 · 같은 값으로 옮김:
#     자리 잡기 create_fixed_size_clip(700-729): 2초(32000) 안 오른쪽 끝 맞춤 · 끝 뒤 0 ~ 200ms 흔듦
#     1차(소리마다 · audiomentations 0.33): SevenBandParametricEQ ±6dB p0.25 · TanhDistortion 0.0001 ~ 0.10 p0.25
#     2차(16개 묶음마다 · torch-audiomentations 0.11): PitchShift ±3 반음 p0.25 · BandStopFilter p0.25 · AddColoredNoise SNR 10 ~ 30dB f_decay -1 ~ 2 p0.25 ·
#        AddBackgroundNoise SNR -10 ~ 15dB p0.75(배경 = MUSAN noise · music 배경 몫(bg) — negative 학습 몫과 안 겹침 · neg_select.bg_paths) ·
#        Gain p1.0 = neg_select.LEVEL_DB -35 ~ 0dB(openWakeWord = 기본 -18 ~ 0). 까닭: 멀리서 · 작은 목소리도 배우게 ·
#          평가 q30(-30dB)보다 조금 더 아래까지 배우되 -35 밑(16비트 바닥 · 마이크 바닥 잡음 쪽)은 안 감 · 학습 negative 도 같은 범위로 줄임(neg_select) = 크기가 답을 안 알려 줌 [판단]
#     울림(묶음에 RIR 하나 · speechbrain reverberate(rescale_amp="avg") 를 numpy 로 옮김 · Apache-2.0) — p0.5 → REVERB_P 0.7 ·
#       그 가운데 FAR_P 0.5 = 「먼 말」: 큰 방(largeroom) RIR + 곧은 소리(가장 큰 값 ±2.5ms) FAR_CUT_DB 0 ~ 15dB 줄임(멀수록 직접음 / 울림 비가 낮음) [판단 · openWakeWord 에 없음]
#     묶음 크기 16(examples/custom_model.yml augmentation_batch_size) · 되풀이(augmentation_rounds) 기본 1.
#   negative(일반) = openWakeWord ACAV100M 특징 자리(train.py:829-836 16칸 창으로 자름) — 여기 = Zeroth 낭독 + MUSAN 말 · 음악 · 잡음
#     몫 = neg_select.py 가 풀에서 --neg-hours 만큼 고름(모자란 음악 · 잡음은 변형으로 늘림 · 나머지 증강 0 = openWakeWord 와 같음).
#     자료가 적어(수천 시간 → 몇 시간) 창을 8칸씩 겹쳐 자름 [판단 · openWakeWord = 16칸 안 겹침] · 창은 디스크(npy memmap)에 바로 씀(기억 = 한 벌).
#     학습 negative 이어진 임베딩(neg_train_stream.npy · starts)도 남김 = train.py hard negative 뽑기가 1칸씩 민 창 전부를 훑음.
#   검증 fp = train.py:875 와 같이 1칸씩 민 창 · 평가 = 3초 소리(앞뒤 다른 소리)를 1칸씩 밀며 가장 큰 점수.
#   임베딩 = common.embed_dir(= embed_dump.py · 창 12400 · 걸음 1280 · /32768).
#   부름: python kws/features.py --work <작업 폴더> --neg-hours 2 --eval-hours 4 [--rounds 1]
import argparse
import os
import random
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CLIP_LEN, DIM, EVAL_LEN, N_FRAMES, RATE, Clock, embed_dir, frames_for, read_wav, save_json,  # noqa: E402
                    say, sysline, wav_list, windows, write_wav)
import neg_select  # noqa: E402
import pocket  # noqa: E402

REVERB_P = 0.7            # 학습 증강 울림 확률(묶음마다 · openWakeWord 0.5)
FAR_P = 0.5               # 울림 건 묶음 가운데 「먼 말」(큰 방 + 곧은 소리 줄임)
FAR_CUT_DB = (0.0, 15.0)  # 학습 먼 말 곧은 소리 줄임
EVAL_FAR_CUT_DB = 10.0    # 평가 far 줄 곧은 소리 줄임(학습 범위 안 · 고정)
DIRECT_MS = 2.5           # 곧은 소리 자리 = 가장 큰 값 ±2.5ms(DRR 재는 흔한 창)
# 평가 묶음 = (이름 · SNR(None = 잡음 없음) · 크기 dB(섞은 뒤 통째 = SNR 그대로 · 절대 크기만) · 먼 말(큰 방 RIR 반드시 + 곧은 소리 줄임))
#   앞 넷 = 조용 · SNR · q20 · q30 · far = 작은 · 먼 소리
EVAL_SETS = (('clean', None, 0.0, False), ('10dB', 10.0, 0.0, False), ('5dB', 5.0, 0.0, False), ('0dB', 0.0, 0.0, False),
             ('q20', None, -20.0, False), ('q30', None, -30.0, False), ('q20_10dB', 10.0, -20.0, False), ('q30_10dB', 10.0, -30.0, False),
             ('far', None, 0.0, True), ('far_10dB', 10.0, 0.0, True))


def fixed_size(x, n, rng, end_jitter=0.200):
    """openWakeWord data.py create_fixed_size_clip(700-729) — 0 채운 n 샘플 안에 끝을 오른쪽(0 ~ 200ms 앞)에 맞춤 · 길면 앞이나 뒤 n."""
    dat = np.zeros(n, np.float32)
    jit = int(rng.uniform(0, end_jitter) * RATE)
    start = max(0, n - (len(x) + jit))
    if len(x) > n:
        return (x[:n] if rng.random() >= 0.5 else x[-n:]).astype(np.float32)
    dat[start:start + len(x)] = x
    return dat


def reverberate(batch, rir):
    """speechbrain processing/signal_processing.py reverberate(rescale_amp="avg") 를 numpy 로 — 곧은 길(가장 큰 값) 자리로 돌린 RIR 과 FFT 원형 합성곱 · 평균 크기 되돌림."""
    batch = np.atleast_2d(batch).astype(np.float64)
    T = batch.shape[1]
    amp = np.mean(np.abs(batch), axis=1, keepdims=True)
    k = rir[:T].astype(np.float64)
    idx = int(np.argmax(np.abs(k)))
    kern = np.concatenate([k[idx:], np.zeros(T - len(k)), k[:idx]])
    out = np.fft.irfft(np.fft.rfft(batch, axis=1) * np.fft.rfft(kern)[None], n=T, axis=1)
    out = out / (np.mean(np.abs(out), axis=1, keepdims=True) + 1e-14) * amp
    return out.astype(np.float32)


def far_rir(rir, cut_db):
    """먼 말 꼴 — 곧은 소리(가장 큰 값 ±DIRECT_MS)만 cut_db 줄임 = 직접음 / 울림 비(DRR)를 낮춤(소리원이 멀어진 꼴) · 울림 꼬리는 그대로."""
    k = np.array(rir, dtype=np.float32, copy=True)
    if not len(k) or cut_db <= 0:
        return k
    i = int(np.argmax(np.abs(k)))
    w = int(DIRECT_MS * RATE / 1000)
    k[max(0, i - w):i + w + 1] *= 10 ** (-cut_db / 20)
    return k


def far_paths(paths):
    """큰 방 RIR(fetch_data 이름 = largeroom_*) — 없으면 빈 목록."""
    return [p for p in paths if os.path.basename(p).startswith('largeroom_')]


def make_aug(bg_paths):
    import audiomentations as am
    import torch_audiomentations as ta
    aug1 = am.Compose([
        am.SevenBandParametricEQ(min_gain_db=-6, max_gain_db=6, p=0.25),
        am.TanhDistortion(min_distortion=0.0001, max_distortion=0.10, p=0.25),
    ])
    parts = [
        ta.PitchShift(min_transpose_semitones=-3, max_transpose_semitones=3, p=0.25, sample_rate=RATE, mode='per_batch', output_type='dict'),
        ta.BandStopFilter(p=0.25, mode='per_batch', output_type='dict'),
        ta.AddColoredNoise(min_snr_in_db=10, max_snr_in_db=30, min_f_decay=-1, max_f_decay=2, p=0.25, mode='per_batch', output_type='dict'),
    ]
    if bg_paths:
        parts.append(ta.AddBackgroundNoise(p=0.75, background_paths=bg_paths, min_snr_in_db=-10, max_snr_in_db=15, mode='per_batch',
                                           output_type='dict'))
    parts.append(ta.Gain(min_gain_in_db=neg_select.LEVEL_DB[0], max_gain_in_db=neg_select.LEVEL_DB[1], p=1.0, output_type='dict'))
    return aug1, ta.Compose(parts, output_type='dict')


def augment(paths, total_len, bg_paths, rir_paths, rng, batch_size=16, stats=None):
    import torch
    aug1, aug2 = make_aug(bg_paths)
    rirs = {}
    far_pool = far_paths(rir_paths) or list(rir_paths)
    stats = {} if stats is None else stats
    for i in range(0, len(paths), batch_size):
        clips = []
        for p in paths[i:i + batch_size]:
            x = read_wav(p)[:total_len]
            x = fixed_size(x, total_len, rng)
            clips.append(aug1(samples=x, sample_rate=RATE).astype(np.float32))
        b = torch.from_numpy(np.stack(clips)).unsqueeze(1)
        b = aug2(samples=b, sample_rate=RATE).samples.squeeze(1).numpy()
        stats['batches'] = stats.get('batches', 0) + 1
        if rir_paths and rng.random() < REVERB_P:
            far = rng.random() < FAR_P
            pool = far_pool if far else rir_paths
            rp = pool[int(rng.integers(len(pool)))]
            if rp not in rirs:
                rirs[rp] = read_wav(rp)
            k = far_rir(rirs[rp], float(rng.uniform(*FAR_CUT_DB))) if far else rirs[rp]
            b = reverberate(b, k)
            stats['reverb'] = stats.get('reverb', 0) + 1
            stats['far'] = stats.get('far', 0) + int(far)
        yield b  # float · 쓸 때 ±1 로 자름(openWakeWord 는 ×32767 int16 그대로 = 넘치면 감김 [판단: 자름])


def tmpdir(work, name):
    d = os.path.join(work, 'tmp', name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def clips_to_feat(work, name, arrays, jobs, frames):
    """소리 묶음 → 임베딩 [N, frames, 96] (소리는 지움)."""
    wd = tmpdir(work, name + '_wav')
    ed = tmpdir(work, name + '_emb')
    for k, x in enumerate(arrays):
        write_wav(os.path.join(wd, '%06d.wav' % k), x)
    emb = embed_dir(wd, ed, jobs)
    out = np.stack([emb['%06d' % k] for k in range(len(emb))]) if emb else np.zeros((0, frames, DIM), np.float32)
    shutil.rmtree(wd)
    shutil.rmtree(ed)
    if out.shape[1:] != (frames, DIM):
        raise RuntimeError('%s 임베딩 꼴 %s ≠ (%d, %d)' % (name, out.shape, frames, DIM))
    return out.astype(np.float32)


def level16(x, frame=320):
    """말소리 몸 세기 — 20ms 칸 RMS(16비트 눈금) 의 90 % 자리(조용한 앞뒤 칸 빼고 말 몸 쪽)."""
    n = len(x) // frame
    if n == 0:
        return 0.0
    r = np.sqrt(np.mean(np.asarray(x[:n * frame], np.float64).reshape(n, frame) ** 2, axis=1)) * 32768
    return float(np.percentile(r, 90))


def level_stats(vals):
    v = np.asarray(vals, np.float64)
    if not len(v):
        return {}
    return {'p10': round(float(np.percentile(v, 10)), 1), 'p50': round(float(np.percentile(v, 50)), 1), 'p90': round(float(np.percentile(v, 90)), 1)}


def clips_of(src):
    """합성 소리 = tts/<묶음> + 둘째 합성기 tts2/<묶음>(있으면)."""
    return wav_list(src) + wav_list(os.path.join(os.path.dirname(os.path.dirname(src)), 'tts2', os.path.basename(src)))


def aug_set(work, src, bg, rir, rounds, rng, jobs, stats=None):
    paths = clips_of(src) * rounds
    random.Random(len(paths)).shuffle(paths)
    arrays = [x for b in augment(paths, CLIP_LEN, bg, rir, rng, stats=stats) for x in b]
    if stats is not None:  # 소리 크기 분포(16비트 20ms RMS) — 합성 그대로 · 증강 뒤
        stats['level16_raw'] = level_stats([level16(read_wav(p)) for p in clips_of(src)])
        stats['level16_aug'] = level_stats([level16(x) for x in arrays])
    return clips_to_feat(work, os.path.basename(src), arrays, jobs, N_FRAMES)


def pocket_set(work, src, split, bg, rir, rounds, rng, jobs):
    """같은 합성 소리의 주머니 벌 — 높낮이 흔듦(±2 반음 · p0.4) · 울림 p0.4 · 바깥 잡음 p0.3 → 막힘 + 스침(pocket.train_clip)."""
    from fractions import Fraction
    from scipy.signal import resample_poly
    cloth = pocket.Cloth(work, split)
    cache, arrays = {}, []
    for p in clips_of(src) * rounds:
        x = read_wav(p)
        if rng.random() < 0.4:
            f = Fraction(2 ** (float(rng.uniform(-2, 2)) / 12)).limit_denominator(20)
            x = resample_poly(x, f.denominator, f.numerator).astype(np.float32) if f != 1 else x
        x = fixed_size(x, CLIP_LEN, rng)
        if rir and rng.random() < 0.4:
            rp = rir[int(rng.integers(len(rir)))]
            x = reverberate(x, cache.setdefault(rp, read_wav(rp)))[0]
        b = None
        if bg and rng.random() < 0.3:
            y = read_wav(bg[int(rng.integers(len(bg)))])
            y = np.tile(y, CLIP_LEN // max(1, len(y)) + 2)
            o = int(rng.integers(0, len(y) - CLIP_LEN + 1))
            b = y[o:o + CLIP_LEN]
        arrays.append(pocket.train_clip(x, rng, cloth, b))
    return clips_to_feat(work, os.path.basename(src) + '_pocket', arrays, jobs, N_FRAMES)


def streams(work, name, paths, jobs):
    """긴 소리들 → 파일마다 이어진 임베딩 [T, 96]."""
    wd = tmpdir(work, name + '_wav')
    for k, p in enumerate(paths):
        os.link(p, os.path.join(wd, '%05d.wav' % k))
    ed = tmpdir(work, name + '_emb')
    emb = embed_dir(wd, ed, jobs)
    shutil.rmtree(wd)
    shutil.rmtree(ed)
    return [emb['%05d' % k] for k in range(len(paths))]


def neg_paths(work, split):
    """neg_select 가 고른 몫 + 주머니 negative(negsel/<몫>/<갈래>)."""
    d = os.path.join(work, 'negsel', split)
    return {src: wav_list(os.path.join(d, src)) for src in neg_select.SRCS + pocket.SRCS}


def eval_clip(x, bg_paths, rir_paths, snr, rng, cache, gain_db=0.0, far_rirs=None, far_cut_db=EVAL_FAR_CUT_DB):
    """평가 소리 3초 — 말 끝이 2.0 ~ 2.8초 · 조용(0) 또는 배경을 말 RMS 기준 SNR 로 섞음 · 섞을 때 울림 p0.5(README 평가법: 잡음 + RIR).
    far_rirs = 먼 말(그 RIR 을 반드시 · 곧은 소리 far_cut_db 줄임 · 잡음은 안 울림) · gain_db = 다 섞은 뒤 통째로 줄임(SNR 그대로 · 절대 크기만)."""
    L = EVAL_LEN
    g = 10 ** (gain_db / 20)
    x = x[:int(1.9 * RATE)]
    end = int(rng.integers(int(2.0 * RATE), int(2.8 * RATE)))
    out = np.zeros(L, np.float32)
    s = max(0, end - len(x))
    out[s:s + len(x)] = x
    if far_rirs:
        rp = far_rirs[int(rng.integers(len(far_rirs)))]
        out = reverberate(out, far_rir(cache.setdefault(rp, read_wav(rp)), far_cut_db))[0]
    if snr is None:
        return (out * g).astype(np.float32)
    if not far_rirs and rir_paths and rng.random() < 0.5:
        rp = rir_paths[int(rng.integers(len(rir_paths)))]
        out = reverberate(out, cache.setdefault(rp, read_wav(rp)))[0]
    bp = bg_paths[int(rng.integers(len(bg_paths)))]
    bgw = cache.setdefault(bp, read_wav(bp))
    if len(bgw) < L:
        bgw = np.tile(bgw, L // max(1, len(bgw)) + 1)
    o = int(rng.integers(0, len(bgw) - L + 1))
    bg = bgw[o:o + L].astype(np.float32)
    ps = np.sqrt(np.mean(x ** 2) + 1e-12)
    pb = np.sqrt(np.mean(bg ** 2) + 1e-12)
    mix = out + bg * (ps / (pb * 10 ** (snr / 20)))
    peak = np.max(np.abs(mix))
    mix = mix / peak * 0.99 if peak > 0.99 else mix
    return (mix * g).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--rounds', type=int, default=1)
    ap.add_argument('--val-rounds', type=int, default=3, help='검증 소리마다 몇 번 꾸밈(고르는 잣대가 덜 흔들리게)')
    ap.add_argument('--neg-stride', type=int, default=8)
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--neg-hours', type=float, default=2.0, help='학습 negative 시간(neg_select 몫 나눔 · 검증 = 1/7)')
    ap.add_argument('--eval-hours', type=float, default=4.0, help='평가 negative 시간(있는 만큼)')
    ap.add_argument('--mix', default=neg_select.MIX_TRAIN)
    ap.add_argument('--aug-max', type=float, default=3.0, help='모자란 음악 · 잡음을 진짜의 몇 배까지 변형으로 늘림(1 = 안 늘림)')
    ap.add_argument('--pocket-rounds', type=int, default=2, help='주머니 벌 — 합성 소리 하나에 몇 번(0 = 끔 · 맨 소리 벌은 그대로)')
    ap.add_argument('--pocket-neg', default='0.10,0.15', help='주머니 negative 몫(학습 · 검증 negative 시간의 배수) = 스침만,막힌 말 · 음악')
    ap.add_argument('--pocket-eval-hours', type=float, default=1.0, help='평가 주머니 negative 시간(두 갈래 각각)')
    a = ap.parse_args()
    clk = Clock(a.work, 'features')
    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)
    import torch
    torch.manual_seed(a.seed)
    W = a.work
    feat = os.path.join(W, 'feat')
    os.makedirs(feat, exist_ok=True)
    data = os.path.join(W, 'data')
    plan = neg_select.select(W, a.neg_hours, a.eval_hours, a.mix, aug_max=a.aug_max)
    pk = {}
    if a.pocket_rounds:
        share = [float(v) for v in a.pocket_neg.split(',')]
        for sp, h in (('train', a.neg_hours), ('val', a.neg_hours / 7), ('test', None)):
            srcs = [p for v in neg_paths(W, sp).values() for p in v]
            pk[sp] = pocket.negatives(W, sp, dict(zip(pocket.SRCS, [a.pocket_eval_hours] * 2 if h is None else [h * v for v in share])), srcs, a.seed)
            say('주머니 negative', sp, pk[sp])
    bg = {'bg': neg_select.bg_paths(W)[0], 'test': neg_select.bg_paths(W, 'test')[0]}
    rir = {sp: wav_list(os.path.join(data, 'rir', sp)) for sp in ('train', 'test')}
    info = {'bg_files': {k: len(v) for k, v in bg.items()}, 'rir_files': {k: len(v) for k, v in rir.items()}, 'rounds': a.rounds,
            'rir_far_files': {k: len(far_paths(v)) for k, v in rir.items()},
            'aug': {'level_db': list(neg_select.LEVEL_DB), 'reverb_p': REVERB_P, 'far_p': FAR_P, 'far_cut_db': list(FAR_CUT_DB),
                    'neg_level_db': plan.get('level_db'), 'neg_reverb_p': plan.get('neg_reverb_p'), 'batches': {}},
            'eval_sets': [{'name': n, 'snr': snr, 'gain_db': gdb, 'far': far} for n, snr, gdb, far in EVAL_SETS], 'eval_far_cut_db': EVAL_FAR_CUT_DB,
            'pocket_neg': pk, 'neg_plan': plan['splits'], 'bg': plan['bg'], 'bg_overlap': plan['bg_overlap']}
    # 1) 합성 소리 증강 → [N, 16, 96] — 배경 = 배경 몫(학습 · 검증 양성 둘 다 · negative 와 안 겹침)
    for grp, sp_bg, sp_rir in (('pos_train', 'bg', 'train'), ('adv_train', 'bg', 'train'), ('pos_val', 'bg', 'train'), ('adv_val', 'bg', 'train')):
        src = os.path.join(W, 'tts', grp)
        st_ = {}
        f = aug_set(W, src, bg[sp_bg], rir[sp_rir], a.rounds if grp.endswith('train') else a.val_rounds, rng, a.jobs, st_)
        np.save(os.path.join(feat, grp + '.npy'), f)
        info[grp] = int(f.shape[0])
        info['aug']['batches'][grp] = st_
        say(grp, f.shape, st_)
        if a.pocket_rounds:
            f = pocket_set(W, src, 'val' if grp.endswith('val') else 'train', bg[sp_bg], rir[sp_rir], a.pocket_rounds if grp.endswith('train') else a.val_rounds, rng, a.jobs)
            np.save(os.path.join(feat, grp + '_pocket.npy'), f)
            info[grp + '_pocket'] = int(f.shape[0])
            say(grp, '주머니', f.shape)
    # 2) 일반 negative — 학습 = 8칸 겹친 창 · 검증 = 1칸 창(fp/시간) · 창은 npy memmap 에 바로(기억 = 이어진 임베딩 한 벌 + 창 쓰는 몫)
    for sp, stride in (('train', a.neg_stride), ('val', 1)):
        per = {}
        sts = []
        sec = 0.0
        for src, paths in neg_paths(W, sp).items():
            if not paths:
                continue
            ss = streams(W, 'neg_%s_%s' % (sp, src), paths, a.jobs)
            nw = sum(max(0, (s.shape[0] - N_FRAMES) // stride + 1) for s in ss)
            s_sec = sum(s.shape[0] for s in ss) * 0.08
            sec += s_sec
            per[src] = {'files': len(paths), 'windows': int(nw), 'hours': round(s_sec / 3600, 3)}
            sts += ss
            say('neg', sp, src, per[src], sysline(W))
        n = sum(max(0, (s.shape[0] - N_FRAMES) // stride + 1) for s in sts)
        arr = np.lib.format.open_memmap(os.path.join(feat, 'neg_%s.npy' % sp), mode='w+', dtype=np.float32, shape=(n, N_FRAMES, DIM))
        k = 0
        for s in sts:
            w = windows(s, N_FRAMES, stride)
            arr[k:k + len(w)] = w
            k += len(w)
        arr.flush()
        del arr
        if sp == 'train':  # hard negative 뽑기 재료(train.py) — 파일 경계를 넘는 창은 train.py 가 뺌(starts)
            starts = np.cumsum([0] + [s.shape[0] for s in sts]).astype(np.int64)
            st = np.lib.format.open_memmap(os.path.join(feat, 'neg_train_stream.npy'), mode='w+', dtype=np.float32, shape=(int(starts[-1]), DIM))
            for s, a0 in zip(sts, starts[:-1]):
                st[a0:a0 + s.shape[0]] = s
            st.flush()
            del st
            np.save(os.path.join(feat, 'neg_train_starts.npy'), starts)
        del sts
        info['neg_' + sp] = {'windows': int(n), 'hours': round(sec / 3600, 3), 'by_source': per, 'stride': stride}
        say('neg', sp, n, '창', round(sec / 3600, 3), '시간', sysline(W))
    # 3) 평가 — 양성 · 헷갈릴 말 × 평가 묶음(EVAL_SETS · 3초 · 28칸) + negative 흐름(파일마다)
    #   평가 소리 난수 = 따로(학습 증강을 바꿔도 평가 소리가 같음 = 판끼리 견줌) · 먼 말 RIR = 평가 몫 큰 방(없으면 평가 몫 전부)
    ev_frames = frames_for(EVAL_LEN)
    cache = {}
    test_bg = bg['test'] or bg['bg']
    far_test = far_paths(rir['test']) or rir['test'] or rir['train']
    tests = {}
    for gi, grp in enumerate(('pos_test', 'adv_test')):
        clips = [read_wav(p) for p in wav_list(os.path.join(W, 'tts', grp))]
        for k, (b, snr, gdb, far) in enumerate(EVAL_SETS):
            erng = np.random.default_rng([a.seed, gi, k])
            arr = [eval_clip(x, test_bg, rir['test'], snr, erng, cache, gain_db=gdb, far_rirs=far_test if far else None) for x in clips]
            tests['%s_%s' % (grp, b)] = clips_to_feat(W, '%s_%s' % (grp, b), arr, a.jobs, ev_frames)
        if a.pocket_rounds:
            cloth = pocket.Cloth(W, 'test')
            for k, (b, motion, dist) in enumerate(pocket.EVAL_SETS):
                erng = np.random.default_rng([a.seed, gi, 100 + k])
                rr = rir['test'] or rir['train']
                arr = [pocket.eval_clip(x, motion, dist, erng, cloth, cache.setdefault(rp, read_wav(rp)) if rp else None, reverberate)
                       for x in clips for rp in [rr[int(erng.integers(len(rr)))] if rr else None]]
                tests['%s_%s' % (grp, b)] = clips_to_feat(W, '%s_%s' % (grp, b), arr, a.jobs, ev_frames)
        info[grp] = len(clips)
    np.savez(os.path.join(feat, 'test_clips.npz'), **tests)
    st, starts, srcs, secs = [], [0], [], []
    for src, paths in neg_paths(W, 'test').items():
        if not paths:
            continue
        for p, s in zip(paths, streams(W, 'neg_test_' + src, paths, a.jobs)):
            st.append(s)
            starts.append(starts[-1] + s.shape[0])
            srcs.append(src)
            secs.append(len(read_wav(p)) / RATE)
    np.savez(os.path.join(feat, 'test_neg.npz'), stream=np.concatenate(st) if st else np.zeros((0, DIM), np.float32),
             starts=np.asarray(starts), src=np.asarray(srcs), sec=np.asarray(secs))
    info['neg_test'] = {k: round(sum(s for s, q in zip(secs, srcs) if q == k) / 3600, 3) for k in sorted(set(srcs))}
    save_json(os.path.join(feat, 'features.json'), info)
    shutil.rmtree(os.path.join(W, 'tmp'), ignore_errors=True)
    clk.done(**{k: v for k, v in info.items() if not isinstance(v, dict) or k.startswith('neg_test')})


if __name__ == '__main__':
    main()
