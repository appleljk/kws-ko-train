# 가짜 자료 — 자료 · 망 · GPU 없이 대본 길을 끝까지 돌려 보는 용도만. 워크플로는 안 부름.
#   fetch_data.py 가 쓰는 자리와 같은 꼴로: data/refs/{train,val,test} · data/neg/{train,val,test} · data/musan/{speech,music,noise}/{…} · data/rir/{train,test}
#   소리 = 사인파 · 잡음 · 뜀(가짜 「말」) — 숫자는 의미 없음(길이 도는지만).
#   --archives <폴더> = 받기 길 시험용 가짜 원본 묶음(zeroth_korean.tar.gz · musan.tar.gz · rirs_noises.zip) — 진짜와 같은 폴더 꼴 · 작은 크기(selftest.py 가 씀).
#   부름: python kws/fake_data.py --work <작업 폴더> [--minutes 3]
#         python kws/fake_data.py --archives <폴더>
import argparse
import io
import os
import sys
import tarfile
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RATE, save_json, write_wav  # noqa: E402


def babble(r, sec):
    """가짜 말: 높낮이가 바뀌는 짧은 소리 덩이 + 쉼."""
    out = []
    n = 0
    while n < sec * RATE:
        k = int(r.uniform(0.08, 0.3) * RATE)
        t = np.arange(k) / RATE
        f = r.uniform(100, 400)
        env = np.sin(np.pi * np.arange(k) / k)
        out.append(0.2 * env * np.sin(2 * np.pi * f * t * (1 + 0.2 * t)))
        out.append(np.zeros(int(r.uniform(0.02, 0.2) * RATE)))
        n += len(out[-1]) + k
    return np.concatenate(out)[:int(sec * RATE)].astype(np.float32)


def _wav_bytes(x, fmt='WAV'):
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, x, RATE, format=fmt, subtype='PCM_16')
    return b.getvalue()


def _add(tar, name, data):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tar.addfile(ti, io.BytesIO(data))


def archives(out, r, long_min=20.0):
    """가짜 원본 묶음 셋 — fetch_data.py 가 읽는 이름 꼴 그대로(크기만 작게).
    Zeroth: test_data_01 이 앞(평가 화자 10) · train_data_01 뒤(화자 30) · AUDIO_INFO(번호|이름|성별|…) · 화자마다 .trans.txt(한 줄에 「보이스」 = 빠져야 함).
    MUSAN: music · noise · speech 갈래 · 하위 폴더 · LICENSE(한 파일은 CC BY-SA = 지워져야 함) + long_min 분짜리 긴 말 파일 하나(us-gov · 흘려 꺼냄 기억 시험).
    RIR: simulated_rirs small · medium · large 방(large = 꼬리 김)."""
    os.makedirs(out, exist_ok=True)
    with tarfile.open(os.path.join(out, 'zeroth_korean.tar.gz'), 'w:gz') as t:
        info = ['SPEAKERID|NAME|SEX|SCRIPTID|DATASET']
        spks = [('test_data_01', '9%02d' % k) for k in range(10)] + [('train_data_01', '1%02d' % k) for k in range(30)]
        for ds, spk in spks:
            info.append('%s|가짜이름|%s|003|%s' % (spk, 'mf'[int(spk) % 2], ds))
        _add(t, 'AUDIO_INFO', '\n'.join(info).encode('utf-8'))
        for ds, spk in spks:
            lines = []
            for u in range(6):
                utt = '%s_003_%04d' % (spk, u)
                lines.append('%s %s' % (utt, '보이스 들어간 문장' if u == 5 else '가짜 낭독 문장 %d' % u))
            _add(t, '%s/003/%s/%s_003.trans.txt' % (ds, spk, spk), '\n'.join(lines).encode('utf-8'))
            for u in range(6):
                _add(t, '%s/003/%s/%s_003_%04d.flac' % (ds, spk, spk, u), _wav_bytes(babble(r, r.uniform(3.5, 7.5)), 'FLAC'))
    with tarfile.open(os.path.join(out, 'musan.tar.gz'), 'w:gz') as t:
        subs = {'music': ['fma', 'jamendo'], 'noise': ['free-sound', 'sound-bible'], 'speech': ['librivox', 'us-gov']}
        for cat, ss in subs.items():
            for s in ss:
                lic = []
                for k in range(24):
                    stem = '%s-%s-%04d' % (cat, s, k)
                    x = babble(r, 8) if cat == 'speech' else (0.05 * r.standard_normal(8 * RATE)).astype(np.float32)
                    _add(t, 'musan/%s/%s/%s.wav' % (cat, s, stem), _wav_bytes(x))
                    lic.append('%s\nTitle %d\n%s\nhttp://example.invalid/%d' % (stem, k, 'CC BY-SA 4.0' if k == 3 else 'CC BY 4.0', k))
                if cat == 'speech' and s == 'us-gov' and long_min > 0:  # 긴 파일(뒤쪽 · 조용한 틈 많은 가짜 말 = 잘 줄어듦)
                    _add(t, 'musan/speech/us-gov/speech-us-gov-0100.wav', _wav_bytes(babble(r, long_min * 60)))
                _add(t, 'musan/%s/%s/LICENSE' % (cat, s), '\n=====\n'.join(lic).encode('utf-8'))
                _add(t, 'musan/%s/%s/ANNOTATIONS' % (cat, s), ('%s-%s-0001 car idling\n' % (cat, s)).encode('utf-8'))
    with zipfile.ZipFile(os.path.join(out, 'rirs_noises.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('RIRS_NOISES/README', 'fake')
        for kind, n, tau in (('smallroom', 10, 0.05), ('mediumroom', 3, 0.05), ('largeroom', 6, 0.2)):
            for room in range(1, n + 1):
                for k in range(1, 4):
                    L = int(r.uniform(0.1, 0.3) * RATE * tau / 0.05)
                    rir = r.standard_normal(L) * np.exp(-np.arange(L) / (tau * RATE))
                    rir[0] = 3.0
                    z.writestr('RIRS_NOISES/simulated_rirs/%s/Room%03d/Room%03d-%05d.wav' % (kind, room, room, k),
                               _wav_bytes((rir / np.max(np.abs(rir)) * 0.9).astype(np.float32)))
    print('fake archives ->', out, sorted(os.listdir(out)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work')
    ap.add_argument('--archives', help='가짜 원본 묶음을 이 폴더에 만듦(받기 길 시험)')
    ap.add_argument('--minutes', type=float, default=3.0)
    ap.add_argument('--long-min', type=float, default=20.0, help='--archives: MUSAN 긴 말 파일 분(0 = 없음)')
    a = ap.parse_args()
    r = np.random.default_rng(0)
    if a.archives:
        archives(a.archives, r, a.long_min)
        return
    if not a.work:
        ap.error('--work 또는 --archives')
    d = os.path.join(a.work, 'data')
    for sp, n in (('train', 6), ('val', 2), ('test', 3)):
        for k in range(n):
            write_wav(os.path.join(d, 'refs', sp, 'f%s%d_%s.wav' % (sp, k, 'mf'[k % 2])), babble(r, 4))
    share = {'train': 0.55, 'bg': 0.15, 'val': 0.1, 'test': 0.2}
    for sp, s in share.items():
        m = a.minutes * s
        if sp != 'bg':  # 배경 몫 = noise · music 만(fetch_data SPLITS 와 같은 꼴)
            for k in range(2):
                write_wav(os.path.join(d, 'neg', sp, 'ko_f%d.wav' % k), babble(r, m * 60 / 4))
            write_wav(os.path.join(d, 'musan', 'speech', sp, 'sp.wav'), babble(r, m * 60 / 4))
        t = np.arange(int(m * 60 / 4 * RATE)) / RATE
        music = 0.1 * (np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 277 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0))
        write_wav(os.path.join(d, 'musan', 'music', sp, 'mu_%s.wav' % sp), music.astype(np.float32))
        write_wav(os.path.join(d, 'musan', 'noise', sp, 'no_%s.wav' % sp), (0.05 * r.standard_normal(len(t))).astype(np.float32))
    for sp, n in (('train', 4), ('test', 2)):
        for k in range(n):
            for pre, tau in (('', 0.05), ('largeroom_', 0.2)):  # largeroom_ = 먼 말 증강 · 평가 far(fetch_data 이름 꼴)
                L = int(r.uniform(0.1, 0.4) * RATE * tau / 0.05)
                rir = r.standard_normal(L) * np.exp(-np.arange(L) / (tau * RATE))
                rir[0] = 3.0
                write_wav(os.path.join(d, 'rir', sp, '%srir%d.wav' % (pre, k)), (rir / np.max(np.abs(rir)) * 0.9).astype(np.float32))
    save_json(os.path.join(d, 'manifest_fake.json'), {'fake': True, 'minutes': a.minutes})
    print('fake data ->', d)


if __name__ == '__main__':
    main()
