# 진짜 옷 스침 · 발소리 받기 — FSD50K(Zenodo 4060432 · 묶음 CC BY 4.0) 가운데 소리마다 적힌 이용 조건이 CC0 인 것만.
#   고름: 갈래 cloth = 제목 · 꼬리표에 옷 · 천 · 스침 낱말이 있고 나뭇잎 · 종이 · 말 · 음악이 아닌 것 / 갈래 step = 이름표 Walk_and_footsteps.
#   나눔: 평가(eval) 소리 = test · 학습(dev) 소리 = 올린 사람 단위로 val 12 % · train 나머지(같은 사람 녹음이 두 몫에 안 섞임).
#   못 받음 · 모자람 = 멈추지 않음 — pocket.py 가 셈으로 만든 스침만 씀(manifest_cloth.json 에 수가 남음).
#   결과: <작업 폴더>/data_cloth/<train|val|test>/<cloth|step>/*.wav(16kHz · artifact · 저장소 0)
#   부름: python kws/fetch_cloth.py --work <작업 폴더>
import argparse
import collections
import concurrent.futures
import csv
import io
import json
import os
import re
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RATE, Clock, bucket, save_json, say, write_wav  # noqa: E402

REV = 'ccf1acaff12f3f4a4c10052dddafbb6d22152c9b'
BASE = 'https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/%s/' % REV
CC0 = 'publicdomain/zero'
CLOTH = re.compile(r'\b(cloth|clothes|clothing|cloths|fabric|fabrics|textile|jacket|coat|jeans|denim|trousers|pants|shirt|nylon|pocket|foley cloth|rustle|rustling|rustles)\b', re.I)
NOT_CLOTH = re.compile(r'\b(leaf|leaves|grass|tree|trees|forest|bush|wind|bird|birds|paper|newspaper|page|pages|plastic|foil|bag of|coin|coins|key|keys|music|loop|synth|voice|speech|scream|gun|sword|pocketwatch|watch|zipper|zip)\b', re.I)
NOT_LABEL = {'Speech', 'Human_voice', 'Music', 'Singing', 'Musical_instrument', 'Bird', 'Laughter', 'Shout'}


def get(path, tries=4):
    last = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + path, headers={'User-Agent': 'wake-train/1 (python urllib)'}), timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
    raise IOError('%s: %s' % (path, last))


def choose(meta, labels):
    """소리마다 갈래(cloth · step) — CC0 만."""
    out = {}
    for fid, m in meta.items():
        if CC0 not in str(m.get('license', '')):
            continue
        lb = labels.get(str(fid), set())
        if lb & NOT_LABEL:
            continue
        text = '%s %s' % (m.get('title', ''), ' '.join(m.get('tags') or []))
        if CLOTH.search(text) and not NOT_CLOTH.search(text):
            out[str(fid)] = 'cloth'
        elif 'Walk_and_footsteps' in lb:
            out[str(fid)] = 'step'
    return out


def decode16(raw, max_sec=20):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != RATE:
        g = np.gcd(sr, RATE)
        x = resample_poly(x, RATE // g, sr // g)
    return np.asarray(x[:max_sec * RATE], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--max-each', type=int, default=250, help='묶음(dev · eval) × 갈래마다 받을 소리 상한')
    a = ap.parse_args()
    clk = Clock(a.work, 'fetch_cloth')
    d = os.path.join(a.work, 'data_cloth')
    n, sec, seen, errs = collections.Counter(), collections.Counter(), {}, []
    for part, sub in (('dev', None), ('eval', 'test')):
        try:
            meta = json.loads(get('metadata/%s_clips_info_FSD50K.json' % part))
            labels = {r['fname']: set(r['labels'].split(',')) for r in csv.DictReader(io.StringIO(get('labels/%s.csv' % part).decode()))}
        except (IOError, ValueError, KeyError) as e:
            errs.append(str(e)[:200])
            say('옷 소리 목록 실패', part, e)
            continue
        kind = choose(meta, labels)
        jobs = []
        for k in ('cloth', 'step'):
            ids = sorted((i for i in kind if kind[i] == k), key=lambda i: bucket('cloth/' + i, 1 << 30))
            seen['%s_%s' % (part, k)] = len(ids)
            jobs += [(i, k) for i in ids[:a.max_each]]

        def one(job):
            i, k = job
            x = decode16(get('clips/%s/%s.wav' % (part, i)))
            sp = sub or ('val' if bucket('cloth-user/' + str(meta[i].get('uploader', i))) < 12 else 'train')
            if len(x) < RATE // 2 or float(np.sqrt(np.mean(x ** 2))) < 1e-5:
                return None
            write_wav(os.path.join(d, sp, k, '%s.wav' % i), x)
            return sp, k, len(x) / RATE
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            for f in [ex.submit(one, j) for j in jobs]:
                try:
                    r = f.result()
                except Exception as e:  # noqa: BLE001
                    errs.append(str(e)[:120])
                    continue
                if r:
                    n['%s_%s' % r[:2]] += 1
                    sec['%s_%s' % r[:2]] += r[2]
    info = {'rev': REV, 'license': 'CC0 1.0(소리마다 적힌 줄로 거름)', 'candidates': seen, 'files': dict(n), 'minutes': {k: round(v / 60, 1) for k, v in sec.items()},
            'errors': len(errs), 'errors_head': errs[:5]}
    save_json(os.path.join(a.work, 'data', 'manifest_cloth.json'), info)
    clk.done(**info)


if __name__ == '__main__':
    main()
