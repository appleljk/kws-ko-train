# 평가 재료 묶음 — 평가 소리의 임베딩만(소리 0 · float16) 한 장으로. 다른 판 분류기를 같은 재료로 견줄 때(워크플로 입력 evalpack=on).
#   부름: python kws/evalpack.py --work <작업 폴더> --out <폴더>
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--work', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
c = np.load(os.path.join(a.work, 'feat', 'test_clips.npz'))
n = np.load(os.path.join(a.work, 'feat', 'test_neg.npz'))
d = {'clip_' + k: c[k].astype(np.float16) for k in c.files}
d.update({'neg_' + k: (n[k].astype(np.float16) if k == 'stream' else n[k]) for k in n.files})
for k, v in d.items():
    if v.dtype == np.float16 and not np.isfinite(v).all():
        raise SystemExit('float16 넘침 ' + k)
p = os.path.join(a.out, 'evalpack.npz')
np.savez_compressed(p, **d)
print(p, round(os.path.getsize(p) / 1e6, 1), 'MB', len(d))
