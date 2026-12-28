# 평가 — 내보낸 TFLite 를 LiteRT 로 돌려 문턱 표를 냄 + info.json(artifact) 묶음.
#   놓침 = 학습에 안 쓴 목소리(Zeroth 평가 화자)의 부르는 말 3초 소리를 1칸(80ms)씩 밀며 가장 큰 점수 < 문턱 · SNR 묶음(조용 · 10 · 5 · 0 dB)마다
#   헛깸/시간 = 평가 negative(평가 몫 한국어 낭독 · MUSAN 말 · 음악 · 잡음)를 1칸씩 밀며 — openWakeWord 식 「문턱 넘은 창 수 / 시간」(train.py:521) +
#     「사건」(문턱 넘은 창이 이어진 덩이 · 1초 안에 다시 넘으면 같은 덩이 = 한 번 깸에 가까움 [판단])
#   헷갈릴 말 깸 비율 = 평가 목소리의 헷갈릴 말 3초 소리가 문턱을 넘은 비율.
#   문턱 고르는 줄: 0.01 걸음 고운 문턱(0.01 ~ 0.99 + 0.995 · 0.999) 중 「그 문턱부터 위로 다 헛깸(사건) < 0.5회/시간」 인 가장 낮은 문턱과 그때 놓침 · 헷갈릴 말 깸
#     (openWakeWord README 목표 = 놓침 < 5 % · 헛깸 < 0.5회/시간) — 평가 negative 가 N시간이면 헛깸 해상도 = 1/N 회/시간(eval.md 머리에 적음).
#   작은 소리 · 먼 소리 = features.EVAL_SETS:
#     q20 · q30 = 다 섞은 뒤 -20 · -30dB(조용 · _10dB = 10dB 잡음 위 · SNR 그대로 절대 크기만) · far = 큰 방 RIR 반드시 + 곧은 소리 10dB 줄임(조용 · _10dB)
#     → 둘째 표(작은 · 먼 소리) + 고르는 줄에 같이.
#   부름: python kws/evaluate.py --work <작업 폴더>
import argparse
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIM, EMBED_TFLITE, N_FRAMES, Clock, load_json, save_json, say  # noqa: E402

THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
FINE = [round(v, 3) for v in np.arange(0.01, 1.0, 0.01)] + [0.995, 0.999]
FA_GOAL = 0.5   # openWakeWord README 「false-accept rate of <0.5 per hour」
BASE_SETS = ('clean', '10dB', '5dB', '0dB')   # 첫 표 · 나머지 평가 묶음 = 둘째 표(작은 · 먼 소리)
SET_LABEL = {'q20': '-20dB', 'q30': '-30dB', 'q20_10dB': '-20dB+10dB잡음', 'q30_10dB': '-30dB+10dB잡음', 'far': '먼(큰 방)', 'far_10dB': '먼+10dB잡음'}
HERE = os.path.dirname(os.path.abspath(__file__))


class Lite:
    def __init__(self, path):
        try:
            from ai_edge_litert.interpreter import Interpreter
            import ai_edge_litert
            self.runtime = 'ai-edge-litert ' + getattr(ai_edge_litert, '__version__', '?')
        except ImportError:
            from tensorflow.lite import Interpreter  # type: ignore
            self.runtime = 'tensorflow.lite'
        self.it = Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]
        self.o = self.it.get_output_details()[0]

    def score(self, wins):
        out = np.empty(len(wins), np.float32)
        for k, w in enumerate(wins):
            self.it.set_tensor(self.i['index'], w[None].astype(np.float32))
            self.it.invoke()
            out[k] = self.it.get_tensor(self.o['index']).reshape(-1)[0]
        return out


def sha256_of(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def slide(clip_feats):
    """[N, F, 96] → 창 [N, F-15, 16, 96]."""
    n, f, _ = clip_feats.shape
    return np.stack([clip_feats[:, i:i + N_FRAMES] for i in range(f - N_FRAMES + 1)], axis=1)


def events(scores, thr, gap=12):
    """문턱 넘은 창 덩이 수 · gap 칸(≈1초) 안에 다시 넘으면 같은 덩이."""
    on = np.where(scores >= thr)[0]
    if len(on) == 0:
        return 0
    return int(1 + np.sum(np.diff(on) > gap))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--name', default='kws.tflite')
    a = ap.parse_args()
    clk = Clock(a.work, 'evaluate')
    out = os.path.join(a.work, 'out')
    feat = os.path.join(a.work, 'feat')
    lite = Lite(os.path.join(out, a.name))
    chk = np.load(os.path.join(a.work, 'check.npz'))
    diff = float(np.max(np.abs(lite.score(chk['x']) - chk['y'])))
    say('litert 와 torch 차이', diff, lite.runtime)
    clips = np.load(os.path.join(feat, 'test_clips.npz'))
    clip_max = {}
    for k in clips.files:
        w = slide(clips[k])
        s = lite.score(w.reshape(-1, N_FRAMES, DIM)).reshape(w.shape[0], w.shape[1])
        clip_max[k] = s.max(axis=1)
    neg = np.load(os.path.join(feat, 'test_neg.npz'))
    stream, starts, srcs, secs = neg['stream'], neg['starts'], neg['src'], neg['sec']
    per_file = []
    for f in range(len(srcs)):
        st = stream[starts[f]:starts[f + 1]]
        if len(st) < N_FRAMES:
            per_file.append(np.zeros(0, np.float32))
            continue
        w = np.stack([st[i:i + N_FRAMES] for i in range(len(st) - N_FRAMES + 1)])
        per_file.append(lite.score(w))
    hours = {s: float(sum(secs[srcs == s])) / 3600 for s in sorted(set(srcs.tolist()))}
    total_h = sum(hours.values())
    rows = []

    def row(t):
        r = {'threshold': t}
        for k, v in clip_max.items():
            if k.startswith('pos_test_'):
                r['miss_' + k[len('pos_test_'):]] = round(float(np.mean(v < t)), 4)
            else:
                r['adv_wake_' + k[len('adv_test_'):]] = round(float(np.mean(v >= t)), 4)
        fr = sum(int(np.sum(s >= t)) for s in per_file)
        ev = {s: 0 for s in hours}
        for s, sc in zip(srcs, per_file):
            ev[s] += events(sc, t)
        r['fa_frames_per_h'] = round(fr / max(total_h, 1e-9), 2)
        r['fa_events_per_h'] = round(sum(ev.values()) / max(total_h, 1e-9), 2)
        for s in hours:
            r['fa_events_per_h_' + s] = round(ev[s] / max(hours[s], 1e-9), 2)
        return r
    rows = [row(t) for t in THRESHOLDS]
    # 문턱 고르는 줄 — 그 문턱부터 위 고운 문턱이 다 헛깸 < FA_GOAL 인 가장 낮은 것
    fine = [row(t) for t in FINE]
    pick = None
    for r in reversed(fine):
        if r['fa_events_per_h'] < FA_GOAL:
            pick = r
        else:
            break
    ev_info = {'runtime': lite.runtime, 'max_abs_diff_vs_torch': diff, 'neg_test_hours': {k: round(v, 3) for k, v in hours.items()},
               'neg_test_hours_total': round(total_h, 3), 'pos_test_clips': int(len(next(v for k, v in clip_max.items() if k.startswith('pos')))),
               'adv_test_clips': int(len(next(v for k, v in clip_max.items() if k.startswith('adv')))), 'table': rows,
               'fa_goal_per_h': FA_GOAL, 'lowest_threshold_under_goal': pick, 'fine_table': fine,
               'note': 'miss = 놓침 비율 · adv_wake = 헷갈릴 말에 깬 비율 · fa_frames = 문턱 넘은 80ms 창 수/시간(openWakeWord 식) · fa_events = 1초 안 덩이 = 깸 횟수/시간'}
    save_json(os.path.join(out, 'eval.json'), ev_info)
    pk = [c for c in clip_max if '_pk_' in c]
    # 사람이 읽는 표 — 첫 표 = 조용 · SNR · 둘째 표 = 작은 · 먼 소리(있을 때만)
    base = lambda c, pre: c[len(pre):] in BASE_SETS  # noqa: E731
    cols = ['threshold'] + [c for c in rows[0] if c.startswith('miss_') and base(c, 'miss_')] + ['fa_events_per_h', 'fa_frames_per_h'] + \
        [c for c in rows[0] if c.startswith('adv_wake_') and base(c, 'adv_wake_')] + [c for c in rows[0] if c.startswith('fa_events_per_h_')]
    cols2 = ['threshold'] + [c for c in rows[0] if c.startswith('miss_') and not base(c, 'miss_') and '_pk_' not in c] + ['fa_events_per_h'] + \
        [c for c in rows[0] if c.startswith('adv_wake_') and not base(c, 'adv_wake_') and '_pk_' not in c]
    md = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        md.append('| ' + ' | '.join(str(r[c]) for c in cols) + ' |')
    if len(cols2) > 2:
        md += ['', '작은 소리 · 먼 소리(q20 · q30 = 다 섞은 뒤 -20 · -30dB · far = 큰 방 울림 + 곧은 소리 10dB 줄임 · _10dB = 10dB 잡음 위)', '',
               '| ' + ' | '.join(cols2) + ' |', '|' + '---|' * len(cols2)]
        for r in rows:
            md.append('| ' + ' | '.join(str(r[c]) for c in cols2) + ' |')
    if pk:
        sets = [c[len('pos_test_'):] for c in pk if c.startswith('pos_test_')]
        md += ['', '주머니 소리(천에 막힘 + 옷 스침 · 놓침 / 헷갈릴 말 깸 · 가만히 · 천천히 · 빨리 × 가까이 · 가운데 · 멀리 · pocket.py)', '',
               '| threshold | ' + ' | '.join(s[len('pk_'):] for s in sets) + ' |', '|' + '---|' * (len(sets) + 1)]
        for r in rows:
            md.append('| %s | ' % r['threshold'] + ' | '.join('%s / %s' % (r['miss_' + s], r['adv_wake_' + s]) for s in sets) + ' |')
    if pick:
        goal = '**헛깸 %.1f회/시간 밑 가장 낮은 문턱 = %s** · 그때 헛깸 %s회/시간 · 놓침 조용 %s · 10dB %s · 5dB %s · 0dB %s · 헷갈릴 말 깸 조용 %s · 0dB %s' % (
            FA_GOAL, pick['threshold'], pick['fa_events_per_h'], pick.get('miss_clean'), pick.get('miss_10dB'), pick.get('miss_5dB'), pick.get('miss_0dB'),
            pick.get('adv_wake_clean'), pick.get('adv_wake_0dB'))
        extra = [(SET_LABEL.get(c[len('miss_'):], c[len('miss_'):]), pick[c]) for c in cols2 if c.startswith('miss_')]
        if extra:
            goal += ' · 작은 · 먼 소리 놓침 ' + ' · '.join('%s %s' % kv for kv in extra)
    else:
        goal = '**헛깸 %.1f회/시간 밑 문턱 없음**(0.999 에서도 %s회/시간)' % (FA_GOAL, fine[-1]['fa_events_per_h'])
    goal += '(평가 negative %.2f시간 = 헛깸 해상도 %.2f회/시간)' % (total_h, 1 / max(total_h, 1e-9))
    with open(os.path.join(out, 'eval.md'), 'w', encoding='utf-8') as f:
        f.write('평가 표(%s) · 평가 양성 %d · 헷갈릴 말 %d · negative %.2f시간(깸 1번 = %.2f회/시간) · litert 차이 %.2g\n\n' % (
            lite.runtime, ev_info['pos_test_clips'], ev_info['adv_test_clips'], total_h, 1 / max(total_h, 1e-9), diff) + goal + '\n\n' + '\n'.join(md) + '\n')
    print(goal)
    print('\n'.join(md))
    # info.json — artifact 한 장
    info = {
        'model': load_json(os.path.join(a.work, 'export.json'), {}),
        'input': {'shape': [1, N_FRAMES, DIM], 'dtype': 'float32', 'meaning': 'speech_embedding.tflite 출력 16칸(창 12400 · 걸음 1280 = 80ms · /32768) · 가장 오랜 칸 먼저',
                  'audio_span_sec': round((12400 + 15 * 1280) / 16000, 3)},
        'output': {'shape': [1, 1], 'meaning': '부르는 말 점수 0 ~ 1 · openWakeWord 기본 문턱 0.5'},
        'embedding_tflite': {'file': os.path.basename(EMBED_TFLITE), 'sha256': sha256_of(EMBED_TFLITE)},
        'eval': {k: v for k, v in ev_info.items() if k != 'note'},
        'train': load_json(os.path.join(a.work, 'train.json'), {}),
        'features': load_json(os.path.join(feat, 'features.json'), {}),
        'tts': load_json(os.path.join(a.work, 'tts', 'tts.json'), {}),
        'data': {n[len('manifest_'):-5]: load_json(os.path.join(a.work, 'data', n), {})
                 for n in sorted(os.listdir(os.path.join(a.work, 'data'))) if n.startswith('manifest_') and n.endswith('.json')},
        'times_sec': {n[:-5]: load_json(os.path.join(a.work, 'times', n), {}).get('sec')
                      for n in sorted(os.listdir(os.path.join(a.work, 'times'))) if n.endswith('.json')},
        'sources': load_json(os.path.join(HERE, 'sources.json'), {}),
        'run': {k: os.environ.get(k) for k in ('GITHUB_RUN_ID', 'GITHUB_SHA', 'WAKE_INPUTS', 'WAKE_DATA_CACHE')},
    }
    save_json(os.path.join(out, 'info.json'), info)
    clk.done(runtime=lite.runtime, diff=diff)
    if diff > 1e-4:
        raise SystemExit('LiteRT 점수가 torch 와 다름: %g' % diff)


if __name__ == '__main__':
    main()
