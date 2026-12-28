# 분류기 학습 — openWakeWord openwakeword/train.py 의 Model(dnn) · auto_train · train_model 을 같은 값으로 옮김(torch · CPU).
#   구조(train.py:56-83): Flatten → Linear(16×96 → 32) → LayerNorm → ReLU → [Linear(32→32) → LayerNorm → ReLU] × 1 → Linear(32→1) → Sigmoid
#     층 너비 32 = examples/custom_model.yml layer_size · 덩이 1 = Model(n_blocks=1) 기본(train.py:27 · __main__ 이 안 바꿈)
#   손실(train.py:134) = binary_cross_entropy + 무게(양성 1 · negative = 걸음마다 1 → max_negative_weight 로 곧게 오름 · :274 linspace)
#   최적화(train.py:135) = Adam lr 1e-4 · 걸음마다 lr = 데움(steps//5) · 머묾(steps//3) · 코사인 내림(lr_warmup_cosine_decay :167-190)
#   묶음(custom_model.yml batch_n_per_class) = 일반 negative 1024 · adversarial 50 · 양성 50 · 손실 큰 것만(:464-468 negative ≥ 0.001 · 양성 < 0.999)
#     모자라면 128 넘을 때까지 기울기 모음(:489-500 — 원 코드는 마지막 조각만 backward 함 · 여기는 모은 조각을 다 backward [판단 · 뜻 살림])
#   auto_train(:261-366): 1차 steps · lr 1e-4 → 2차 steps/10 · lr 1e-5 → 3차 steps/10 · lr 1e-6 · 차례마다 「fp/시간 > 목표(0.2)면 negative 무게 ×2」(원 코드는 비교 값 best_val_fp 가 1000 고정 = 늘 ×2 · 여기는 --double 1 일 때만)
#     검증(:542-567) 20번 · 고르기 = 검증 때마다 남긴 판 가운데 「헛깸 목표 밑 recall」 이 가장 좋은 판(원 코드 = 정확도 · recall 90 백분위 이상 · fp/시간 10 백분위 이하 묶음 무게 평균 :326-343)
#     max_negative_weight 1500 · target_false_positives_per_hour 0.2(custom_model.yml)
#   걸음 수 = 입력 steps(openWakeWord 노트 예 10000 · 설정 기본 50000).
#   hard negative: openWakeWord 는 묶음 안에서 손실 큰 것만 남기는 「온라인」 뽑기뿐(:463-467 · 위 keep) — 헛깬 창을 따로 모아 다시 넣는 길은 없음(0.6.0 train.py).
#     여기서 더함 [판단 · --hard-neg 0 = 끔 = openWakeWord 그대로]: 학습 negative 이어진 임베딩(features 의 neg_train_stream)을
#     1칸씩 민 창 전부(학습 창은 8칸 걸음 = 그 사이 자리도)로 지금 모델이 점수 매겨 --hard-thr 넘은 창(헛깬 창 · 점수 큰 차례 --hard-max 까지)을
#     「hard_negative」 묶음(걸음마다 --hard-n 개)으로 넣음 · 뽑는 때 = 1차 --hard-at 자리(기본 50 · 75 %) + 2 · 3차 들머리. 검증 · 평가 몫은 안 씀(새지 않음).
#   여러 벌(--variants 무게:hard)을 이어 돌려 검증에서 가장 좋은 벌을 씀 · 무게를 너무 키우면 모든 입력에 같은 점수로 무너질 수 있음(train.json collapsed).
#   내보냄: model.pt(torch) · weights.npz(층 무게 = export_tflite.py 가 읽음) · check.npz(견줄 입력 · torch 점수) · train.json
#   부름: python kws/train.py --work <작업 폴더> --steps 10000
import argparse
import copy
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIM, N_FRAMES, Clock, save_json, say  # noqa: E402


class FCNBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fcn_layer = nn.Linear(d, d)
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(d)

    def forward(self, x):
        return self.relu(self.layer_norm(self.fcn_layer(x)))


class Net(nn.Module):
    def __init__(self, input_shape=(N_FRAMES, DIM), layer_dim=32, n_blocks=1):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(input_shape[0] * input_shape[1], layer_dim)
        self.relu1 = nn.ReLU()
        self.layernorm1 = nn.LayerNorm(layer_dim)
        self.blocks = nn.ModuleList([FCNBlock(layer_dim) for _ in range(n_blocks)])
        self.last_layer = nn.Linear(layer_dim, 1)
        self.last_act = nn.Sigmoid()

    def forward(self, x):
        x = self.relu1(self.layernorm1(self.layer1(self.flatten(x))))
        for b in self.blocks:
            x = b(x)
        return self.last_act(self.last_layer(x))


def lr_at(step, warmup, hold, total, target):
    """openWakeWord train.py:167-190 lr_warmup_cosine_decay."""
    cos = 0.5 * target * (1 + np.cos(np.pi * (step - warmup - hold) / float(max(1, total - warmup - hold))))
    warm = target * (step / max(1, warmup))
    lr = cos
    if hold > 0:
        lr = cos if step > warmup + hold else target
    return float(warm if step < warmup else lr)


class Batches:
    """openWakeWord data.py mmap_batch_generator — 종류마다 정한 수를 차례로(끝 = 처음부터) · 처음 한 번 섞음."""

    def __init__(self, sets, n_per, seed):
        r = np.random.default_rng(seed)
        self.sets = {}
        for k, x in sets.items():
            if len(x):
                self.sets[k] = x[r.permutation(len(x))]
        self.n_per = {k: v for k, v in n_per.items() if k in self.sets}
        self.at = {k: 0 for k in self.sets}
        self.r = r

    def put(self, k, x, n):
        """묶음 종류 하나를 갈아 끼움(hard negative) — 비면 뺌."""
        if len(x):
            self.sets[k] = x[self.r.permutation(len(x))]
            self.n_per[k] = n
            self.at[k] = 0
        else:
            for d in (self.sets, self.n_per, self.at):
                d.pop(k, None)

    def __next__(self):
        X, y = [], []
        for k, n in self.n_per.items():
            d = self.sets[k]
            if self.at[k] >= len(d):
                self.at[k] = 0
            x = d[self.at[k]:self.at[k] + n]
            self.at[k] += len(x)
            X.append(x)
            y += [1.0 if k.startswith('positive') else 0.0] * len(x)
        return torch.from_numpy(np.concatenate(X)), torch.tensor(y)


class Miner:
    """hard negative 뽑기 — 학습 negative 이어진 임베딩의 1칸씩 민 창(파일 경계 넘는 창 뺌)을 지금 모델로 매겨 문턱 넘은 창을 모음."""

    def __init__(self, stream, starts, thr=0.5, max_keep=20000, chunk=8192):
        from numpy.lib.stride_tricks import sliding_window_view
        self.view = sliding_window_view(stream, (N_FRAMES, DIM))[:, 0]  # [T-15, 16, 96] (memmap 그대로 · 복사 0)
        self.idx = np.concatenate([np.arange(a, b - N_FRAMES + 1, dtype=np.int64) for a, b in zip(starts[:-1], starts[1:]) if b - a >= N_FRAMES]
                                  or [np.zeros(0, np.int64)])
        self.thr, self.max_keep, self.chunk = thr, max_keep, chunk
        self.log = []

    def __call__(self, model, at):
        sc = np.empty(len(self.idx), np.float32)
        with torch.no_grad():
            for i in range(0, len(self.idx), self.chunk):
                x = np.ascontiguousarray(self.view[self.idx[i:i + self.chunk]], dtype=np.float32)
                sc[i:i + len(x)] = model(torch.from_numpy(x)).squeeze(-1).numpy()
        hit = np.where(sc >= self.thr)[0]
        keep = hit[np.argsort(-sc[hit], kind='stable')[:self.max_keep]] if len(hit) else hit
        x = np.ascontiguousarray(self.view[self.idx[np.sort(keep)]], dtype=np.float32) if len(keep) else np.zeros((0, N_FRAMES, DIM), np.float32)
        row = {'at': at, 'scored': int(len(self.idx)), 'found': int(len(hit)), 'kept': int(len(keep)), 'thr': self.thr,
               'found_per_hour': round(len(hit) / max(1e-9, len(self.idx) * 0.08 / 3600), 2)}
        self.log.append(row)
        say('hard negative', row)
        return x


class Trainer:
    def __init__(self, model, val_pos, val_neg, fp_windows, fp_hours, chunk=8192, pocket=None, fa_goal=0.5, adv_goal=1.0, noise=None):
        self.model = model
        self.noise = None if noise is None else torch.from_numpy(np.asarray(noise, np.float32))
        self.opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        self.hist = {'loss': [], 'val_accuracy': [], 'val_recall': [], 'val_n_fp': [], 'val_fp_per_hr': []}
        self.best_models, self.best_scores = [], []
        self.ckpts = []  # 검증 때마다 한 벌(무게 · 헛깸 목표 밑 문턱에서의 recall) = 고르는 잣대
        self.best_val_fp = 1000
        self.X_val = torch.from_numpy(np.concatenate([val_pos, val_neg]))
        self.y_val = torch.cat([torch.ones(len(val_pos)), torch.zeros(len(val_neg))])
        self.pocket = None if pocket is None else tuple(torch.from_numpy(v) for v in pocket)  # (양성, 헷갈릴 말) 주머니 벌
        self.fa_goal, self.adv_goal = fa_goal, adv_goal
        self.fp_windows = fp_windows
        self.fp_hours = max(fp_hours, 1e-6)
        self.chunk = chunk

    def fp_count(self, model):
        n = 0
        with torch.no_grad():
            for i in range(0, len(self.fp_windows), self.chunk):
                p = model(torch.from_numpy(self.fp_windows[i:i + self.chunk])).squeeze(-1)
                n += int((p >= 0.5).sum())  # :100 fp = (y - pred <= -0.5) · y = 0
        return n

    def recall_at_fa(self, model):
        """검증 negative 에서 헛깬 창이 fa_goal/시간 밑 + 헷갈릴 말 깸이 adv_goal 밑이 되는 가장 낮은 문턱 → 그 문턱에서 검증 양성 recall(문턱에 안 매인 잣대).
        주머니 벌이 있으면 recall = 맨 소리 · 주머니 반반(한쪽만 좋아진 판을 안 고르게)."""
        sc = []
        with torch.no_grad():
            for i in range(0, len(self.fp_windows), self.chunk):
                sc.append(model(torch.from_numpy(self.fp_windows[i:i + self.chunk])).squeeze(-1).numpy())
            pp = model(self.X_val[self.y_val == 1]).squeeze(-1).numpy()
            av = [model(self.X_val[self.y_val == 0]).squeeze(-1).numpy()]
            pq = None
            if self.pocket is not None:
                pq = model(self.pocket[0]).squeeze(-1).numpy()
                av.append(model(self.pocket[1]).squeeze(-1).numpy())
        av = np.sort(np.concatenate(av))[::-1]
        sc = np.sort(np.concatenate(sc))[::-1] if sc else np.zeros(1, np.float32)
        k = min(len(sc) - 1, int(self.fa_goal * self.fp_hours))
        # 문턱 바닥 0.1 = 점수가 다 0 근처로 굳은(무너진) 벌이 뽑히지 않게
        low = max(float(sc[k]) + 1e-6, 0.1 if self.adv_goal >= 1 else 0.01)

        def at(goal):
            return max(low, float(av[min(len(av) - 1, int(goal * len(av)))]) + 1e-6) if len(av) and goal < 1 else low

        def rec(t):
            r = float((pp > t).mean())
            q = float((pq > t).mean()) if pq is not None and len(pq) else None
            return r, q, r if q is None else (r + q) / 2
        thr = at(self.adv_goal)
        if not len(pp):
            return 0.0, thr
        self.parts = rec(thr)[:2]
        # 고르는 점수 = 헷갈릴 말 목표의 반 · 그대로 · 한 배 반 세 자리 평균(문턱 한 자리에 안 흔들리게)
        return float(np.mean([rec(at(self.adv_goal * f))[2] for f in ((0.5, 1.0, 1.5) if self.adv_goal < 1 else (1.0,))])), thr

    def validate(self, step):
        m = self.model
        with torch.no_grad():
            p = m(self.X_val).squeeze(-1)
        pred = (p >= 0.5).float()
        pos = self.y_val == 1
        recall = float(pred[pos].mean()) if pos.any() else 0.0
        acc = float((pred == self.y_val).float().mean())
        n_fp_val = int(((self.y_val == 0) & (pred == 1)).sum())
        fph = self.fp_count(m) / self.fp_hours
        self.hist['val_accuracy'].append(acc)
        self.hist['val_recall'].append(recall)
        self.hist['val_n_fp'].append(n_fp_val)
        self.hist['val_fp_per_hr'].append(fph)
        # :557-567 저장 규칙
        if n_fp_val <= np.percentile(self.hist['val_n_fp'], 50) and recall >= np.percentile(self.hist['val_recall'], 5):
            self.best_models.append(copy.deepcopy(m))
            self.best_scores.append({'step': step, 'val_n_fp': n_fp_val, 'val_recall': recall, 'val_accuracy': acc, 'val_fp_per_hr': fph})
        ra, thr = self.recall_at_fa(m)
        self.ckpts.append({'step': step, 'recall_at_fa': ra, 'thr': thr, 'sd': copy.deepcopy(m.state_dict())})
        say('검증 걸음', step, '정확도 %.3f · recall %.3f · 헷갈릴 말 fp %d · fp/시간 %.2f · 헛깸 목표 밑 recall %.3f(문턱 %.4f)' % (acc, recall, n_fp_val, fph, ra, thr))

    def train(self, batches, max_steps, warmup, hold, lr, neg_w, val_steps, hooks=None):
        m = self.model
        acc_n = 0
        val_steps = set(int(v) for v in val_steps)
        hooks = hooks or {}
        self.opt.zero_grad()
        for step in range(int(max_steps)):
            if step in hooks:
                hooks[step](m)
            x, y = next(batches)
            if self.noise is not None:  # 임베딩 흔듦 — 합성 목소리를 외우지 않게(칸 표준편차의 noise 배)
                x = x + torch.randn_like(x) * self.noise
            for g in self.opt.param_groups:
                g['lr'] = lr_at(step, warmup, hold, max_steps, lr)
            p = m(x).squeeze(-1)
            keep = ((y == 0) & (p >= 0.001)) | ((y == 1) & (p < 0.999))
            p, y = p[keep], y[keep]
            if len(p):
                w = torch.where(y == 1, torch.ones_like(y), torch.full_like(y, float(neg_w[min(step, len(neg_w) - 1)])))
                loss = nn.functional.binary_cross_entropy(p, y, w)
                loss.backward()
                acc_n += len(p)
                if acc_n >= 128:
                    self.opt.step()
                    self.opt.zero_grad()
                    acc_n = 0
                    self.hist['loss'].append(float(loss))
            if step in val_steps and step > 1:
                self.validate(step)

    def auto_train(self, batches, steps, max_negative_weight=1500, target_fp_per_hour=0.2, miner=None, hard_at=(), hard_n=128, double=False):
        lr = 1e-4
        w = np.linspace(1, max_negative_weight, int(steps))

        def mine(tag):
            def f(model):
                model.eval()
                batches.put('hard_negative', miner(model, tag), hard_n)
                model.train()
            return f
        hooks = {int(steps * f): mine('r1@%d%%' % round(f * 100)) for f in hard_at} if miner else {}
        self.train(batches, steps, steps // 5, steps // 3, lr, w, np.linspace(steps - int(steps * 0.25), steps, 20).astype(np.int64), hooks)
        for k in (2, 3):
            if miner:
                mine('r%d' % k)(self.model)
            lr /= 10
            if k == 2:
                steps = steps / 10
            if double and self.best_val_fp > target_fp_per_hour:  # 무게가 너무 커지면 무너짐(recall 0) → 기본 끔
                max_negative_weight *= 2
                say('negative 무게 올림', max_negative_weight)
            w = np.linspace(1, max_negative_weight, int(steps))
            self.train(batches, steps, int(steps) // 5, int(steps) // 3, lr, w, np.linspace(1, steps, 20).astype(np.int64))
        # 고르기: 헛깸 목표 밑 recall 이 가장 좋은 판 · 그 0.02 안 판들을 평균 → 평균이 더 나쁘면 가장 좋은 한 판
        if self.ckpts:
            top = max(c['recall_at_fa'] for c in self.ckpts)
            pick = [c for c in self.ckpts if c['recall_at_fa'] >= top - 0.02]
            one = copy.deepcopy(self.model)
            one.load_state_dict(max(pick, key=lambda c: (c['recall_at_fa'], c['step']))['sd'])
            avg = copy.deepcopy(self.model)
            sd = avg.state_dict()
            for k in sd:
                sd[k] = sum(c['sd'][k] for c in pick) / len(pick)
            avg.load_state_dict(sd)
            one.eval(), avg.eval()
            ra_avg, ra_one = self.recall_at_fa(avg)[0], self.recall_at_fa(one)[0]
            say('고른 판', len(pick), '평균 recall %.3f · 한 판 %.3f' % (ra_avg, ra_one))
            return (avg, len(pick), max_negative_weight) if ra_avg >= ra_one else (one, 1, max_negative_weight)
        acc_p = np.percentile(self.hist['val_accuracy'], 90)
        rec_p = np.percentile(self.hist['val_recall'], 90)
        fp_p = np.percentile(self.hist['val_fp_per_hr'], 10)
        pick = [mm for mm, s in zip(self.best_models, self.best_scores)
                if s['val_accuracy'] >= acc_p and s['val_recall'] >= rec_p and s['val_fp_per_hr'] <= fp_p]
        if pick:
            avg = copy.deepcopy(pick[0])
            sd = avg.state_dict()
            for k in sd:
                sd[k] = sum(mm.state_dict()[k] for mm in pick) / len(pick)
            avg.load_state_dict(sd)
        else:
            avg = self.model
        return avg, len(pick), max_negative_weight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--layer-dim', type=int, default=32)
    ap.add_argument('--max-negative-weight', type=float, default=1500)
    ap.add_argument('--target-fp-per-hour', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--threads', type=int, default=os.cpu_count() or 2)
    ap.add_argument('--hard-neg', type=int, default=1, help='1 = hard negative 뽑기 켬 · 0 = 끔(openWakeWord 그대로)')
    ap.add_argument('--hard-thr', type=float, default=0.5, help='이 점수 넘은 학습 negative 창 = 헛깬 창')
    ap.add_argument('--hard-max', type=int, default=20000)
    ap.add_argument('--hard-n', type=int, default=128, help='걸음마다 묶음에 넣는 hard negative 수')
    ap.add_argument('--variants', default='100:1,30:1,10:1,3:1,100:1:0.3,30:1:0.3,10:1:0.3,3:1:0.3,100:1:0.6,30:1:0.6,10:1:0.6,3:1:0.6',
                    help='무게:hard[:임베딩 흔듦](0 = --max-negative-weight) 쉼표로 여러 벌')
    ap.add_argument('--fa-goal', type=float, default=0.25, help='고르는 잣대: 검증 negative 헛깬 창/시간')
    ap.add_argument('--adv-goal', type=float, default=0.08, help='고르는 잣대: 검증 헷갈릴 말 깸 비율(1 = 안 봄)')
    ap.add_argument('--calibrate', type=int, default=1, help='1 = 고른 문턱이 0.5 가 되게(높든 낮든) 마지막 층 치우침을 옮김(점수 차례는 그대로)')
    ap.add_argument('--double', type=int, default=0, help='1 = 2 · 3차에 negative 무게 ×2(openWakeWord 원 동작 · 무너지기 쉬움)')
    ap.add_argument('--hard-at', default='0.5,0.75', help='1차 걸음 중 뽑는 자리(비율) — 2 · 3차 들머리는 늘 뽑음')
    a = ap.parse_args()
    clk = Clock(a.work, 'train')
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    feat = os.path.join(a.work, 'feat')
    ld = lambda n: np.load(os.path.join(feat, n + '.npy'))  # noqa: E731
    pos, adv = ld('pos_train'), ld('adv_train')
    neg = np.load(os.path.join(feat, 'neg_train.npy'), mmap_mode='r')  # Batches 가 섞으며 한 벌만 기억에 올림
    vpos, vadv, vneg = ld('pos_val'), ld('adv_val'), ld('neg_val')
    from common import load_json
    fj = load_json(os.path.join(feat, 'features.json'), {})
    pk = None
    if os.path.exists(os.path.join(feat, 'pos_train_pocket.npy')):
        pk = {k: ld(k + '_pocket') for k in ('pos_train', 'adv_train', 'pos_val', 'adv_val')}
        say('주머니 벌', {k: v.shape for k, v in pk.items()})
    fp_hours = fj.get('neg_val', {}).get('hours', 0) or (len(vneg) * 0.08 / 3600)
    say('학습 자료', 'pos', pos.shape, 'adv', adv.shape, 'neg', neg.shape, '검증 pos', vpos.shape, 'adv', vadv.shape, 'fp 창', vneg.shape, fp_hours, '시간')
    hard_at = tuple(float(v) for v in a.hard_at.split(',') if v)
    sp = os.path.join(feat, 'neg_train_stream.npy')
    if a.hard_neg and not os.path.exists(sp):
        say('hard negative 끔 — neg_train_stream.npy 없음')
    # 여러 벌을 한 번에 돌려(한 벌 = 1 ~ 2분) 검증에서 「헛깸 목표 밑 recall」 가장 좋은 벌을 씀 — 시험 자료는 안 봄
    variants, tried = [], []
    for part in a.variants.split(','):
        w, h, z = (part.split(':') + ['0'])[:3]
        variants.append((float(w) if float(w) > 0 else a.max_negative_weight, int(h) and a.hard_neg and os.path.exists(sp), float(z)))
    dim_sd = neg[np.random.default_rng(a.seed).integers(0, len(neg), min(4000, len(neg)))].reshape(-1, DIM).std(0) if len(neg) else np.ones(DIM)
    keep = {}
    best = tr = miner = None
    n_avg = mnw = 0
    for vi, (w, h, z) in enumerate(variants):
        torch.manual_seed(a.seed)
        model = Net((N_FRAMES, DIM), a.layer_dim, 1)
        t = Trainer(model, vpos, vadv, vneg, fp_hours, pocket=(pk['pos_val'], pk['adv_val']) if pk else None, fa_goal=a.fa_goal, adv_goal=a.adv_goal,
                    noise=dim_sd * z if z else None)
        sets, n_per = {'general': neg, 'adversarial_negative': adv, 'positive': pos}, {'general': 1024, 'adversarial_negative': 50, 'positive': 50}
        if pk:  # 맨 소리 50 : 50 은 그대로 두고 주머니 벌을 덧붙임(맨 소리 몫이 줄지 않게)
            sets.update(adversarial_pocket=pk['adv_train'], positive_pocket=pk['pos_train'])
            n_per.update(adversarial_pocket=30, positive_pocket=30)
        batches = Batches(sets, n_per, a.seed)
        mi = Miner(np.load(sp, mmap_mode='r'), np.load(os.path.join(feat, 'neg_train_starts.npy')), a.hard_thr, a.hard_max) if h else None
        b, n, m2 = t.auto_train(batches, a.steps, w, a.target_fp_per_hour, mi, hard_at, a.hard_n, bool(a.double))
        b.eval()
        ra, thr = t.recall_at_fa(b)
        row = {'recall_bare_pocket': [None if v is None else round(v, 4) for v in t.parts], 'max_negative_weight': w, 'hard_neg': bool(h), 'noise': z, 'recall_at_fa_val': round(ra, 4), 'thr_val': round(thr, 5), 'averaged': n,
               'hard_rounds': mi.log if mi else []}
        tried.append(row)
        keep.update({'%d/%s' % (vi, k): v.detach().numpy().copy() for k, v in b.state_dict().items()})
        say('벌', vi, row)
        if best is None or ra > best_ra:
            best_thr = thr
            best, best_ra, tr, miner, n_avg, mnw = b, ra, t, mi, n, m2
        t.ckpts = []
    best.eval()
    moved = 0.0
    if a.calibrate and 0 < best_thr < 1:
        moved = float(np.log(best_thr / (1 - best_thr)))
        with torch.no_grad():
            best.last_layer.bias -= moved
        say('문턱 %.4f → 0.5 로 옮김(치우침 %+.3f)' % (best_thr, -moved))
    out = os.path.join(a.work, 'out')
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'variants.npz'), **keep)  # 여러 벌의 무게(눈금 맞추기 앞) — 다른 평가 소리로 견줄 때
    torch.save(best.state_dict(), os.path.join(a.work, 'model.pt'))
    sd = {k: v.detach().numpy() for k, v in best.state_dict().items()}
    np.savez(os.path.join(a.work, 'weights.npz'), **sd)
    r = np.random.default_rng(0)
    chk = np.concatenate([vpos[:8], vadv[:8], vneg[:16], r.standard_normal((8, N_FRAMES, DIM)).astype(np.float32) * 10]).astype(np.float32)
    with torch.no_grad():
        ref = best(torch.from_numpy(chk)).numpy().reshape(-1)
    np.savez(os.path.join(a.work, 'check.npz'), x=chk, y=ref)
    tr.model = best
    tr.validate(-1)
    # 무너짐 확인: 모든 입력에 같은 점수(은닉 ReLU 가 다 죽음) = 학습 실패
    with torch.no_grad():
        spread = float(best(torch.from_numpy(np.concatenate([vpos, vadv, vneg[:2000]]))).std())
    collapsed = spread < 1e-4 or best_ra <= 0.0
    if collapsed:
        say('경고: 점수가 입력과 상관없이 같음(무너짐) — max_negative_weight 를 낮춰 다시 · 양성 수를 늘림')
    info = {'collapsed': collapsed, 'score_std_val': spread, 'steps': a.steps, 'total_steps': int(a.steps + 2 * int(a.steps / 10)), 'layer_dim': a.layer_dim, 'n_blocks': 1,
            'params': int(sum(p.numel() for p in best.parameters())), 'averaged_checkpoints': n_avg, 'recall_at_fa_val': round(best_ra, 4), 'thr_val': round(best_thr, 5), 'bias_moved': round(moved, 4), 'variants': tried, 'final_max_negative_weight': mnw,
            'fp_val_hours': round(fp_hours, 3), 'final_val': {k: v[-1] for k, v in tr.hist.items() if v and k != 'loss'},
            'train_counts': {'positive': int(len(pos)), 'adversarial_negative': int(len(adv)), 'general_negative_windows': int(len(neg))},
            'hard_negative': {'on': bool(miner), 'thr': a.hard_thr, 'max': a.hard_max, 'n_per_batch': a.hard_n, 'at': a.hard_at,
                              'rounds': miner.log if miner else []}}
    save_json(os.path.join(a.work, 'train.json'), info)
    clk.done(**{k: v for k, v in info.items() if k != 'final_val'})


if __name__ == '__main__':
    main()
