# 학습 길 앞쪽 시험(밖 망 0 · GPU 0 · torch 없어도 됨) — 워크플로는 안 부름.
#   1) fake_data.py --archives 로 가짜 원본 묶음 셋을 만들고, 이 대본이 띄운 로컬 HTTP(범위 받기 · 길이 · 고친 날 · 가끔 500)를 거울로 삼아
#      fetch_data.py 를 그대로 돌림: 거울 셋 = 좋은 것(가끔 끊김) · 다른 파일(길이 다름 = 빠져야 함) · 죽은 주소.
#      작은 조각(--chunk-mb 0.2)으로 여러 연결 · 조각 다시 받기 · 차례 맞춤을 지나게 함.
#      봄: manifest 셋 · 참조 화자 몫(학습 / 검증 / 평가 안 겹침) · 「보이스」 든 문장 빠짐 · MUSAN NC/SA 파일 지움 · 평가 몫이 학습 몫과 따로 참 · 다른 파일 거울이 빠짐.
#   2) --check-cache: 온전 = 0 · manifest 하나 지우면 1(워크플로가 다시 받는 길).
#   3) tts.py --engine fake_ov: 음색 바꿈이 못 올라오면(openvoice · torch · 무게 없음) fake 단독으로 떨어져 끝까지 · tts.json 에 fallback 까닭.
#      (openvoice 가 깔린 곳이면 바꿈이 실제로 돌고 sec_convert_mean 이 찍힘 — 그때는 떨어짐 대신 그 값을 봄.)
#   3b) 합성 끊어 이어 하기: 한 과정 · 7개마다 새 과정 · 기억 문턱(가짜 샘)에서 새 과정 → 소리 바이트 · tts.json 같음.
#   4) 풀 받기: neg_hours 와 무관한 풀 · 배경 몫(noise · music 만) · 20분짜리 긴 MUSAN 파일이 있어도 최대 RSS 가 낮음(흘려 꺼냄) ·
#      디스크 지킴(--min-free-gb 를 크게 = 쓰기 멈춤 · disk_stop · check-cache 1).
#   5) neg_select: 큰 neg_hours = 잡음 · 음악이 풀을 넘음 → 있는 만큼 + 변형(진짜의 aug_max 배까지) · 검증 · 평가 증강 0 · 양성 배경과 negative 안 겹침 · 작은 neg_hours = 증강 0.
#   6) 합성 캐시: 지문 · --check-cache(됨 0 · n_pos 바뀜 1 · 파일 빠짐 1 · 다른 작업 폴더로 옮겨 되살려도 0).
#   7) (torch · audiomentations · ai-edge-litert 와 assets/speech_embedding.tflite 가 있는 곳만) features.py → train.py 짧게: hard negative 뽑기가 1칸 창을 다 훑고 기록 · 끄면 기록 0 ·
#      평가 묶음에 작은 소리(q20 · q30 · 10dB 잡음 위) · 먼 소리(far) 가 생기고 · 학습 증강이 울림 · 먼 말을 실제로 걺.
#   8) 크기 · 울림: 큰 방 RIR 받음 · 큰 방 없는 캐시 = check-cache 1 · 학습 negative 크기가 LEVEL_DB 안에 퍼짐(검증 · 평가 = 그대로) ·
#      features 의 far_rir(곧은 소리만 줄임) · eval_clip(크기 = 통째 · SNR 그대로) · evaluate 둘째 표 · 고르는 줄(numpy 만 · 가짜 점수기).
#   부름: python kws/selftest.py [--keep <폴더>]   · 끝 = 「selftest ok」 · 실패 = 0 아닌 끝 코드
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))


def serve(root, flaky_every=25):
    """root/<이름 칸>/resources/<번호>/<파일> 을 내는 범위 받기 서버. 이름 칸 'good' = flaky_every 번째 범위 요청마다 500."""
    count = {'n': 0}
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _file(self):
            p = os.path.normpath(os.path.join(root, self.path.split('?')[0].lstrip('/')))
            return p if p.startswith(root) and os.path.isfile(p) else None

        def _head(self, p, code, length, extra=None):
            self.send_response(code)
            self.send_header('Content-Length', str(length))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Last-Modified', formatdate(os.path.getmtime(p), usegmt=True))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()

        def do_HEAD(self):
            p = self._file()
            if not p:
                self.send_error(404)
                return
            self._head(p, 200, os.path.getsize(p))

        def do_GET(self):
            p = self._file()
            if not p:
                self.send_error(404)
                return
            size = os.path.getsize(p)
            rg = self.headers.get('Range')
            if not rg:
                self._head(p, 200, size)
                with open(p, 'rb') as f:
                    shutil.copyfileobj(f, self.wfile)
                return
            a, b = rg.split('=')[1].split('-')
            a = int(a)
            b = min(size - 1, int(b)) if b else size - 1
            if '/good/' in self.path and a > 0:
                with lock:
                    count['n'] += 1
                    bad = count['n'] % flaky_every == 0
                if bad:
                    self.send_error(500)
                    return
            self._head(p, 206, b - a + 1, {'Content-Range': 'bytes %d-%d/%d' % (a, b, size)})
            with open(p, 'rb') as f:
                f.seek(a)
                self.wfile.write(f.read(b - a + 1))

    srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, count


def run(args, **kw):
    print('$', ' '.join(args[1:]), flush=True)
    r = subprocess.run(args, text=True, capture_output=True, **kw)
    tail = (r.stdout + r.stderr).splitlines()[-25:]
    print('\n'.join('   ' + t for t in tail), flush=True)
    return r.returncode


def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', help='작업 폴더를 여기 남김(없으면 임시 · 지움)')
    a = ap.parse_args()
    base = a.keep or tempfile.mkdtemp(prefix='wake-selftest-')
    os.makedirs(base, exist_ok=True)
    py = [sys.executable, '-I']
    arch = os.path.join(base, 'srv')
    good = os.path.join(arch, 'good', 'resources')
    other = os.path.join(arch, 'other', 'resources')
    work = os.path.join(base, 'work')
    shutil.rmtree(work, ignore_errors=True)
    fails = []

    def check(ok, what):
        print(('  ok   ' if ok else '  FAIL ') + what, flush=True)
        if not ok:
            fails.append(what)

    assert run(py + [os.path.join(HERE, 'fake_data.py'), '--archives', os.path.join(base, 'raw')]) == 0
    for num, name in (('40', 'zeroth_korean.tar.gz'), ('17', 'musan.tar.gz'), ('28', 'rirs_noises.zip')):
        for d in (good, other):
            os.makedirs(os.path.join(d, num), exist_ok=True)
        src = os.path.join(base, 'raw', name)
        shutil.copy(src, os.path.join(good, num, name))
        with open(src, 'rb') as f, open(os.path.join(other, num, name), 'wb') as g:
            g.write(f.read()[:-1000])  # 다른 파일(길이 다름)
    srv, count = serve(arch)
    host = 'http://127.0.0.1:%d' % srv.server_address[1]

    def urls(num, name):
        # 다른 파일 거울을 두 번 넣어도 다수 = 좋은 것이 되도록 좋은 것도 두 이름(같은 파일)
        return ','.join(['%s/other/resources/%s/%s' % (host, num, name), '%s/good/resources/%s/%s' % (host, num, name),
                         '%s/good/resources/%s/%s?b' % (host, num, name), 'http://127.0.0.1:9/resources/%s/%s' % (num, name)])

    # 1) 받기
    rc = run(py + [os.path.join(HERE, 'fetch_data.py'), '--work', work, '--n-voices', '4', '--n-val-voices', '1',
                   '--pool-ko-hours', '0.01', '--ko-test-hours', '0.06', '--chunk-mb', '0.2', '--conns', '3',
                   '--urls-zeroth', urls('40', 'zeroth_korean.tar.gz'), '--urls-musan', urls('17', 'musan.tar.gz'),
                   '--urls-rir', urls('28', 'rirs_noises.zip'), '--rir-rooms', '10,2,2', '--rir-per-room', '2'])
    check(rc == 0, 'fetch_data rc=0')
    d = os.path.join(work, 'data')
    if rc == 0:
        z = load(os.path.join(d, 'manifest_zeroth.json'))
        m = load(os.path.join(d, 'manifest_musan.json'))
        r = load(os.path.join(d, 'manifest_rir.json'))
        sp = z['speakers']
        check(z['refs'].get('train') == 4 and z['refs'].get('val') == 1 and z['refs'].get('test') == 10, '참조 화자 수 4 · 1 · 10: %s' % z['refs'])
        check(not (set(sp['train']) & set(sp['val'])) and not (set(sp['train']) & set(sp['test'])) and not (set(sp['val']) & set(sp['test'])),
              '참조 화자 몫 안 겹침')
        check(all(s.startswith('9') for s in sp['test']) and not any(s.startswith('9') for s in sp['train'] + sp['val']),
              '평가 화자 = test_data_01 만')
        negsp = z['neg_speakers']
        check(not (set(negsp['test']) & set(negsp['train'] + negsp['val'])), '한국어 negative 평가 화자 ≠ 학습 · 검증 화자')
        check(z['dropped_utts'] > 0, '「보이스」 든 문장 빠짐 %s' % z['dropped_utts'])
        check(z['ko_min']['test'] > z['ko_min']['val'], '평가 한국어 몫이 검증보다 큼(따로 참) %s' % z['ko_min'])
        check(m['license_removed_n'] > 0 and all('-0003' in x for x in m['license_removed']), 'MUSAN BY-SA 파일 지움 %s' % m['license_removed'])
        check(all(m['min'].get('%s/test' % c, 0) > 0 and m['min'].get('%s/val' % c, 0) > 0 for c in ('music', 'noise', 'speech')), 'MUSAN 평가 · 검증 몫 있음 %s' % m['min'])
        check(m['min'].get('noise/bg', 0) > 0 and m['min'].get('music/bg', 0) > 0 and 'speech/bg' not in m['min'], '배경 몫 = noise · music 만 %s' % m['min'])
        check(m['longest_file_min'] >= 19 and m['rss_peak_mb'] < 150, '긴 파일 %s분이 있어도 받기 최대 RSS %sMB < 150(흘려 꺼냄)'
              % (m['longest_file_min'], m['rss_peak_mb']))
        check(m['files'] + m['license_removed_n'] == 6 * 24 + 1 and not m['disk_stop'] and m['bad_wav_n'] == 0,
              'MUSAN 풀 = 허용 파일 전부(%s + 지움 %s) · 디스크 지킴 안 걸림' % (m['files'], m['license_removed_n']))
        for name, man in (('zeroth', z), ('musan', m)):
            dl = man['download']
            bad = [p for p in dl['mirrors'] if '/other/' in p['url']]
            check(bad and not bad[0]['ok'] and '다른 파일' in bad[0].get('err', ''), '%s 다른 파일 거울 빠짐' % name)
            check('/good/' in dl['url'] and sum(dl['chunks_by_mirror'].values()) > 3 and (name != 'musan' or dl['retries'] > 0),
                  '%s 여러 조각 · 끊긴 조각 다시(%s번)' % (name, dl['retries']))
        check(r['files'] > 0 and '/good/' in r['url'], 'RIR 받음 %s' % r['files'])
        lk = r.get('files_by_kind', {}).get('largeroom', {})
        check(sum(lk.values()) == 4 and r['rooms'].get('largeroom') == 2, '큰 방 RIR 받음(2방 × 2) %s' % lk)
    print('  범위 요청', count['n'], '번(좋은 거울)')
    srv.shutdown()

    # 2) 캐시 확인
    check(run(py + [os.path.join(HERE, 'fetch_data.py'), '--work', work, '--check-cache']) == 0, 'check-cache 온전 = 0')
    mz = os.path.join(d, 'manifest_rir.json')
    if os.path.exists(mz):
        os.rename(mz, mz + '.x')
        check(run(py + [os.path.join(HERE, 'fetch_data.py'), '--work', work, '--check-cache']) == 1, 'check-cache 모자람 = 1')
        os.rename(mz + '.x', mz)
    # 2a) 큰 방 RIR 없는 캐시 = 모자람 1 → 워크플로가 다시 받음
    large = [os.path.join(d, 'rir', sp, n) for sp in ('train', 'test') if os.path.isdir(os.path.join(d, 'rir', sp))
             for n in os.listdir(os.path.join(d, 'rir', sp)) if n.startswith('largeroom_')]
    if large:
        for f in large:
            os.rename(f, f + '.x')
        check(run(py + [os.path.join(HERE, 'fetch_data.py'), '--work', work, '--check-cache']) == 1, 'check-cache 큰 방 없음 = 1')
        for f in large:
            os.rename(f + '.x', f)

    # 2b) 디스크 지킴 — 빈 곳 한도를 터무니없이 크게 → 쓰기 멈춤 · disk_stop · check-cache 1(모자람)
    srv, _ = serve(arch)
    host = 'http://127.0.0.1:%d' % srv.server_address[1]
    work_d = os.path.join(base, 'work_disk')
    shutil.rmtree(work_d, ignore_errors=True)
    rc = run(py + [os.path.join(HERE, 'fetch_data.py'), '--work', work_d, '--only', 'musan', '--min-free-gb', '1e9', '--chunk-mb', '0.5',
                   '--urls-musan', urls('17', 'musan.tar.gz')])
    md = load(os.path.join(work_d, 'data', 'manifest_musan.json')) if rc == 0 else {}
    check(rc == 0 and md.get('disk_stop') and md.get('files') == 0 and md.get('license_heads'),
          '디스크 지킴: 쓰기 0 · disk_stop · LICENSE 는 끝까지 읽음 %s' % {k: md.get(k) for k in ('disk_stop', 'files', 'stop')})
    srv.shutdown()

    # 5) neg_select — 큰 neg_hours(풀 넘음 → 있는 만큼 + 변형) · 작은 neg_hours(증강 0) · 배경과 안 겹침
    def nsel(h, aug_max='3'):
        r_ = run(py + [os.path.join(HERE, 'neg_select.py'), '--work', work, '--neg-hours', str(h), '--eval-hours', '0.05', '--aug-max', aug_max])
        return load(os.path.join(work, 'negsel', 'plan.json')) if r_ == 0 else None
    big = nsel(5)
    check(big is not None, 'neg_select 큰 몫 rc=0')
    if big:
        tr = big['splits']['train']
        for src in ('musan_noise', 'musan_music'):
            r_ = tr[src]
            check(r_['aug_h'] > 0 and r_['aug_h'] <= 2 * r_['real_h'] + 0.01 and r_['short_h'] > 0,
                  '%s 풀 넘음 → 진짜 %s + 변형 %s(≤ 2배) · 모자람 %s 시간' % (src, r_['real_h'], r_['aug_h'], r_['short_h']))
        check(tr['ko']['aug_h'] == 0 and tr['musan_speech']['aug_h'] == 0, '한국어 · MUSAN 말 = 증강 0(있는 만큼)')
        check(all(v['aug_h'] == 0 for sp in ('val', 'test') for v in big['splits'][sp].values()), '검증 · 평가 증강 0')
        check(big['bg_overlap'] == 0 and big['bg']['split'] == 'bg' and big['bg']['files'] > 0, '양성 배경(bg 몫 %s개)과 negative 안 겹침' % big['bg']['files'])
        # 8) 크기 — 학습 negative = 풀 파일보다 LEVEL_DB 만큼 작게(퍼짐) · 검증 · 평가 = 풀 그대로(같은 inode)
        import numpy as np
        sys.path.insert(0, HERE)
        from common import read_wav, wav_list
        lo, hi = big['level_db']
        ratios, rev = [], 0
        for src in ('ko', 'musan_speech', 'musan_music', 'musan_noise'):
            for f in wav_list(os.path.join(work, 'negsel', 'train', src)):
                n = os.path.basename(f)
                if n.startswith('aug'):
                    continue
                orig = [q for q in (os.path.join(d, 'neg', 'train', n), *(os.path.join(d, 'musan', c, 'train', n) for c in ('speech', 'music', 'noise')))
                        if os.path.exists(q)]
                if not orig:
                    continue
                a_, b_ = read_wav(orig[0]), read_wav(f)
                ratios.append(20 * np.log10((np.sqrt(np.mean(b_ ** 2)) + 1e-9) / (np.sqrt(np.mean(a_ ** 2)) + 1e-9)))
        rev = sum(tr[s_].get('reverb_files', 0) for s_ in ('ko', 'musan_speech'))
        check(len(ratios) >= 10 and min(ratios) < lo + 12 and max(ratios) > hi - 12 and all(lo - 3 < x < hi + 3 for x in ratios),
              '학습 negative 크기 퍼짐 %d개 %.1f ~ %.1f dB(LEVEL_DB %s ~ %s)' % (len(ratios), min(ratios or [0]), max(ratios or [0]), lo, hi))
        check(all('level_db_min' in tr[s_] for s_ in tr if tr[s_]['files']) and rev >= 1 and
              all(tr[s_].get('reverb_files', 0) == 0 for s_ in ('musan_music', 'musan_noise')), '학습 negative 말만 울림 %d개 · plan 에 크기 적음' % rev)
        same = []
        for sp in ('val', 'test'):
            for f in wav_list(os.path.join(work, 'negsel', sp, 'ko')):
                same.append(os.path.samefile(f, os.path.join(d, 'neg', sp, os.path.basename(f))))
        check(same and all(same), '검증 · 평가 negative = 풀 그대로(굳은 연결 %d개)' % len(same))
    small = nsel(0.002)
    if small:
        check(all(v['aug_h'] == 0 for v in small['splits']['train'].values()) and small['splits']['train']['musan_music']['files'] >= 1,
              '작은 몫 = 증강 0 · 풀 안에서 고름')

    # 3) 합성 — fake_ov(음색 바꿈 떨어짐 길 또는 실제 바꿈)
    rc = run(py + [os.path.join(HERE, 'tts.py'), '--work', work, '--engine', 'fake_ov', '--n-pos', '40', '--budget-min', '5', '--threads', '2'])
    check(rc == 0, 'tts fake_ov rc=0')
    t = load(os.path.join(work, 'tts', 'tts.json')) if rc == 0 else {}
    if t:
        if t.get('fallback'):
            check(t['engine_used'] == 'fake' and t['sets']['pos_train']['made'] >= 20, '음색 바꿈 떨어짐 → fake 단독 끝까지: %s' % t['fallback'][:80])
        else:
            check(t['engine_used'] == 'fake_ov' and t['converted'] > 0 and t['sec_convert_mean'] is not None,
                  '음색 바꿈 실제로 돎 · 바꿈 %s초/표본' % t.get('sec_convert_mean'))
        vt = t['voices_n']
        check(vt.get('pos_train', 0) >= 1 and vt.get('pos_test', 0) >= 1, '목소리 수 기록 %s' % vt)
        if not t.get('fallback'):
            tr = set(t['sets']['pos_train']['voices']) - {'base'}
            te = set(t['sets']['pos_test']['voices']) - {'base'}
            check(not (tr & te), '바꾼 목소리 학습 ≠ 평가')
    # 3b) 합성 끊어 이어 하기 —
    #     한 과정(몫 무한) · 7개마다 새 과정 · 기억 문턱(가짜 샘 표본마다 50MB)에서 새 과정 = 소리 파일 바이트 · tts.json(시간 값 빼고) 같음
    tp = os.path.join(HERE, 'tts.py')
    if t:
        runs = {}
        for name, extra, env in (('one', ['--part-size', '100000', '--max-mem-mb', '100000'], {}),
                                 ('part7', ['--part-size', '7'], {}),
                                 ('mem', ['--max-mem-mb', '1'], {'WAKE_TTS_FAKE_LEAK_MB': '50'})):
            wk = os.path.join(base, 'work_part_' + name)
            shutil.rmtree(wk, ignore_errors=True)
            shutil.copytree(os.path.join(work, 'data', 'refs'), os.path.join(wk, 'data', 'refs'))
            rc = run(py + [tp, '--work', wk, '--engine', 'fake_ov', '--n-pos', '40', '--budget-min', '5', '--threads', '2'] + extra,
                     env=dict(os.environ, **env))
            parts = []
            pj = os.path.join(wk, 'tts_run', 'parts.jsonl')
            if os.path.exists(pj):
                with open(pj, encoding='utf-8') as f:
                    parts = [json.loads(x) for x in f if x.strip()]
            snd = {}
            for root_, _, files in os.walk(os.path.join(wk, 'tts')):
                for fn in files:
                    if fn.endswith('.wav'):
                        with open(os.path.join(root_, fn), 'rb') as f:
                            snd[os.path.relpath(os.path.join(root_, fn), wk)] = f.read()
            tj = load(os.path.join(wk, 'tts', 'tts.json')) if rc == 0 else {}
            timing = ('sec_per_sample_mean', 'sec_per_sample_p90', 'rtf', 'est_min_all_jobs', 'sec_base_mean', 'sec_convert_mean', 'sec_convert_p90', 'load_sec')
            runs[name] = (rc, parts, snd, {k: v for k, v in tj.items() if k not in timing})
            check(rc == 0 and run(py + [tp, '--work', wk, '--check-cache', '--engine', 'fake_ov', '--n-pos', '40']) == (0 if tj.get('engine_used') == 'fake_ov' else 1),
                  '합성 %s rc=0 · 캐시 확인 맞음 · 과정 %d개 %s' % (name, len(parts), sorted(set(p['why'].split()[0] for p in parts))))
        one, p7, mem = runs['one'], runs['part7'], runs['mem']
        check(len(one[1]) == 1 and len(p7[1]) >= 30 and all(p['why'] == 'part' for p in p7[1][:-1]), '몫 7 = 새 과정 %d번(한 과정 판 = 1)' % len(p7[1]))
        check(len(mem[1]) >= 3 and any(p['why'].startswith('mem') for p in mem[1]), '기억 문턱에서 새 과정 %s' % [p['why'] for p in mem[1]][:4])
        check(len(one[2]) > 100 and one[2] == p7[2] == mem[2], '끊어 돌려도 소리 파일 %d개 바이트 같음' % len(one[2]))
        check(one[3] and one[3] == p7[3] == mem[3], '끊어 돌려도 tts.json 같음(시간 값 빼고)')
    # 6) 합성 캐시 — 지문 · 확인 · 다른 작업 폴더로 되살림
    tts_args = ['--engine', 'fake_ov', '--n-pos', '40']
    if t:
        fp = subprocess.run(py + [tp, '--work', work, '--fingerprint'] + tts_args, text=True, capture_output=True).stdout.strip()
        engine_ok = t.get('engine_used') == 'fake_ov'
        rc0 = run(py + [tp, '--work', work, '--check-cache'] + tts_args)
        check(len(fp) == 16 and t.get('fingerprint') == fp, '합성 지문 tts.json 에 남음 %s' % fp)
        check(rc0 == (0 if engine_ok else 1), '합성 캐시 확인: 그대로 = %s(떨어진 판은 캐시 안 함)' % rc0)
        tts_fake = ['--engine', 'fake', '--n-pos', '40']
        check(run(py + [tp, '--work', work, '--budget-min', '5', '--threads', '2'] + tts_fake) == 0, 'tts fake 다시 합성 rc=0')
        check(run(py + [tp, '--work', work, '--check-cache'] + tts_fake) == 0, '합성 캐시 확인 = 0')
        check(run(py + [tp, '--work', work, '--check-cache', '--engine', 'fake', '--n-pos', '41']) == 1, 'n_pos 바뀜 = 1')
        w2 = os.path.join(base, 'work_restore')
        shutil.rmtree(w2, ignore_errors=True)
        shutil.copytree(os.path.join(work, 'data', 'refs'), os.path.join(w2, 'data', 'refs'))
        shutil.copytree(os.path.join(work, 'tts'), os.path.join(w2, 'tts'))
        same = subprocess.run(py + [tp, '--work', w2, '--fingerprint'] + tts_fake, text=True, capture_output=True).stdout.strip()
        check(run(py + [tp, '--work', w2, '--check-cache'] + tts_fake) == 0 and same == load(os.path.join(w2, 'tts', 'tts.json'))['fingerprint'],
              '다른 작업 폴더로 되살림 = 0(지문 같음)')
        gone = sorted(os.listdir(os.path.join(w2, 'tts', 'pos_test')))[0]
        os.unlink(os.path.join(w2, 'tts', 'pos_test', gone))
        check(run(py + [tp, '--work', w2, '--check-cache'] + tts_fake) == 1, '파일 빠짐 = 1')

    # 8b) far_rir · eval_clip · evaluate 둘째 표 — numpy 만(가짜 점수기)
    import numpy as np
    sys.path.insert(0, HERE)
    import features as fe
    import evaluate as ev
    from common import RATE, read_wav, wav_list
    k = np.zeros(4000, np.float32)
    k[100] = 1.0
    k[400:] = 0.05
    kf = fe.far_rir(k, 10.0)
    check(abs(kf[100] - 10 ** (-0.5)) < 1e-6 and np.array_equal(kf[400:], k[400:]) and fe.far_rir(k, 0)[100] == 1.0, 'far_rir = 곧은 소리만 10dB 줄임 · 꼬리 그대로')
    rirs = wav_list(os.path.join(d, 'rir', 'test')) or wav_list(os.path.join(d, 'rir', 'train'))
    bgs = wav_list(os.path.join(d, 'musan', 'noise', 'test'))
    x = read_wav(wav_list(os.path.join(d, 'refs', 'test'))[0])[:RATE]
    cache = {}
    c0 = fe.eval_clip(x, bgs, rirs, 10.0, np.random.default_rng(1), cache)
    c30 = fe.eval_clip(x, bgs, rirs, 10.0, np.random.default_rng(1), cache, gain_db=-30.0)
    check(np.allclose(c30, c0 * 10 ** (-1.5), atol=1e-6), 'eval_clip 크기 = 섞은 뒤 통째(-30dB · SNR 그대로)')
    far = fe.far_paths(wav_list(os.path.join(d, 'rir', 'test')) + wav_list(os.path.join(d, 'rir', 'train')))  # 가짜 큰 방 2개 = 몫이 한쪽에만 있을 수 있음
    cf = fe.eval_clip(x, bgs, rirs, None, np.random.default_rng(2), cache, far_rirs=far)
    cn = fe.eval_clip(x, bgs, rirs, None, np.random.default_rng(2), cache)
    check(far and not np.allclose(cf, cn) and np.array_equal(cn[np.abs(cn) > 0][:5], x[np.abs(x) > 0][:5]),
          '먼 소리 = 조용이어도 큰 방 울림 걺(%d개 큰 방) · 조용 = 울림 0' % len(far))
    ew = os.path.join(base, 'work_eval')
    shutil.rmtree(ew, ignore_errors=True)
    for sub in ('out', 'feat', 'times', 'data'):
        os.makedirs(os.path.join(ew, sub), exist_ok=True)
    er = np.random.default_rng(5)
    # 가짜 점수 = 창 첫 칸 첫 값 · 묶음마다 다르게(조용 = 다 깸 · q30 · far = 반만)
    clips = {}
    for grp in ('pos_test', 'adv_test'):
        for name, *_ in fe.EVAL_SETS:
            f = np.full((20, 28, 96), -1.0, np.float32)
            hit = 20 if (name in ev.BASE_SETS) == (grp == 'pos_test') else 10
            f[:hit, 5, 0] = 0.9 if grp == 'pos_test' else 0.2
            clips['%s_%s' % (grp, name)] = f
    np.savez(os.path.join(ew, 'feat', 'test_clips.npz'), **clips)
    np.savez(os.path.join(ew, 'feat', 'test_neg.npz'), stream=np.full((3600, 96), -1.0, np.float32), starts=np.asarray([0, 3600]),
             src=np.asarray(['ko']), sec=np.asarray([3600.0]))
    np.savez(os.path.join(ew, 'check.npz'), x=np.zeros((2, 16, 96), np.float32), y=np.zeros(2, np.float32))

    class FakeLite:
        runtime = 'fake'

        def __init__(self, path):
            pass

        def score(self, wins):
            return np.clip(wins[:, 0, 0], 0, 1).astype(np.float32)
    old_lite, old_argv = ev.Lite, sys.argv
    ev.Lite, sys.argv = FakeLite, ['evaluate.py', '--work', ew]
    try:
        ev.main()
        md_ = open(os.path.join(ew, 'out', 'eval.md'), encoding='utf-8').read()
        ej = load(os.path.join(ew, 'out', 'eval.json'))
        pk = ej['lowest_threshold_under_goal'] or {}
        check('| threshold | miss_clean | miss_10dB | miss_5dB | miss_0dB | fa_events_per_h |' in md_ and '| threshold | miss_q20 | miss_q30 |' in md_
              and 'miss_far_10dB' in md_ and 'adv_wake_q30' in md_, 'eval.md 첫 표 = 조용 · SNR · 둘째 표 = 작은 · 먼 소리')
        check(pk.get('miss_q30') == 0.5 and pk.get('miss_far') == 0.5 and pk.get('miss_clean') == 0.0 and '-30dB 0.5' in md_ and '먼(큰 방) 0.5' in md_,
              '고르는 줄에 작은 · 먼 소리 놓침 %s' % {k_: pk.get(k_) for k_ in ('threshold', 'miss_clean', 'miss_q30', 'miss_far')})
    except Exception as e:  # noqa: BLE001
        check(False, 'evaluate 가짜 점수기: %r' % e)
    finally:
        ev.Lite, sys.argv = old_lite, old_argv

    # 8c) 주머니 소리 — 셈만
    pk = fe.pocket
    pr = np.random.default_rng(3)
    tone = lambda f: np.sin(2 * np.pi * f * np.arange(RATE) / RATE).astype(np.float32)  # noqa: E731
    lo, hi = (pk.rms(pk.muffle(tone(f), 1000.0)[2000:]) / pk.rms(tone(f)) for f in (300, 4000))
    check(lo > 0.85 and hi < 0.1, '막힘 = 낮은 소리 그대로(%.2f) · 높은 소리 깎임(%.3f)' % (lo, hi))
    check(all(abs(pk.rms(pk.rustle(5 * RATE, m, pr)) - 1) < 1e-3 for m in pk.MOTIONS), '스침 세기 1 로 맞춤')
    tcl = [pk.train_clip(np.pad(x, (RATE, 0)), pr, None) for _ in range(20)]
    lv = [20 * np.log10(pk.rms(v)) for v in tcl]
    check(min(lv) > pk.LEVEL_DBFS[0] - 1 and max(lv) < pk.LEVEL_DBFS[1] + 1 and all(np.isfinite(v).all() for v in tcl), '주머니 벌 세기 %.0f ~ %.0f dBFS' % (min(lv), max(lv)))
    ec = [pk.eval_clip(x, m, dd, np.random.default_rng(4), None) for _, m, dd in pk.EVAL_SETS]
    check(len(ec) == 9 and all(len(v) == 3 * RATE and np.max(np.abs(v)) < 1 for v in ec), '주머니 평가 소리 9꼴 · 3초 · 안 깎임')
    import fetch_cloth as fc_
    pick_ = fc_.choose({'1': {'license': 'http://creativecommons.org/publicdomain/zero/1.0/', 'title': 'jacket rustle', 'tags': []},
                        '2': {'license': 'http://creativecommons.org/licenses/by-nc/3.0/', 'title': 'jacket rustle', 'tags': []},
                        '3': {'license': 'http://creativecommons.org/publicdomain/zero/1.0/', 'title': 'rustling leaves', 'tags': []},
                        '4': {'license': 'http://creativecommons.org/publicdomain/zero/1.0/', 'title': 'x', 'tags': []}}, {'4': {'Walk_and_footsteps'}})
    check(pick_ == {'1': 'cloth', '4': 'step'}, '옷 소리 고르기 = CC0 만 %s' % pick_)

    # 7) hard negative — torch 따위가 있는 곳만(features → train 짧게)
    try:
        import importlib.util as iu
        heavy = all(iu.find_spec(m) for m in ('torch', 'torch_audiomentations', 'audiomentations', 'ai_edge_litert'))
    except Exception:  # noqa: BLE001
        heavy = False
    from common import EMBED_TFLITE
    heavy = heavy and os.path.exists(EMBED_TFLITE)
    if heavy and t:
        rc = run(py + [os.path.join(HERE, 'features.py'), '--work', work, '--jobs', '2', '--neg-hours', '0.02', '--eval-hours', '0.01',
                       '--pocket-eval-hours', '0.02'])
        check(rc == 0, 'features rc=0')
        fj = load(os.path.join(work, 'feat', 'features.json')) if rc == 0 else {}
        check(fj.get('bg_overlap') == 0 and os.path.exists(os.path.join(work, 'feat', 'neg_train_stream.npy')), 'features: 배경 안 겹침 · 이어진 임베딩 남김')
        tc = np.load(os.path.join(work, 'feat', 'test_clips.npz')) if rc == 0 else None
        want = {'%s_%s' % (g_, n_) for g_ in ('pos_test', 'adv_test') for n_, *_ in fe.EVAL_SETS + fe.pocket.EVAL_SETS}
        check(tc is not None and set(tc.files) == want, '평가 묶음 %d개(작은 · 먼 소리 들어감)' % len(want))
        bt = fj.get('aug', {}).get('batches', {})
        nb = sum(v.get('batches', 0) for v in bt.values())
        check(nb > 0 and sum(v.get('reverb', 0) for v in bt.values()) > 0 and sum(v.get('far', 0) for v in bt.values()) > 0
              and fj['aug']['level_db'] == list(fe.neg_select.LEVEL_DB), '학습 증강 울림 · 먼 말 실제로 걺 %s' % bt)
        check(fj.get('pos_train_pocket') == 2 * fj.get('pos_train', -1) and fj.get('neg_train', {}).get('by_source', {}).get('pocket_rustle', {}).get('windows', 0) > 0,
              '주머니 벌 · 주머니 negative 들어감 %s' % fj.get('pocket_neg'))
        for on in ('1', '0'):
            rc = run(py + [os.path.join(HERE, 'train.py'), '--work', work, '--steps', '200', '--hard-neg', on, '--hard-thr', '0.0', '--hard-max', '500'])
            tj = load(os.path.join(work, 'train.json')) if rc == 0 else {}
            hn = tj.get('hard_negative', {})
            if on == '1':
                rows = hn.get('rounds', [])
                check(rc == 0 and hn.get('on') and len(rows) == 4 and all(r_['scored'] > 0 and 0 < r_['kept'] <= 500 for r_ in rows),
                      'hard negative 4번 뽑음(1차 50 · 75%% · 2 · 3차) %s' % [(r_['at'], r_['scored'], r_['kept']) for r_ in rows])
                check(rows and rows[0]['scored'] > fj.get('neg_train', {}).get('windows', 0), '1칸 창 전부 훑음(학습 8칸 창 수보다 많음)')
            else:
                check(rc == 0 and not hn.get('on') and not hn.get('rounds'), 'hard negative 끔 = 기록 0')
    else:
        print('  skip hard negative 시험(torch · audiomentations · ai-edge-litert · assets/speech_embedding.tflite 가운데 없음)')
    if not a.keep:
        shutil.rmtree(base, ignore_errors=True)
    if fails:
        print('selftest FAIL', len(fails), fails)
        sys.exit(1)
    print('selftest ok')


if __name__ == '__main__':
    main()
