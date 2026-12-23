# 자료 받기 — 큰 묶음은 디스크에 통째로 받지 않고 흘려 읽으며 쓸 것만 꺼냄(러너 디스크 · 기억 한도 안).
#   받는 몫 = 「풀(pool)」 한 벌 — 학습 negative 시간(neg_hours)과 무관하게 늘 같음 → 자료 캐시 열쇠에 neg_hours · eval_hours 0(바꿔도 다시 안 받음).
#     학습 · 검증 · 평가에 쓸 몫은 features.py 가 neg_select.py 로 이 풀 안에서 고름(몫 나눔 · 모자라면 증강).
#   Zeroth-Korean(openslr.org/40 · CC BY 4.0 · zeroth_korean.tar.gz 10.3GB): 목소리 복제 참조(화자마다 3 ~ 8초 한 줄) + 한국어 negative(낭독 · 부르는 말 조각이 든 문장 뺌 = FORBID)
#     화자 나눔 = test_data_01(10명) → 평가 목소리 · 평가 negative / train_data_01 중 이름 해시 10 % → 검증 / 나머지 → 학습.
#     풀 = 학습 --pool-ko-hours(기본 12) · 검증 그 1/7 · 평가 화자 --ko-test-hours(기본 3 = 있는 만큼). AUDIO_INFO 의 사람 이름은 읽지 않고 버림(번호 · 성별만).
#   MUSAN(openslr.org/17 · CC BY 4.0 · 묶음 안 파일마다 LICENSE · musan.tar.gz 11.1GB): 허용 파일 전부를 갈래마다 가운데 몇 초만(--musan-clip music 90 · noise · speech 60) →
#     파일 해시로 학습 55 / 배경 15 / 검증 10 / 평가 20(배경 = 양성 증강에 섞는 noise · music 몫 = negative 와 안 겹침 · speech 의 배경 몫은 학습으로).
#     LICENSE 줄에 NC · ND · SA 가 붙은 파일 = 지움. 차 · 엔진 소리 확인 = noise 의 ANNOTATIONS · LICENSE 글에서 car · engine 따위 낱말 찾기.
#     wav 는 tar 흐름에서 머리만 읽고 가운데 몫만 꺼냄(wav_clip) = 기억이 파일 길이와 무관.
#   RIR(openslr.org/28 · Apache-2.0 · rirs_noises.zip 1.3GB): zip 끝의 목록만 읽고(범위 받기) simulated_rirs small · medium · large 방만 골라 받음(실측 RIR 묶음 = 원 출처가 셋이라 안 씀 [판단]).
#     large 방 = 먼 말 꼴(울림 큼) 재료 = features.py far 증강 · 평가 far 줄. 파일 이름 = <방 종류>_<원 이름>(features 가 large 를 이름으로 가름).
#   디스크 지킴: 쓰기 전 빈 곳이 --min-free-gb(기본 3) 밑이면 그 갈래 받기를 멈추고 manifest 에 disk_stop(러너가 디스크 바닥으로 죽지 않게).
#   받기:
#     거울 = openslr 페이지가 단 주소(trmal · EU elda · CN magicdatatech)만. 처음에 HEAD(길이 · 고친 날) + 앞 2MB 범위 받기로 속도를 재고,
#       길이 · 고친 날이 다수와 다른 거울은 「다른 파일」 로 뺌 → 빠른 차례로 씀(manifest 의 mirrors 칸).
#     tar.gz 는 앞에서부터 풀어야 해서 통째 받기는 못 피함 → 8MB 조각을 여러 연결(--conns 4)로 미리 받아 차례대로 흘림 · 조각이 끊기면 그 조각만 다른 거울로 다시(이어 받기).
#     다음 실행부터는 워크플로가 data/(고른 조각만 · 원본 묶음 0)를 actions/cache 로 되살림 → 이 대본을 안 부름(열쇠 = sources.json · 이 파일 해시 + n_voices).
#   부름: python kws/fetch_data.py --work <작업 폴더> --n-voices 20
#         python kws/fetch_data.py --work <작업 폴더> --check-cache   (캐시로 되살린 data/ 가 온전한지 · 0 = 됨)
import argparse
import io
import os
import re
import struct
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RATE, Clock, bucket, disk_free_gb, load_json, peak_rss_mb, save_json, say, sysline, wav_list, write_wav  # noqa: E402

# openslr.org/17 페이지가 단 주소 = 본 trmal + Mirrors [EU] elda · [CN] magicdatatech — us.openslr.org 는 페이지에 없어 뺌
MIRRORS = ('https://openslr.trmal.net', 'https://openslr.elda.org', 'https://openslr.magicdatatech.com')
ZEROTH = [m + '/resources/40/zeroth_korean.tar.gz' for m in MIRRORS]
MUSAN = [m + '/resources/17/musan.tar.gz' for m in MIRRORS]
RIRS = [m + '/resources/28/rirs_noises.zip' for m in MIRRORS]
UA = {'User-Agent': 'wake-train/1 (python urllib)'}
CONNS = 4             # 동시 연결 수(--conns)
CHUNK = 8 << 20       # 조각 크기(--chunk-mb)
PROBE = 2 << 20       # 속도 잴 때 받는 앞머리
# 양성 낱말이 든 문장 = negative 에서 뺌(「보이」 는 일상 말 「보이다」 라 둠 = 오히려 헷갈릴 말 재료)
FORBID = re.compile(r'보이스|스윙|윙|뽀이')
CAR = re.compile(r'\b(car|cars|engine|engines|vehicle|traffic|motor|truck|bus|idling|idle|highway|road|automobile)\b', re.I)
BAD_LICENSE = re.compile(r'by-nc|by-sa|by-nd|noncommercial|non-commercial|sharealike|share-alike|noderiv|no-deriv', re.I)
# MUSAN 파일 해시 나눔(%)
SPLITS = (('train', 55), ('bg', 15), ('val', 10), ('test', 20))
BG_CATS = ('noise', 'music')   # 배경 몫이 있는 갈래(양성 증강 배경) — speech 의 배경 자리는 학습으로
MAX_MB = 0  # 0 = 끝까지 · 시험 때 --max-mb
MIN_FREE_GB = 3.0


def split_of(key, cat=None):
    b = bucket(key)
    acc = 0
    for name, share in SPLITS:
        acc += share
        if b < acc:
            return 'train' if name == 'bg' and cat not in BG_CATS else name
    return 'train'


class DiskLow(Exception):
    pass


def guard_disk(work):
    """쓰기 전 — 빈 곳이 MIN_FREE_GB 밑이면 DiskLow(그 갈래 받기를 멈춤 · 러너 디스크 바닥 막음)."""
    free = disk_free_gb(work)
    if free < MIN_FREE_GB:
        raise DiskLow('빈 곳 %.2fGB < %.2fGB' % (free, MIN_FREE_GB))


def _probe_one(url, timeout):
    """거울 하나 — HEAD(길이 · 고친 날 · 범위 받기) + 앞 PROBE 바이트 받는 속도(MB/s)."""
    r = {'url': url}
    try:
        h = urllib.request.urlopen(urllib.request.Request(url, method='HEAD', headers=UA), timeout=timeout)
        r['size'] = int(h.headers.get('Content-Length') or 0)
        r['modified'] = h.headers.get('Last-Modified') or ''
        t = time.time()
        g = urllib.request.urlopen(urllib.request.Request(url, headers=dict(UA, Range='bytes=0-%d' % (PROBE - 1))), timeout=timeout)
        if g.status != 206:
            raise IOError('범위 받기 안 됨(%s)' % g.status)
        n = 0
        while n < PROBE and time.time() - t < timeout:
            d = g.read(1 << 16)
            if not d:
                break
            n += len(d)
        g.close()
        r['mb_s'] = round(n / 1e6 / max(1e-6, time.time() - t), 2)
        r['ok'] = r['size'] > 0 and n > 0
    except Exception as e:  # noqa: BLE001
        r['ok'] = False
        r['err'] = '%s: %s' % (type(e).__name__, str(e)[:160])
    return r


def pick_mirrors(urls, timeout=20, rounds=3):
    """거울을 동시에 재고 → 다수와 길이 · 고친 날이 같은 것만(= 같은 파일) 빠른 차례로. (쓸 주소 목록, 크기, 잰 표).
    하나도 안 되면 30초 쉬고 다시(rounds 번)."""
    for k in range(rounds):
        with ThreadPoolExecutor(len(urls)) as ex:
            probes = list(ex.map(lambda u: _probe_one(u, timeout), urls))
        ok = [p for p in probes if p['ok']]
        if ok:
            break
        say('거울 다 안 됨', k + 1, '/', rounds, [(p['url'].split('/')[2], p.get('err')) for p in probes])
        if k + 1 < rounds:
            time.sleep(30)
    if not ok:
        raise IOError('쓸 거울 없음: %s' % probes)
    groups = {}
    for p in ok:
        groups.setdefault((p['size'], p['modified']), []).append(p)
    ident = max(groups, key=lambda k: (len(groups[k]), -min(urls.index(p['url']) for p in groups[k])))
    for p in ok:
        if (p['size'], p['modified']) != ident:
            p['ok'] = False
            p['err'] = '다른 파일(길이 · 고친 날이 다수와 다름)'
    use = sorted((p for p in probes if p['ok']), key=lambda p: -p['mb_s'])
    say('거울', [(p['url'].split('/')[2], p.get('mb_s'), p.get('err', '')) for p in probes])
    return [p['url'] for p in use], ident[0], probes


class Stream(io.RawIOBase):
    """HTTP 로 흘려 읽기 — 고른 거울에서 CHUNK 조각을 CONNS 연결로 미리 받아 차례대로 냄(gzip 흐름은 그대로 이어짐).
    조각이 끊기거나 짧으면 그 조각만 다음 거울로 다시(tries 번) = 이어 받기. 앞서 받는 조각 = 연결 수 × 2(기억 ≈ 64MB)."""

    def __init__(self, urls, tries=8):
        self.urls, self.size, self.probes = pick_mirrors(list(urls))
        self.url = self.urls[0]
        self.tries = tries
        self.n_chunks = (self.size + CHUNK - 1) // CHUNK
        self.ahead = max(2, CONNS * 2)
        self.pool = ThreadPoolExecutor(CONNS)
        self.futs = {}
        self.cur = 0       # 다음에 낼 조각
        self.buf = b''
        self.off = 0
        self.pos = 0       # 낸 바이트
        self.retries = 0
        self.served = {}   # 거울 → 조각 수
        self.lock = threading.Lock()
        self.closed_ = False
        self.t0 = time.time()
        say('받기', self.url, '크기', round(self.size / 1e6, 1), 'MB · 조각', self.n_chunks, '· 연결', CONNS)

    def _get(self, idx):
        a = idx * CHUNK
        b = min(self.size, a + CHUNK) - 1
        last = None
        for k in range(self.tries):
            if self.closed_:
                raise IOError('닫힘')
            url = self.urls[k % len(self.urls)]
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers=dict(UA, Range='bytes=%d-%d' % (a, b))), timeout=60)
                if r.status != 206:
                    raise IOError('범위 받기 안 됨(%s)' % r.status)
                d = r.read()
                if len(d) != b - a + 1:
                    raise IOError('짧음 %d / %d' % (len(d), b - a + 1))
                with self.lock:
                    self.served[url] = self.served.get(url, 0) + 1
                return d
            except Exception as e:  # noqa: BLE001
                last = e
                with self.lock:
                    self.retries += 1
                say('조각 다시', idx, url.split('/')[2], type(e).__name__, str(e)[:120])
                time.sleep(min(30, 2 ** k))
        raise IOError('조각 %d 못 받음: %s' % (idx, last))

    def readable(self):
        return True

    def readinto(self, b):
        if MAX_MB and self.pos >= MAX_MB * 1e6:  # 시험용 끝(--max-mb) = 흐름 끝처럼
            return 0
        if self.off >= len(self.buf):
            if self.cur >= self.n_chunks:
                return 0
            for i in range(self.cur, min(self.n_chunks, self.cur + self.ahead)):
                if i not in self.futs:
                    self.futs[i] = self.pool.submit(self._get, i)
            self.buf = self.futs.pop(self.cur).result()
            self.off = 0
            self.cur += 1
        n = min(len(b), len(self.buf) - self.off)
        b[:n] = self.buf[self.off:self.off + n]
        self.off += n
        self.pos += n
        return n

    def close(self):
        self.closed_ = True
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().close()

    def mb(self):
        return round(self.pos / 1e6, 1)

    def rate(self):
        return round(self.pos / 1e6 / max(1e-6, time.time() - self.t0), 2)

    def report(self):
        """manifest 에 남길 받기 기록(거울 잰 값 · 거울별 조각 수 · 다시 받은 수)."""
        return {'mb': self.mb(), 'mb_s': self.rate(), 'url': self.url, 'conns': CONNS, 'chunk_mb': round(CHUNK / 1e6, 2),
                'retries': self.retries, 'chunks_by_mirror': {u.split('/')[2]: n for u, n in self.served.items()},
                'mirrors': [{k: v for k, v in p.items()} for p in self.probes]}


def members(st):
    """흘려 읽는 tar.gz 의 (tar, 항목) — --max-mb 로 일부러 끊은 끝은 조용히 멈춤."""
    try:
        with tarfile.open(fileobj=io.BufferedReader(st, 1 << 20), mode='r|gz') as tar:
            for m in tar:
                yield tar, m
    except (tarfile.ReadError, EOFError, OSError) as e:
        if not MAX_MB:
            raise
        say('시험 끝(--max-mb)', type(e).__name__)


class Truncated(Exception):
    pass


def read(tar, m):
    """항목 읽기 — --max-mb 로 끊은 자리에 걸리면 Truncated(받기 끝처럼)."""
    try:
        return tar.extractfile(m).read()
    except (tarfile.ReadError, EOFError, OSError):
        if MAX_MB:
            raise Truncated()
        raise


def license_blocks(text):
    """MUSAN LICENSE 글 → {파일 이름 뿌리: 그 파일이 든 덩이 글}. 「====」 줄로 덩이가 안 나뉘면 빈 줄로 · 그래도 하나면 줄마다."""
    blocks = re.split(r'\n\s*={5,}\s*\n', text)
    if len(blocks) < 2:
        blocks = re.split(r'\n\s*\n', text)
    if len(blocks) < 2:
        blocks = text.splitlines()
    out = {}
    for b in blocks:
        for stem in re.findall(r'(?m)^\s*((?:music|noise|speech)-[\w-]+?-\d{3,5})\b', b):
            out.setdefault(stem, b)
    return out


def decode(data):
    x, sr = sf.read(io.BytesIO(data), dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if sr != RATE:
        from scipy.signal import resample_poly
        g = np.gcd(sr, RATE)
        x = resample_poly(x, RATE // g, sr // g).astype(np.float32)
    return x


def _pcm(raw, tag, ch, bits):
    """wav 자료 바이트 → float32 한 줄(갈래 평균)."""
    if tag == 3:
        x = np.frombuffer(raw, '<f4' if bits == 32 else '<f8').astype(np.float32)
    elif bits == 8:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif bits == 16:
        x = np.frombuffer(raw, '<i2').astype(np.float32) / 32768.0
    elif bits == 24:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = (np.where(v >= 1 << 23, v - (1 << 24), v) / float(1 << 23)).astype(np.float32)
    else:
        x = (np.frombuffer(raw, '<i4') / float(1 << 31)).astype(np.float32)
    n = len(x) // ch * ch
    return x[:n].reshape(-1, ch).mean(axis=1) if ch > 1 else x[:n]


def wav_clip(f, clip_sec):
    """앞으로만 읽는 흐름(tar 항목)에서 wav 머리를 읽고 가운데 clip_sec 초만 꺼냄 → (float32 16kHz, 원래 초).
    기억 = 꺼낸 몫만(파일 길이와 무관 · 앞 몫은 1MB 씩 읽어 버림). 못 읽는 꼴(PCM · float 아님 등) = None → 부른 쪽이 건너뜀."""
    def rd(n):
        b = f.read(n)
        if len(b) != n:
            raise EOFError('wav 짧음')
        return b

    def skip(n):
        while n > 0:
            b = f.read(min(n, 1 << 20))
            if not b:
                raise EOFError('wav 짧음')
            n -= len(b)

    h = rd(12)
    if h[:4] != b'RIFF' or h[8:12] != b'WAVE':
        return None
    fmt = None
    while True:
        cid, size = struct.unpack('<4sI', rd(8))
        if cid == b'fmt ':
            body = rd(size)
            skip(size % 2)
            tag, ch, sr, _, align, bits = struct.unpack('<HHIIHH', body[:16])
            if tag == 0xFFFE and len(body) >= 26:  # WAVE_FORMAT_EXTENSIBLE → 속 꼴
                tag = struct.unpack('<H', body[24:26])[0]
            fmt = (tag, ch, sr, bits, align)
        elif cid == b'data':
            if fmt is None:
                return None
            tag, ch, sr, bits, align = fmt
            if not ((tag == 1 and bits in (8, 16, 24, 32)) or (tag == 3 and bits in (32, 64))) or not ch or not sr or align != ch * bits // 8:
                return None
            frames = size // align
            want = min(frames, int(clip_sec * sr))
            skip((frames - want) // 2 * align)
            x = _pcm(rd(want * align), tag, ch, bits)
            if sr != RATE:
                from scipy.signal import resample_poly
                g = np.gcd(sr, RATE)
                x = resample_poly(x, RATE // g, sr // g).astype(np.float32)
            return x, frames / sr
        else:
            skip(size + size % 2)


# ---------------------------------------------------------------- Zeroth-Korean
def fetch_zeroth(work, n_voices, n_val_voices, sec_train, sec_val, sec_test, urls, extra_mb=1500, test_gap_mb=300):
    """sec_test = 평가 negative 목표(평가 화자 10명 · 화자마다 고르게 · 모자라면 있는 만큼).
    멈춤 = 학습 · 검증이 다 차고 (평가도 참 · 또는 평가 화자 소리가 test_gap_mb 동안 안 나옴(그 덩이 끝) · 또는 다 찬 뒤 extra_mb 더 읽음)."""
    clk = Clock(work, 'fetch_zeroth')
    raw = os.path.join(work, 'raw', 'zeroth')
    sex = {}
    trans = {}
    got = {g: {} for g in ('train', 'val', 'test')}   # 화자 → [(utt, 초)]
    refs = {g: {} for g in ('train', 'val', 'test')}  # 화자 → utt
    total = {g: 0.0 for g in got}
    target = {'train': sec_train, 'val': sec_val, 'test': sec_test}
    want_refs = {'train': n_voices, 'val': n_val_voices, 'test': 10}
    per_spk = {'train': max(60.0, sec_train / 30), 'val': max(60.0, sec_val / 4), 'test': max(30.0, sec_test / 10)}
    seen_train = False
    full_mb = None      # 학습 · 검증이 다 찬 자리
    test_last_mb = None  # 평가 화자 소리를 마지막으로 본 자리
    stop = ''
    st = Stream(urls)
    last = time.time()
    try:
        for tar, m in members(st):
            name = m.name
            if name.endswith('AUDIO_INFO') and m.isfile():
                for line in read(tar, m).decode('utf-8', 'replace').splitlines()[1:]:
                    p = line.split('|')
                    if len(p) >= 5:
                        sex[p[0]] = p[2]  # 번호 · 성별만(이름 칸 p[1] 버림)
                continue
            if name.endswith('.trans.txt'):
                for line in read(tar, m).decode('utf-8', 'replace').splitlines():
                    if ' ' in line:
                        k, v = line.split(' ', 1)
                        trans[k] = v
                continue
            if not name.endswith('.flac'):
                continue
            parts = name.split('/')
            if len(parts) < 4:
                continue
            ds, spk = parts[0], parts[2]
            if ds.startswith('train'):
                seen_train = True
                g = 'val' if bucket('zeroth' + spk) < 10 else 'train'
            elif ds.startswith('test'):
                g = 'test'
                test_last_mb = st.mb()
            else:
                continue
            need_ref = spk not in refs[g] and len(refs[g]) < want_refs[g]
            spk_sec = sum(s for _, s in got[g].get(spk, []))
            need_neg = total[g] < target[g] and spk_sec < per_spk[g]
            if not (need_ref or need_neg):
                if seen_train and all(len(refs[x]) >= want_refs[x] and total[x] >= target[x] for x in ('train', 'val')):
                    full_mb = st.mb() if full_mb is None else full_mb
                    if len(refs['test']) >= want_refs['test'] and total['test'] >= target['test']:
                        stop = 'all_full'
                    elif test_last_mb is not None and st.mb() - test_last_mb > test_gap_mb:
                        stop = 'test_section_over'
                    elif st.mb() - full_mb > extra_mb:
                        stop = 'extra_mb'
                    if stop:
                        break
                continue
            try:
                guard_disk(work)
            except DiskLow as e:
                stop = 'disk_low'
                say('zeroth 멈춤 —', e, sysline(work))
                break
            x = decode(read(tar, m))
            sec = len(x) / RATE
            utt = os.path.basename(name)[:-5]
            write_wav(os.path.join(raw, g, spk, utt + '.wav'), x)
            if need_ref and 3.0 <= sec <= 8.0:
                refs[g][spk] = utt
            elif need_neg:
                got[g].setdefault(spk, []).append((utt, sec))
                total[g] += sec
            if time.time() - last > 60:
                last = time.time()
                say('zeroth', st.mb(), 'MB', st.rate(), 'MB/s', {k: round(v / 60, 1) for k, v in total.items()}, '분', {k: len(v) for k, v in refs.items()}, '참조',
                    sysline(work))
    except Truncated:
        say('시험 끝(--max-mb)')
    finally:
        st.close()
    say('zeroth 받음', st.mb(), 'MB', st.rate(), 'MB/s', stop or 'stream_end')
    # 참조 · negative 정리(글 모르면 · 양성 낱말 들면 뺌)
    out_refs = {}
    dropped = 0
    for g in got:
        for spk, utt in refs[g].items():
            src = os.path.join(raw, g, spk, utt + '.wav')
            dst = os.path.join(work, 'data', 'refs', g, 'z%s_%s.wav' % (spk, sex.get(spk, 'u')))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(src, dst)
            out_refs.setdefault(g, []).append(os.path.basename(dst))
        for spk, items in got[g].items():
            keep = []
            for utt, sec in items:
                t = trans.get(utt)
                p = os.path.join(raw, g, spk, utt + '.wav')
                if t is None or FORBID.search(t):
                    dropped += 1
                    os.unlink(p)
                    continue
                keep.append(p)
            concat(keep, os.path.join(work, 'data', 'neg', g), 'ko_z%s' % spk)
    shutil_rm(raw)
    dl = st.report()
    info = dict({k: dl[k] for k in ('mb', 'mb_s', 'url')}, refs={g: len(v) for g, v in out_refs.items()},
                ko_min={g: round(v / 60, 1) for g, v in total.items()}, ko_min_target={g: round(v / 60, 1) for g, v in target.items()},
                stop=stop or 'stream_end', dropped_utts=dropped, disk_stop=stop == 'disk_low', rss_peak_mb=peak_rss_mb(),
                sex={g: ''.join(sorted(n.split('_')[1][0] for n in v)) for g, v in out_refs.items()},
                speakers={g: sorted(n.split('_')[0][1:] for n in v) for g, v in out_refs.items()},
                neg_speakers={g: sorted(got[g]) for g in got}, download=dl)
    clk.done(**{k: v for k, v in info.items() if k not in ('download', 'speakers', 'neg_speakers')})
    return info


def concat(paths, out_dir, prefix, max_sec=120):
    """짧은 말들을 120초 안팎 긴 파일로 이음(창이 말 사이도 지나게 = 이어 말하는 꼴)."""
    buf = []
    n = 0
    k = 0

    def flush():
        nonlocal buf, n, k
        if buf:
            write_wav(os.path.join(out_dir, '%s_%02d.wav' % (prefix, k)), np.concatenate(buf))
            k += 1
        buf, n = [], 0

    import wave
    for p in paths:
        with wave.open(p, 'rb') as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2')
        os.unlink(p)
        buf.append(x)
        n += len(x)
        if n >= max_sec * RATE:
            flush()
    flush()


def shutil_rm(d):
    import shutil
    shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- MUSAN
def fetch_musan(work, urls, clip=None, max_min=None):
    """허용 파일 전부(풀) — 갈래마다 가운데 clip 초(clip = {'music': 90, 'noise': 60, 'speech': 60}).
    몫(학습 · 배경 · 검증 · 평가)은 파일 이름 해시(SPLITS 55/15/10/20)로 정해짐 = 평가 몫 파일은 학습 · 배경에 절대 안 들어감.
    max_min = {(갈래, 몫): 분} 상한(시험용 · 없으면 끝까지). 기억 = wav_clip(꺼낸 몫만) · 디스크 = guard_disk."""
    clk = Clock(work, 'fetch_musan')
    clip = clip or {'music': 90, 'noise': 60, 'speech': 60}
    have = {}
    meta_dir = os.path.join(work, 'data', 'musan_meta')
    os.makedirs(meta_dir, exist_ok=True)
    taken = []  # (cat, sub, split, 파일 이름 뿌리, 쓴 길)
    longest = (0.0, '')
    bad_wav = []
    stop = ''
    st = Stream(urls)
    last = time.time()
    try:
        for tar, m in members(st):
            parts = m.name.split('/')
            if len(parts) < 4 or not m.isfile():
                continue
            cat, sub, fname = parts[1], parts[2], parts[-1]
            if not fname.endswith('.wav'):
                if m.size < 5_000_000:
                    with open(os.path.join(meta_dir, '%s__%s__%s' % (cat, sub, fname)), 'wb') as f:
                        f.write(read(tar, m))
                continue
            sp = split_of('musan' + fname, cat)
            key = (cat, sp)
            if stop or (max_min and key in max_min and have.get(key, 0.0) >= max_min[key] * 60):
                continue
            try:
                guard_disk(work)
            except DiskLow as e:  # 더 안 씀 · 흐름은 끝까지 읽음(뒤에 오는 LICENSE 글을 놓치지 않게)
                stop = 'disk_low'
                say('musan 쓰기 멈춤 —', e, sysline(work))
                continue
            try:
                got = wav_clip(tar.extractfile(m), clip.get(cat, 60))
            except EOFError as e:
                if MAX_MB:
                    raise Truncated()
                bad_wav.append('%s/%s: %s' % (sub, fname, e))
                continue
            except (tarfile.ReadError, OSError):
                if MAX_MB:
                    raise Truncated()
                raise
            if got is None:
                bad_wav.append('%s/%s: 꼴' % (sub, fname))
                continue
            x, full = got
            if full > longest[0]:
                longest = (full, '%s/%s' % (sub, fname))
            dst = os.path.join(work, 'data', 'musan', cat, sp, '%s__%s' % (sub, fname))
            write_wav(dst, x)
            have[key] = have.get(key, 0.0) + len(x) / RATE
            taken.append((cat, sub, sp, fname[:-4], dst))
            if time.time() - last > 60:
                last = time.time()
                say('musan', st.mb(), 'MB', st.rate(), 'MB/s', len(taken), '파일', sysline(work))
    except Truncated:
        say('시험 끝(--max-mb)')
    finally:
        st.close()
    say('musan 받음', st.mb(), 'MB', st.rate(), 'MB/s')
    # LICENSE 글 보고 NC · ND · SA 지움 — 꼴(music/fma 실측): 「====」 줄로 나뉜 덩이마다 파일 이름 몇 줄 · 제목 · 「CC BY-SA 4.0」 · 주소
    lic = {}
    heads = {}
    for n in os.listdir(meta_dir):
        if n.endswith('LICENSE'):
            c, s, _ = n.split('__', 2)
            text = open(os.path.join(meta_dir, n), encoding='utf-8', errors='replace').read()
            heads['%s/%s' % (c, s)] = text[:300]
            lic[(c, s)] = license_blocks(text)
    removed, unknown, ambiguous = [], 0, 0
    kept = []
    for cat, sub, sp, stem, dst in taken:
        block = lic.get((cat, sub), {}).get(stem)
        if block is None:
            unknown += 1  # 글을 못 찾음 = 묶음 조건(CC BY 4.0 · 논문 「상업 이용 되는 것만」)으로 둠 · 수를 적음
        else:
            kinds = set(k.lower() for k in re.findall(r'(?i)\bCC[ -]?(?:BY|0)[\w .-]*?\d\.\d|licensed under an? [^\n]*?license|public domain|\bcc0\b', block))
            if len(kinds) > 1:
                ambiguous += 1
            if BAD_LICENSE.search(block) or len(kinds) > 1:  # 덩이 안 조건이 둘 넘음 = 못 가림 → 뺌
                removed.append('%s/%s' % (sub, stem))
                os.unlink(dst)
                continue
        kept.append((cat, sub, sp, stem, dst))
    # 차 · 엔진 소리 찾기(noise 글)
    car = []
    for n in sorted(os.listdir(meta_dir)):
        if n.startswith('noise__'):
            for line in open(os.path.join(meta_dir, n), encoding='utf-8', errors='replace'):
                if CAR.search(line):
                    car.append(n.split('__')[1] + ': ' + line.strip()[:160])
    car_taken = ['%s/%s' % (sub, stem) for cat, sub, _, stem, _ in kept if cat == 'noise' and any(stem in x for x in car)]
    mins = {}
    for cat, sub, sp, _, dst in kept:
        k = '%s/%s' % (cat, sp)
        mins[k] = mins.get(k, 0) + sf.info(dst).frames / RATE / 60
    dl = st.report()
    info = {'mb': dl['mb'], 'mb_s': dl['mb_s'], 'url': dl['url'], 'files': len(kept), 'min': {k: round(v, 1) for k, v in sorted(mins.items())},
            'clip_sec': clip, 'splits': dict(SPLITS), 'stop': stop or 'stream_end', 'disk_stop': stop == 'disk_low', 'rss_peak_mb': peak_rss_mb(),
            'longest_file_min': round(longest[0] / 60, 1), 'longest_file': longest[1], 'bad_wav_n': len(bad_wav), 'bad_wav': bad_wav[:50],
            'license_removed_n': len(removed), 'license_removed': removed, 'license_not_found': unknown, 'license_ambiguous': ambiguous,
            'license_heads': heads, 'meta_files': sorted(os.listdir(meta_dir)),
            'car_engine_lines': car[:200], 'car_engine_lines_n': len(car), 'car_engine_taken': car_taken, 'download': dl}
    clk.done(**{k: v for k, v in info.items() if k not in ('car_engine_lines', 'meta_files', 'license_heads', 'license_removed', 'download')})
    return info


# ---------------------------------------------------------------- RIR
class Ranged(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.pos = 0
        self.got = 0
        r = urllib.request.urlopen(urllib.request.Request(url, method='HEAD', headers=UA), timeout=60)
        self.size = int(r.headers['Content-Length'])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, wh=0):
        self.pos = off if wh == 0 else (self.pos + off if wh == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        for k in range(6):
            try:
                req = urllib.request.Request(self.url, headers=dict(UA, Range='bytes=%d-%d' % (self.pos, self.pos + n - 1)))
                d = urllib.request.urlopen(req, timeout=60).read()
                break
            except Exception as e:  # noqa: BLE001
                say('범위 받기 실패', type(e).__name__)
                time.sleep(2 ** k)
        else:
            raise IOError('범위 받기 실패')
        b[:len(d)] = d
        self.pos += len(d)
        self.got += len(d)
        return len(d)


RIR_KINDS = ('smallroom', 'mediumroom', 'largeroom')


def fetch_rir(work, urls, rooms=(('smallroom', 40), ('mediumroom', 15), ('largeroom', 15)), per_room=20):
    clk = Clock(work, 'fetch_rir')
    last = None
    probes = []
    try:  # 빠른 거울 먼저(같은 파일만) · 재기 실패면 적힌 차례
        urls, _, probes = pick_mirrors(list(urls))
    except IOError as e:
        say('rir 거울 재기 실패', e)
    for url in urls:
        try:
            raw = Ranged(url)
            z = zipfile.ZipFile(io.BufferedReader(raw, 1 << 18))
            break
        except Exception as e:  # noqa: BLE001
            last = e
            say('rir 거울 실패', url, e)
    else:
        raise IOError('rir 못 받음: %s' % last)
    by_room = {}
    for i in z.infolist():
        p = i.filename.split('/')
        if len(p) == 5 and p[1] == 'simulated_rirs' and p[4].endswith('.wav'):
            by_room.setdefault((p[2], p[3]), []).append(i)
    n = 0
    for kind, k in rooms:
        names = sorted(r for (kd, r) in by_room if kd == kind)
        pick = names[::max(1, len(names) // k)][:k]
        for room in pick:
            items = sorted(by_room[(kind, room)], key=lambda i: i.header_offset)
            for i in items[::max(1, len(items) // per_room)][:per_room]:
                x = decode(z.read(i))
                sp = 'test' if bucket('rir' + room) < 20 else 'train'  # 방 단위로 나눔(같은 방 = 같은 몫)
                write_wav(os.path.join(work, 'data', 'rir', sp, '%s_%s' % (kind, os.path.basename(i.filename))), x)
                n += 1
    by_kind ={kind: {sp: len([f for f in wav_list(os.path.join(work, 'data', 'rir', sp)) if os.path.basename(f).startswith(kind + '_')])
                      for sp in ('train', 'test')} for kind, _ in rooms}
    info = {'files': n, 'kb_downloaded': raw.got // 1000, 'url': url, 'rooms': {k: v for k, v in rooms}, 'files_by_kind': by_kind, 'mirrors': probes}
    clk.done(**{k: v for k, v in info.items() if k != 'mirrors'})
    return info


def check_cache(work):
    """캐시로 되살린(또는 방금 받은) data/ 가 온전한지 — 세 manifest · 풀 꼴(배경 몫 있는 판) · 참조 목소리 세 몫 · 한국어 · MUSAN 갈래 · 몫 · RIR.
    0 = 됨(캐시 저장 됨) · 1 = 모자람(워크플로가 지우고 다시 받음) · 2 = 쓸 수는 있으나 디스크 지킴으로 덜 받음(이번만 쓰고 캐시 저장 안 함)."""
    d = os.path.join(work, 'data')
    need = {'manifest_%s' % k: os.path.isfile(os.path.join(d, 'manifest_%s.json' % k)) for k in ('zeroth', 'musan', 'rir')}
    man = {k: load_json(os.path.join(d, 'manifest_%s.json' % k), {}) for k in ('zeroth', 'musan')}
    need['pool_v2'] = 'bg' in (man['musan'].get('splits') or {})  # 배경 몫이 없는 캐시 = 다시 받음
    for sp in ('train', 'val', 'test'):
        need['refs/' + sp] = len(wav_list(os.path.join(d, 'refs', sp)))
        need['neg/' + sp] = len(wav_list(os.path.join(d, 'neg', sp)))
        for cat in ('speech', 'music', 'noise'):
            need['musan/%s/%s' % (cat, sp)] = len(wav_list(os.path.join(d, 'musan', cat, sp)))
    for cat in BG_CATS:
        need['musan/%s/bg' % cat] = len(wav_list(os.path.join(d, 'musan', cat, 'bg')))
    for sp in ('train', 'test'):
        need['rir/' + sp] = len(wav_list(os.path.join(d, 'rir', sp)))
    # 큰 방(먼 말 증강 · 평가 far 줄) 없음 = 모자람 → 다시 받음
    need['rir/largeroom'] = len([f for sp in ('train', 'test') for f in wav_list(os.path.join(d, 'rir', sp)) if os.path.basename(f).startswith('largeroom_')])
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs) if os.path.isdir(d) else 0
    bad = sorted(k for k, v in need.items() if not v)
    short = [k for k, v in man.items() if v.get('disk_stop')]
    say('캐시 확인', round(size / 1e6, 1), 'MB', need, '모자람' if bad else ('디스크 지킴으로 덜 받음(캐시 안 함)' if short else '됨'), bad or short)
    return 1 if bad else (2 if short else 0)


def main():
    global MAX_MB, CONNS, CHUNK, MIN_FREE_GB
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--n-voices', type=int, default=20)
    ap.add_argument('--n-val-voices', type=int, default=3)
    ap.add_argument('--pool-ko-hours', type=float, default=12.0, help='한국어 negative 풀(학습 화자) 시간 — 검증 풀 = 그 1/7 · neg_hours 와 무관')
    ap.add_argument('--ko-test-hours', type=float, default=3.0, help='평가 화자 10명 한국어 상한(있는 만큼)')
    ap.add_argument('--musan-clip', default='music:90,noise:60,speech:60', help='MUSAN 갈래마다 파일 가운데 몇 초')
    ap.add_argument('--musan-max-min', default='', help='시험용: 갈래/몫 분 상한(예 music/train:1,noise/test:2) — 비면 끝까지')
    ap.add_argument('--min-free-gb', type=float, default=MIN_FREE_GB, help='빈 디스크가 이 밑이면 그 갈래 쓰기를 멈춤')
    ap.add_argument('--zeroth-extra-mb', type=float, default=1500, help='학습 · 검증이 찬 뒤 평가 화자 몫을 채우려 더 읽는 상한')
    ap.add_argument('--only', default='zeroth,musan,rir')
    ap.add_argument('--max-mb', type=float, default=0, help='시험용: 흘려 읽기를 이 MB 에서 끊음(0 = 끝까지)')
    ap.add_argument('--conns', type=int, default=CONNS, help='동시 연결 수')
    ap.add_argument('--chunk-mb', type=float, default=CHUNK / (1 << 20), help='조각 크기(MiB)')
    ap.add_argument('--urls-zeroth', default='', help='시험용: 거울 주소(쉼표) — 비면 openslr 공식 거울')
    ap.add_argument('--urls-musan', default='')
    ap.add_argument('--urls-rir', default='')
    ap.add_argument('--rir-rooms', default='40,15,15', help='small · medium · large 방 수(둘만 주면 large 0)')
    ap.add_argument('--rir-per-room', type=int, default=20)
    ap.add_argument('--check-cache', action='store_true', help='받지 않고 data/ 가 온전한지만 봄(0 = 됨 · 1 = 모자람 · 2 = 덜 받음)')
    a = ap.parse_args()
    if a.check_cache:
        sys.exit(check_cache(a.work))
    MAX_MB = a.max_mb
    CONNS = max(1, a.conns)
    CHUNK = max(1 << 14, int(a.chunk_mb * (1 << 20)))
    MIN_FREE_GB = a.min_free_gb
    only = set(a.only.split(','))
    ko = a.pool_ko_hours * 3600
    man = {}
    say('받기 시작', sysline(a.work))
    if 'zeroth' in only:
        man['zeroth'] = fetch_zeroth(a.work, a.n_voices, a.n_val_voices, ko, ko / 7, a.ko_test_hours * 3600,
                                     a.urls_zeroth.split(',') if a.urls_zeroth else ZEROTH, extra_mb=a.zeroth_extra_mb)
    if 'musan' in only:
        clip = {k: float(v) for k, v in (x.split(':') for x in a.musan_clip.split(','))}
        mm = {tuple(k.split('/')): float(v) for k, v in (x.split(':') for x in a.musan_max_min.split(','))} if a.musan_max_min else None
        man['musan'] = fetch_musan(a.work, a.urls_musan.split(',') if a.urls_musan else MUSAN, clip, mm)
    if 'rir' in only:
        nr = [int(v) for v in a.rir_rooms.split(',')] + [0, 0, 0]
        rooms = tuple((kind, k) for kind, k in zip(RIR_KINDS, nr[:3]) if k > 0)
        man['rir'] = fetch_rir(a.work, a.urls_rir.split(',') if a.urls_rir else RIRS, rooms, a.rir_per_room)
    for k, v in man.items():  # 갈래마다 한 장
        v['args'] = {'n_voices': a.n_voices, 'n_val_voices': a.n_val_voices, 'pool_ko_hours': a.pool_ko_hours, 'ko_test_hours': a.ko_test_hours,
                     'musan_clip': a.musan_clip, 'min_free_gb': a.min_free_gb}
        save_json(os.path.join(a.work, 'data', 'manifest_%s.json' % k), v)
    say('받기 끝', sysline(a.work))


if __name__ == '__main__':
    main()
