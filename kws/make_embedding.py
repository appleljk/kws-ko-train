# 임베딩 모델 만들기 — 공개 원본 Google speech_embedding(TF Hub google/speech_embedding/1 · Apache-2.0)을 받아 TFLite 로 바꿈.
#   하는 일: ① 모델 받기(hub.load · TF1 Hub 꼴 = signatures['default']) ② 입력 길이 몇 갈래로 돌려 「창 · 걸음 · 차원」 을 잼
#            ③ 입력 = 고정 길이 창 [1, window] float32(-1 ~ 1 · 16kHz) · 출력 = [칸 수, 차원] 으로 묶은 TFLite(기본 연산만 · 안 되면 멈춤)
#              원 그래프엔 배치마다 도는 map(TF1 while + TensorArrayV3)이 있어 기본 연산으로 안 바뀜(ERROR_NEEDS_FLEX_OPS)
#              → 변수를 상수로 굳힌 뒤 배치 1 고정으로 map 을 걷음(unmap · 몸 연산은 그대로 · 읽기 = 입력[0] · 모으기 = 몸 출력에 배치 축)
#            ④ TFLite 와 원본을 같은 소리로 돌려 차이를 찍음(1e-3 넘음 = 멈춤) · 긴 소리를 창으로 밀어 돌린 값 = 원본이 긴 소리 통째로 낸 칸과 견줌
#            ⑤ <이름>.info.json(크기 · 입력 · 출력 꼴 · 잰 창 · 걸음 · 차이 · 쓴 연산) 씀.
#   해시 맞댐: 받은 원본 파일 = SOURCE_SHA256 과 다르면 멈춤 · 만든 파일 = REF_SHA256(기준 변환본)과 맞대어 같음 / 다름을 찍고 info 에 남김.
#     만든 파일은 같은 원본 · 같은 텐서플로 판이라도 CPU 에 따라 상수 접기 반올림(무게 끝자리 1e-7 쯤)이 달라 해시가 다를 수 있음 = 멈추지 않음(④ 의 1e-3 이 막음).
#   소리 저장 0 · 밖으로 보냄 0(받기만).
#   부름: python kws/make_embedding.py --out assets   (텐서플로 venv)
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--url', default='https://tfhub.dev/google/speech_embedding/1')
p.add_argument('--window', type=int, default=12400)
p.add_argument('--name', default='speech_embedding.tflite')
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
RATE = 16000
# 원본(google/speech_embedding/1) 파일 해시 — 다르면 멈춤
SOURCE_SHA256 = {
    'saved_model.pb': '9f779fd8c7b9adbde53fc5d0d44ba3ded059a6e0475e398e4f8a08bbe6c1cd7b',
    'variables/variables.index': 'fc7348fe7687e7af51bc61076b55b6b853ce1d9c1da344f3899d581408655368',
    'variables/variables.data-00000-of-00001': '12a35efcb8c76fbf81a72b6d51a28b85d9ac9565defcb26629b5c0cfd6bb5d11',
}
REF_SHA256 = 'd9f4fed30bc720870c6bf9c137b1320f64574313062bbe0493f2f137d48a668c'  # 기준 변환본(--window 12400 · tensorflow-cpu 2.15.1)

print('tensorflow', tf.__version__, 'tensorflow_hub', hub.__version__)
src = hub.resolve(a.url)  # 받아서 푼 폴더
for name, want in SOURCE_SHA256.items():
    with open(os.path.join(src, name), 'rb') as f:
        got = hashlib.sha256(f.read()).hexdigest()
    print('source sha256', name, got, 'ok' if got == want else 'DIFFERENT')
    if got != want:
        sys.exit('받은 원본이 다름: %s' % name)
obj = hub.load(src)
sig = obj.signatures['default']
ins = sig.structured_input_signature[1]
outs = sig.structured_outputs
print('signature input', {k: (v.shape.as_list() if v.shape.rank is not None else None, v.dtype.name) for k, v in ins.items()})
print('signature output', {k: (v.shape.as_list() if v.shape.rank is not None else None, v.dtype.name) for k, v in outs.items()})
in_name = next(iter(ins))
out_key = 'default' if 'default' in outs else next(iter(outs))


def tone(n, seed=0):
    # 시험 소리 = 높낮이가 바뀌는 소리 + 작은 잡음(-1 ~ 1)
    r = np.random.default_rng(seed)
    t = np.arange(n) / RATE
    f = 200 + 600 * t / max(t[-1], 1e-6)
    x = 0.3 * np.sin(2 * np.pi * f * t) + 0.02 * r.standard_normal(n)
    return x.astype(np.float32).reshape(1, n)


def ref(x):
    return sig(**{in_name: tf.constant(x)})[out_key].numpy()


# ② 창 · 걸음 · 차원 재기 — 길이마다 출력 꼴(못 돎 = 그 길이는 창보다 짧음)
probe = {}
for n in sorted({a.window - 1280, a.window - 1, a.window, a.window + 1279, a.window + 1280, a.window + 2560, RATE, 2 * RATE}):
    try:
        probe[n] = list(ref(tone(n)).shape)
    except Exception as e:  # noqa: BLE001 — 재는 중 못 돎 = 꼴 대신 까닭
        probe[n] = 'err ' + type(e).__name__
    print('probe samples', n, '->', probe[n])
ok = {n: s for n, s in probe.items() if isinstance(s, list)}
if not ok:
    sys.exit('어느 길이로도 못 돎 — 서명 · 주소 확인')
frames = {n: int(np.prod(s[1:-1])) for n, s in ok.items()}
dim = next(iter(ok.values()))[-1]
shortest = min(ok)
step = None
if a.window in frames and a.window + 1280 in frames and frames[a.window + 1280] > frames[a.window]:
    step = 1280 // (frames[a.window + 1280] - frames[a.window])
print('measured dim', dim, 'shortest ok', shortest, 'frames', frames, 'step', step)

# ③ 고정 창 TFLite
W = a.window


def unmap(gd, x_name, window):
    # 배치 1 고정 · TF1 map(while + TensorArrayV3) 을 몸 연산 한 번으로 갈아끼움. 몸 연산(stft · 멜 · log · 칸 나눔)은 손대지 않음.
    reads = [n for n in gd.node if n.op == 'TensorArrayReadV3']
    writes = [n for n in gd.node if n.op == 'TensorArrayWriteV3']
    gathers = [n for n in gd.node if n.op == 'TensorArrayGatherV3']
    if not (len(reads) == len(writes) == len(gathers) == 1):
        sys.exit('map 꼴이 예상과 다름(read %d · write %d · gather %d) — 원 그래프가 바뀜' % (len(reads), len(writes), len(gathers)))
    read, write, gather = reads[0], writes[0], gathers[0]
    loop = read.name.rsplit('/', 1)[0] + '/'
    f32 = tf.float32.as_datatype_enum
    i32 = tf.int32.as_datatype_enum
    # 고리 안 읽기(배치 i 번째 소리) = 입력[0]
    read.op = 'Squeeze'
    del read.input[:]
    read.input.append(x_name)
    read.attr.clear()
    read.attr['T'].type = f32
    read.attr['squeeze_dims'].list.i.append(0)
    # 고리 뒤 모으기(배치 쌓기) = 몸 출력(write 의 값)에 배치 축
    ax = gd.node.add()
    ax.name = gather.name + '/unmap_axis'
    ax.op = 'Const'
    ax.attr['dtype'].type = i32
    ax.attr['value'].tensor.CopyFrom(tf.make_tensor_proto(0, tf.int32))
    body_out = write.input[2]
    gather.op = 'ExpandDims'
    del gather.input[:]
    gather.input.extend([body_out, ax.name])
    gather.attr.clear()
    gather.attr['T'].type = f32
    gather.attr['Tdim'].type = i32
    # 고리 들어가는 문(Enter) = 그대로 넘김 · 고리 몸 상수들의 고리 제어 의존(^map/while/Identity) 걷음
    for n in gd.node:
        if n.op == 'Enter':
            t = n.attr['T'].type
            n.op = 'Identity'
            n.attr.clear()
            n.attr['T'].type = t
            del n.input[1:]
        keep = [i for i in n.input if not i.startswith('^' + loop)]
        del n.input[:]
        n.input.extend(keep)
    ph = next(n for n in gd.node if n.name == x_name)
    ph.attr['shape'].shape.Clear()
    for d in (1, window):
        ph.attr['shape'].shape.dim.add().size = d
    return loop


frozen = convert_variables_to_constants_v2(sig)
gd = frozen.graph.as_graph_def()
x_name = frozen.inputs[0].name.split(':')[0]
y_name = frozen.outputs[0].name.split(':')[0]
loop = unmap(gd, x_name, W)
gd = tf.compat.v1.graph_util.extract_sub_graph(gd, [y_name])
left = sorted({n.op for n in gd.node} & {'Enter', 'Exit', 'Merge', 'Switch', 'NextIteration', 'LoopCond', 'TensorArrayV3', 'TensorArrayScatterV3', 'TensorArrayReadV3', 'TensorArrayWriteV3', 'TensorArrayGatherV3'})
print('unmap', loop, 'left loop ops', left, 'nodes', len(gd.node))
if left:
    sys.exit('map 을 다 못 걷음: %s' % left)
wrapped = tf.compat.v1.wrap_function(lambda: tf.compat.v1.import_graph_def(gd, name=''), [])
flat_fn = wrapped.prune(wrapped.graph.get_tensor_by_name(x_name + ':0'), wrapped.graph.get_tensor_by_name(y_name + ':0'))
g = tone(W, 7)
print('unmapped graph vs original max abs diff', float(np.max(np.abs(flat_fn(tf.constant(g)).numpy() - ref(g)))))


@tf.function(input_signature=[tf.TensorSpec([1, W], tf.float32, name='samples')])
def run(x):
    return {'embedding': tf.reshape(flat_fn(x), [-1, dim])}


conv = tf.lite.TFLiteConverter.from_concrete_functions([run.get_concrete_function()], wrapped)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
try:
    flat = conv.convert()
except Exception as e:  # noqa: BLE001
    print('builtins only = 못 바꿈:', type(e).__name__, str(e)[:2000])
    sys.exit('기본 연산만으로 못 바꿈')
path = os.path.join(a.out, a.name)
with open(path, 'wb') as f:
    f.write(flat)

# ④ 원본 · TFLite 견줌
it = tf.lite.Interpreter(model_path=path)
it.allocate_tensors()
inp = it.get_input_details()[0]
outp = it.get_output_details()[0]
print('tflite input', inp['name'], inp['shape'].tolist(), inp['dtype'].__name__)
print('tflite output', outp['name'], outp['shape'].tolist(), outp['dtype'].__name__)


def lite(x):
    it.set_tensor(inp['index'], x)
    it.invoke()
    return it.get_tensor(outp['index'])


# 같은 소리 = 높낮이 소리 셋 · 큰 잡음 · 작은 잡음 · 고요(0)
cases = [tone(W, s) for s in range(3)]
cases.append(np.random.default_rng(10).uniform(-1, 1, (1, W)).astype(np.float32))
cases.append((0.01 * np.random.default_rng(11).standard_normal((1, W))).astype(np.float32))
cases.append(np.zeros((1, W), np.float32))
diff = 0.0
peak = 0.0
for x in cases:
    r = ref(x).reshape(-1, dim)
    diff = max(diff, float(np.max(np.abs(lite(x) - r))))
    peak = max(peak, float(np.max(np.abs(r))))
print('max abs diff tflite vs tf', diff, 'output peak', peak)
# 창을 걸음마다 밀어 돌린 값 = 원본이 긴 소리 통째로 낸 칸들과 같은가
slide = None
if step:
    long = tone(W + 6 * step, 12)
    whole = ref(long).reshape(-1, dim)
    rows = [lite(long[:, i * step:i * step + W]).reshape(-1, dim)[0] for i in range(whole.shape[0])]
    slide = float(np.max(np.abs(np.stack(rows) - whole)))
    print('slide windows', len(rows), 'max abs diff vs whole-signal original', slide)
try:
    # 모델 안 연산만(파이썬 돌림 쪽 XNNPACK 대리자 = DELEGATE 칸이 끼지 않게 대리자 없이 엶)
    bare = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    bare.allocate_tensors()
    ops = sorted({o['op_name'] for o in bare._get_ops_details()})
except Exception:  # noqa: BLE001 — 연산 목록은 참고 · 못 읽어도 됨
    ops = None
print('tflite ops', ops)

# ⑤ 한 장 적음
size = os.path.getsize(path)
sha = hashlib.sha256(flat).hexdigest()
info = {
    'source': a.url,
    'tensorflow': tf.__version__,
    'file': a.name,
    'bytes': size,
    'sha256': sha,
    'same_as_reference': sha == REF_SHA256,
    'source_sha256': SOURCE_SHA256,
    'input': {'shape': inp['shape'].tolist(), 'dtype': inp['dtype'].__name__, 'rate': RATE, 'range': '-1..1'},
    'output': {'shape': outp['shape'].tolist(), 'dtype': outp['dtype'].__name__},
    'window': W,
    'step': step,
    'dim': dim,
    'shortest_ok': shortest,
    'probe': {str(k): v for k, v in probe.items()},
    'max_abs_diff': diff,
    'output_peak': peak,
    'slide_max_abs_diff': slide,
    'ops': ops,
    'graph_change': 'variables frozen · TF1 map(while + TensorArrayV3) removed with batch fixed to 1 · body ops unchanged',
}
with open(os.path.join(a.out, a.name + '.info.json'), 'w') as f:
    json.dump(info, f, indent=1)
print(json.dumps(info, indent=1))
print('기준 변환본 해시와', '같음' if sha == REF_SHA256 else '다름(CPU 마다 다른 반올림 · 원본과 차이는 위 max abs diff)', sha)
LIMIT = 1e-3
if diff > LIMIT or (slide is not None and slide > LIMIT):
    sys.exit('TFLite 와 원본 차이가 큼(%.6f · 밈 %s) — 바꾼 모델을 쓰지 말 것' % (diff, slide))
