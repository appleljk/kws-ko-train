# TFLite 로 내보냄: 입력 [1, 16, 96] float32(임베딩 16칸) → 출력 [1, 1] 점수(0 ~ 1).
#   openWakeWord 는 torch → ONNX → onnx_tf → TFLite(train.py:573-593 · tensorflow 2.8 · onnx_tf 1.10 = 낡아 지금 파이썬에서 깨지기 쉬움)
#   → 여기는 같은 층을 Keras 로 다시 세우고 torch 무게를 그대로 옮김(Dense 무게 = 전치 · LayerNorm eps 1e-5 = torch 기본) → 기본 연산만으로 변환.
#   텐서플로 판 = tensorflow-cpu 2.15.1(make_embedding.py 와 같음).
#   견줌: check.npz(train.py 가 낸 입력 · torch 점수) 와 TFLite 점수 차이 1e-4 넘으면 빨강.
#   부름: python kws/export_tflite.py --work <작업 폴더>  (텐서플로 venv · torch 없음)
import argparse
import hashlib
import json
import os

import numpy as np
import tensorflow as tf

N_FRAMES, DIM = 16, 96


def build(sd):
    d = sd['layer1.weight'].shape[0]
    n_blocks = len({k.split('.')[1] for k in sd if k.startswith('blocks.')})
    inp = tf.keras.Input((N_FRAMES, DIM), batch_size=1, name='embeddings')
    x = tf.keras.layers.Flatten()(inp)
    layers = []

    def dense_ln(x, wkey, lnkey):
        dl = tf.keras.layers.Dense(d)
        ln = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        y = tf.keras.layers.ReLU()(ln(dl(x)))
        layers.append((dl, wkey, ln, lnkey))
        return y

    x = dense_ln(x, 'layer1', 'layernorm1')
    for b in range(n_blocks):
        x = dense_ln(x, 'blocks.%d.fcn_layer' % b, 'blocks.%d.layer_norm' % b)
    last = tf.keras.layers.Dense(1, activation='sigmoid', name='score')
    out = last(x)
    model = tf.keras.Model(inp, out)
    for dl, wkey, ln, lnkey in layers:
        dl.set_weights([sd[wkey + '.weight'].T, sd[wkey + '.bias']])
        ln.set_weights([sd[lnkey + '.weight'], sd[lnkey + '.bias']])
    last.set_weights([sd['last_layer.weight'].T, sd['last_layer.bias']])
    return model, d, n_blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--name', default='kws.tflite')
    a = ap.parse_args()
    sd = dict(np.load(os.path.join(a.work, 'weights.npz')))
    model, d, nb = build(sd)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    flat = conv.convert()
    out = os.path.join(a.work, 'out')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, a.name)
    with open(path, 'wb') as f:
        f.write(flat)
    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    chk = np.load(os.path.join(a.work, 'check.npz'))
    got = []
    for x in chk['x']:
        it.set_tensor(i['index'], x[None].astype(np.float32))
        it.invoke()
        got.append(float(it.get_tensor(o['index']).reshape(-1)[0]))
    diff = float(np.max(np.abs(np.asarray(got) - chk['y'])))
    try:
        bare = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        bare.allocate_tensors()
        ops = sorted({op['op_name'] for op in bare._get_ops_details()})
    except Exception:  # noqa: BLE001
        ops = None
    info = {'file': a.name, 'bytes': len(flat), 'sha256': hashlib.sha256(flat).hexdigest(), 'tensorflow': tf.__version__,
            'input': {'name': i['name'], 'shape': i['shape'].tolist(), 'dtype': i['dtype'].__name__},
            'output': {'name': o['name'], 'shape': o['shape'].tolist(), 'dtype': o['dtype'].__name__},
            'layer_dim': int(d), 'n_blocks': int(nb), 'max_abs_diff_vs_torch': diff, 'ops': ops}
    with open(os.path.join(a.work, 'export.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))
    if diff > 1e-4:
        raise SystemExit('TFLite 와 torch 점수 차이가 큼: %g' % diff)


if __name__ == '__main__':
    main()
