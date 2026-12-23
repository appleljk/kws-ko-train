# 폴더의 wav(16kHz · 16비트 · 한 줄)마다 TFLite 임베딩을 창 · 걸음으로 밀어 구워 <이름>.emb(float32 작은 끝 · 칸마다 dim)로 씀.
#   부름: python3 -I kws/embed_dump.py <모델.tflite> <소리 폴더> <쓸 폴더> [창] [걸음]   (common.embed_dir 가 부름)
#   돌림 = ai-edge-litert(Apache-2.0) · 없으면 tensorflow.lite.
import os
import sys
import wave

import numpy as np

if len(sys.argv) < 4:
    sys.exit('args: <모델.tflite> <소리 폴더> <쓸 폴더> [창 12400] [걸음 1280]')
model, rec, out = sys.argv[1:4]
W = int(sys.argv[4]) if len(sys.argv) > 4 else 12400
S = int(sys.argv[5]) if len(sys.argv) > 5 else 1280
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tensorflow.lite import Interpreter  # type: ignore

it = Interpreter(model_path=model)
it.allocate_tensors()
inp = it.get_input_details()[0]
outp = it.get_output_details()[0]
os.makedirs(out, exist_ok=True)
n = 0
for name in sorted(os.listdir(rec)):
    if not name.endswith('.wav'):
        continue
    with wave.open(os.path.join(rec, name), 'rb') as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            sys.exit('16kHz · 한 줄 · 16비트 wav 만: ' + name)
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768.0
    rows = []
    for st in range(0, len(pcm) - W + 1, S):
        it.set_tensor(inp['index'], pcm[st:st + W].reshape(1, W))
        it.invoke()
        rows.append(it.get_tensor(outp['index']).reshape(-1))
    arr = np.asarray(rows, dtype='<f4')
    arr.tofile(os.path.join(out, name[:-4] + '.emb'))
    n += 1
print('emb files', n, 'window', W, 'step', S, '->', out)
