# ① Gemma 3 270M の「目次」と数行だけ読む(Colab・GPU不要)
# 準備(最初の1回):https://huggingface.co/google/gemma-3-270m で利用規約に同意し、
#   https://huggingface.co/settings/tokens で Read 権限のトークンを作る。下の login() で貼り付ける。
import json, struct, collections, requests, numpy as np
from huggingface_hub import login, get_token
if not get_token(): login()
MODEL = 'google/gemma-3-270m'
URL = f'https://huggingface.co/{MODEL}/resolve/main/model.safetensors'

def read(start, size):                                # ファイルの一部分だけもらう(HTTP Range)
    r = requests.get(URL, timeout=60, headers={'Range': f'bytes={start}-{start + size - 1}', 'Authorization': f'Bearer {get_token()}'})
    assert r.status_code == 206, f'{r.status_code}(401・403 なら規約への同意とトークンを確認)'
    return r.content                                  # 206 = 部分だけ返ってきた

n = struct.unpack('<Q', read(0, 8))[0]                # 先頭8バイト = 目次の長さ
header = json.loads(read(8, n)); header.pop('__metadata__', None)
base = 8 + n                                          # ここから先が数値の本体
print(f'目次 {n:,} バイト / 行列など {len(header):,} 個')

size = lambda t: int(np.prod(t['shape'])) if t['shape'] else 1
print(f"数の合計 {sum(size(t) for t in header.values()):,}")
group = collections.Counter()
for name, t in header.items():
    group[next((k for k in ('embed_tokens', 'mlp', 'self_attn') if k in name), 'その他')] += size(t)
for k, v in group.most_common(): print(f'{k:14}{v / 1e6:8.1f} M')
for name, t in header.items():
    if '.layers.0.' in name: print(name, t['dtype'], t['shape'])

# ② 必要な行だけ読む:埋め込み表の1行は 640 個 × 2 バイト = 1,280 バイト
def row(name, i):
    t = header[name]; w = t['shape'][1]; assert t['dtype'] == 'BF16'
    raw = np.frombuffer(read(base + t['data_offsets'][0] + i * w * 2, w * 2), '<u2')
    return (raw.astype('<u4') << 16).view('<f4')      # bfloat16 → 下に16ビットの0を足すと float32
