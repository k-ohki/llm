# ③ Gemma 自身の埋め込みで「王様 − 男 + 女」を試す(①②の続き)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL)
name = next(k for k in header if k.endswith('embed_tokens.weight'))
WORDS = ' king queen man woman prince princess Paris France Tokyo Japan London England cat dog summer winter'.split()
E = {}
for w in WORDS:
    ids = tok.encode(' ' + w, add_special_tokens=False)
    if len(ids) == 1: E[w] = row(name, ids[0])        # 1トークンになる単語だけ使う
E = {w: v / np.linalg.norm(v) for w, v in E.items()}

def calc(a, minus, plus):
    q = E[a] - E[minus] + E[plus]; q /= np.linalg.norm(q)
    print(a, '-', minus, '+', plus, '→', sorted(((round(float(q @ v), 3), w) for w, v in E.items() if w not in (a, minus, plus)), reverse=True)[:4])
calc('king', 'man', 'woman'); calc('Paris', 'France', 'Japan'); calc('Tokyo', 'Japan', 'France')
