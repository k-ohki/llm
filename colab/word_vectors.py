# 単語の足し算・引き算を、実際の日本語単語ベクトルで試す(Google Colab・CPUでOK)
# 初回だけ: 下の行の先頭の # を外して実行し、モデルを入れる
# !pip install -q spacy https://github.com/explosion/spacy-models/releases/download/ja_core_news_md-3.8.0/ja_core_news_md-3.8.0-py3-none-any.whl
import numpy as np, spacy
nlp = spacy.load('ja_core_news_md')
vec = lambda w: nlp.vocab[w].vector / np.linalg.norm(nlp.vocab[w].vector)

WORDS = '王様 女王 国王 王妃 王女 王子 姫 男 女 男性 女性 父 母 兄 姉 夫 妻 息子 娘 日本 東京 フランス パリ イギリス ロンドン ドイツ ベルリン 寿司 パスタ 日本酒 ワイン 夏 冬 暑い 寒い 飲む 読む 水 本 猫 犬 子猫 子犬'.split()
WORDS = [w for w in WORDS if nlp.vocab[w].has_vector]
E = np.stack([vec(w) for w in WORDS])                 # 単語数 × 300 の行列

def calc(plus, minus=(), top=5, hide_inputs=True):
    q = sum(vec(w) for w in plus) - sum((vec(w) for w in minus), np.zeros(300))
    score = E @ (q / np.linalg.norm(q))               # 全単語とのコサイン類似度 = 行列の積1回
    skip = set(plus) | set(minus) if hide_inputs else set()
    best = [i for i in np.argsort(-score) if WORDS[i] not in skip][:top]
    print(' + '.join(plus), *(f'− {m}' for m in minus), '→', [(WORDS[i], round(float(score[i]), 2)) for i in best])

calc(['王様', '女性'], hide_inputs=False)             # 足すだけ
calc(['王様', '女'], ['男'])                          # 男を引いて女を足す
calc(['王様', '女'], ['男'], hide_inputs=False)       # 入力の単語を隠さない場合
calc(['東京', 'フランス'], ['日本'])
calc(['寿司', 'イタリア'], ['日本'])
calc(['飲む', '本'], ['水'])

# ---------- 塩ラーメンと味噌ラーメンは似ている? ----------
cos = lambda a, b: round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 2)
bowl = lambda taste: (vec(taste) + vec('ラーメン')) / 2          # 1語では載っていないので真ん中を取る
TASTES = ['塩', '味噌', '醤油', '豚骨']
mean = sum(bowl(t) for t in TASTES) / 4
for b in TASTES[1:]:
    print('塩 ×', b, '| 丸ごと', cos(bowl('塩'), bowl(b)), '| 味の言葉だけ', cos(vec('塩'), vec(b)),
          '| ラーメンの平均から', cos(bowl('塩') - mean, bowl(b) - mean))
print('対照実験 塩ラーメン × 電車ラーメン', cos(bowl('塩'), bowl('電車')))   # 「ラーメン」を共有するだけで出る値
print('塩ラーメン × 寿司', cos(bowl('塩'), vec('寿司')))

# ---------- 全体としての類似度:平均を引く → コサイン → 全ペア中の順位 ----------
import random
Z = E - E.mean(0); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
S = Z @ Z.T                                                  # 全ペアの類似度 = 行列の積1回
i, j = np.triu_indices(len(WORDS), 1); pairs = S[i, j]
def score(a, b):
    s = S[WORDS.index(a), WORDS.index(b)]
    print(a, '×', b, round(float(s), 2), f'上位 {(pairs >= s).mean() * 100:.1f}%')
def ranking(word=None, top=10):                              # 省略するとランダムに1語選ぶ
    word = word or random.choice(WORDS); o = np.argsort(-S[WORDS.index(word)])
    o = [k for k in o if WORDS[k] != word]
    print(f'「{word}」に似ている:', [WORDS[k] for k in o[:top]]); print(f'「{word}」に似ていない:', [WORDS[k] for k in o[::-1][:top]])
score('暑い', '寒い'); ranking()
k = pairs.argmin(); print('いちばん似ていない2語:', WORDS[i[k]], WORDS[j[k]], round(float(pairs[k]), 2))
