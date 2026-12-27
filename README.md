# 手でさわるLLM入門

行列1枚から始めて、小さな Transformer を学習させ、最後に Gemma 3 270M の重みファイルを開くまでを、図を動かしながら学ぶ教材です。日本語と英語を切り替えられます。

**▶ 教材を開く: https://k-ohki.github.io/llm/**

同じ内容を claude.ai でも公開しています: https://claude.ai/artifact/U9Qm9JtQJkbBifco9F8eY4

## 開き方

`index.html` をブラウザで開くだけで動きます。外から読み込むのは Google Fonts だけで、オフラインでも別の書体で表示されます。

## 構成

| 章 | 内容 |
|---|---|
| 1〜4 | 行列(2×2、3×3)、微分と勾配降下、層と活性化 |
| 5〜8 | 単語ベクトル(王様 − 男 + 女)、Attention、最小の言語モデル、Transformer の学習 |
| 9〜11 | Gemma 3 270M の設計図、重みファイル、動いている途中の値 |
| 寄り道 | CNN |
| 修了試験 | 章ごとの点数、PyTorch 実技の採点、合格証 |

## Google Colab 用コード(`colab/`)

ページに埋め込んであるものと同じです。セルに貼り付けて実行します。

| ファイル | 章 | 内容 |
|---|---|---|
| `matrix_art.py` | 1 | 行列のくり返しで描く9パターン |
| `word_vectors.py` | 5 | 実際の日本語単語ベクトルで足し算・引き算 |
| `tiny_gpt.py` | 8 | ページ内のモデルと同じ構造を PyTorch で学習 |
| `gemma_1_header.py` → `gemma_2_embedding.py` | 10 | 重みファイルの目次と必要な行だけを読む |
| `gemma_3_load.py` → `gemma_4_inspect.py` → `gemma_5_ablate_steer.py` | 11 | 途中の値の取り出し、部品を止める実験、方向の足し込み |
| `exam.ipynb`(元は `exam.py`) | 修了試験 | 1人ずつ違う PyTorch 実技の課題 |

- 矢印のあるものは、同じノートブックで順に実行してください。
- Gemma のコードには、[モデルページ](https://huggingface.co/google/gemma-3-270m)での規約への同意と、Hugging Face のトークンが必要です。
- Gemma のコードは、同じ構造の超小型モデルで動作を確認しました。実際の 270M の重みと Colab では未確認です。

## 直し方

`src/` か `colab/` を編集して、次を実行すると `index.html` が作り直されます(Python 3 の標準機能だけで動きます)。`index.html` は直接編集しないでください。

```sh
python3 build.py
```

| ファイル | 中身 |
|---|---|
| `src/base.html` | もとの版。1〜4・6・7章と CNN の本文、図、英訳はここ |
| `src/chapters.html` | 5・8〜11章とトップの本文(`日本語¦¦English` の形) |
| `src/chapters.js` / `src/chapters.css` | 上の章の動く図、確認問題、見た目 |
| `src/exam.html` / `src/exam.js` / `src/exam.css` | 章末テスト、実技の採点、合格証 |
| `src/tiny.js` | ページ内で動く小さな Transformer(学習も含む) |
| `src/tiny_weights.json` | その学習済みの重み |
| `src/word_vectors.json` | 単語ベクトル266語 |

## 修了試験のしくみ

- 各章100点(理解テスト40点+PyTorch 実技60点)。第1〜11章のすべてで80点以上なら合格証が出ます。
- 課題は名前と受験番号から作られ、1人ずつ違います。`colab/exam.py` と `src/exam.js` は同じ乱数で同じ課題を作るので、片方を変えたらもう片方も合わせてください。
- 第4・7・8章は学習済みの重みを提出し、ページがその重みを動かして採点します。
- 合格証の画像は証拠になりません。証明ファイル(JSON)をページで開くと、最初から採点し直します。
- 本人が解いたか、コードを誰が書いたかは判定できません。

## データの出典とライセンス

- `src/word_vectors.json` と、`index.html` に埋め込んだ同じデータ: chiVe 1.1(Works Applications、Apache-2.0)を収録した spaCy [ja_core_news_md 3.8.0](https://github.com/explosion/spacy-models/releases/tag/ja_core_news_md-3.8.0)(Explosion、CC BY-SA 4.0)から266語を抜き出し、8ビット整数に丸めたもの。この部分は [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.ja) に従います。
- Gemma の重みは含まれていません。利用には Gemma の利用規約が適用されます。
