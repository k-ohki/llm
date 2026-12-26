# ④ 本体を読み込む(Colab。CPUのままで動く大きさ。ダウンロードは約570MB)
# 準備(①をまだ実行していない場合):https://huggingface.co/google/gemma-3-270m で規約に同意し、トークンを用意
import torch, json
from huggingface_hub import login, get_token
from transformers import AutoTokenizer, AutoModelForCausalLM
if not get_token(): login()
MODEL = 'google/gemma-3-270m'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='eager').to(dev).eval()   # eager = 注目の重みを返せる方式
# Gemma 4 E2B で試すなら:MODEL = 'google/gemma-4-E2B-it'、dtype=torch.bfloat16、T4 GPU(約10GB)

core = getattr(model.model, 'language_model', model.model)    # 文章用の本体
layers, norm, head = core.layers, core.norm, model.get_output_embeddings()
text_cfg = model.config.get_text_config()
print(len(layers), '層', type(layers[0]).__name__)
