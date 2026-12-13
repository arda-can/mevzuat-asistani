# %% [markdown]
# # 2 · QLoRA ince ayarı (RAG'e uyumlu eğitim)
#
# **Qwen2.5-7B-Instruct** modeli 4-bit QLoRA ile eğitilir. Eğitim örnekleri RAFT yaklaşımıyla kurulur:
# modele soru + **bge-m3 ile gerçekten bulunan** 4 madde verilir.
#
# - %85 örnekte doğru madde bağlamdadır (karışık sırada, yanında yanıltıcı maddeler) → model doğru maddeyi
#   seçip kaynak göstermeyi öğrenir.
# - %15 örnekte doğru madde yoktur → model "Verilen kanun maddelerinde bu sorunun cevabı bulunmuyor." demeyi
#   öğrenir (uydurmak yerine).
#
# - **Çalışma zamanı:** A100 GPU
# - **Süre / maliyet:** 1 epoch ~1-1,5 saat, yaklaşık **15-20 işlem birimi**
# - **Girdi:** 1. not defterinin çıktısı `qa_egitim.jsonl`
# - **Çıktı:** Drive'da `mevzuat-asistani/adapter/` (LoRA ağırlıkları, ~150 MB) ve `madde_vektorleri.npy`
#
# Bağlantı koparsa not defterini baştan çalıştır: eğitim Drive'daki son kontrol noktasından devam eder.

# %%
from google.colab import drive

drive.mount("/content/drive")
CIKTI = "/content/drive/MyDrive/mevzuat-asistani"
REPO_URL = "https://github.com/arda-can/mevzuat-asistani.git"

!git clone -q {REPO_URL} /content/mevzuat-asistani 2>/dev/null || git -C /content/mevzuat-asistani pull -q
%cd /content/mevzuat-asistani
!pip install -q -U transformers peft trl bitsandbytes accelerate datasets sentence-transformers

# %%
import json
import random
import sys

import numpy as np

sys.path.insert(0, "/content/mevzuat-asistani")
from src.asistan.bolme import maddeleri_oku
from src.asistan.istemler import CEVAP_YOK, mesajlar

maddeler = {m["id"]: m for m in maddeleri_oku()}
madde_idleri = list(maddeler)
qa = [json.loads(s) for s in open(f"{CIKTI}/qa_egitim.jsonl", encoding="utf-8")]
assert all(k["bolum"] == "egitim" for k in qa), "Eğitim dosyasında test maddesi olmamalı"
print(len(qa), "eğitim sorusu,", len(maddeler), "madde")

# %% [markdown]
# ## Arama dizini (bge-m3)
# Tüm maddeler (test maddeleri dahil, çünkü gerçek kullanımda da aranırlar) vektöre çevrilir.
# Vektörler Drive'a kaydedilir; 3. not defteri ve API aynısını kullanır.

# %%
from sentence_transformers import SentenceTransformer

gomucu = SentenceTransformer("BAAI/bge-m3", device="cuda")
gomucu.max_seq_length = 1024


def madde_belgesi(m):
    baslik = f" – {m['baslik']}" if m["baslik"] else ""
    return f"{m['kanun']} md. {m['madde']}{baslik}\n{m['metin']}"


madde_vek = gomucu.encode(
    [madde_belgesi(maddeler[i]) for i in madde_idleri],
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True,
)
np.save(f"{CIKTI}/madde_vektorleri.npy", madde_vek.astype(np.float16))
json.dump(madde_idleri, open(f"{CIKTI}/madde_idleri.json", "w"))

soru_vek = gomucu.encode([k["soru"] for k in qa], batch_size=64, normalize_embeddings=True, show_progress_bar=True)
siralama = np.argsort(-(soru_vek @ madde_vek.T), axis=1)[:, :30]

konum = {mid: j for j, mid in enumerate(madde_idleri)}
ilk4 = np.mean([konum[k["madde_id"]] in siralama[i, :4] for i, k in enumerate(qa)])
print(f"Eğitim sorularında doğru madde ilk 4 sonuçta: {ilk4:.1%}")

# %% [markdown]
# ## RAFT eğitim örnekleri

# %%
K = 4
RED_ORANI = 0.15
rng = random.Random(42)
ornekler = []
for k, aday_sira in zip(qa, siralama):
    altin = k["madde_id"]
    adaylar = [madde_idleri[j] for j in aday_sira if madde_idleri[j] != altin]
    if rng.random() < RED_ORANI:
        # Cevabı içermediğinden emin olmak için başka kanunlardan gelen en benzer maddeler
        baska = [a for a in adaylar if maddeler[a]["kanun_no"] != maddeler[altin]["kanun_no"]]
        baglam, hedef = baska[:K], CEVAP_YOK
    else:
        baglam = adaylar[: K - 1] + [altin]
        rng.shuffle(baglam)
        hedef = k["cevap"]
    ornekler.append(
        {
            "madde_id": altin,
            "prompt": mesajlar(k["soru"], [maddeler[i] for i in baglam]),
            "completion": [{"role": "assistant", "content": hedef}],
        }
    )

# Doğrulama kümesi de MADDE düzeyinde ayrılır
egitim_maddeleri = sorted({o["madde_id"] for o in ornekler})
random.Random(7).shuffle(egitim_maddeleri)
dogrulama_maddeleri = set(egitim_maddeleri[: int(len(egitim_maddeleri) * 0.05)])

from datasets import Dataset

ds_egitim = Dataset.from_list([{"prompt": o["prompt"], "completion": o["completion"]} for o in ornekler if o["madde_id"] not in dogrulama_maddeleri])
ds_dogrulama = Dataset.from_list([{"prompt": o["prompt"], "completion": o["completion"]} for o in ornekler if o["madde_id"] in dogrulama_maddeleri])
print(ds_egitim, ds_dogrulama)
print(ds_egitim[0]["prompt"][1]["content"][:800], "\n→", ds_egitim[0]["completion"][0]["content"])

del gomucu
import gc

import torch

gc.collect()
torch.cuda.empty_cache()

# %% [markdown]
# ## Model ve eğitim

# %%
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

TEMEL = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(TEMEL)
model = AutoModelForCausalLM.from_pretrained(
    TEMEL,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    ),
    dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa",
)

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
ayarlar = SFTConfig(
    output_dir=f"{CIKTI}/kontrol_noktalari",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    max_length=3072,
    completion_only_loss=True,  # kayıp yalnızca cevap kısmında hesaplanır
    gradient_checkpointing=True,
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="none",
)
egitici = SFTTrainer(
    model=model,
    args=ayarlar,
    train_dataset=ds_egitim,
    eval_dataset=ds_dogrulama,
    processing_class=tok,
    peft_config=lora,
)
egitici.model.print_trainable_parameters()

# %%
import os

devam = os.path.isdir(ayarlar.output_dir) and any(d.startswith("checkpoint-") for d in os.listdir(ayarlar.output_dir))
egitici.train(resume_from_checkpoint=devam or None)
egitici.save_model(f"{CIKTI}/adapter")
tok.save_pretrained(f"{CIKTI}/adapter")
print("Adapter kaydedildi:", f"{CIKTI}/adapter")

# Drive'da yer kaplamasın: ara kontrol noktaları (~1 GB) artık gerekmiyor
import shutil

shutil.rmtree(ayarlar.output_dir, ignore_errors=True)
print("Ara kontrol noktaları silindi")

# %%
import pandas as pd

kayit = pd.DataFrame(egitici.state.log_history)
ax = kayit.dropna(subset=["loss"]).plot(x="step", y="loss", label="eğitim kaybı", figsize=(8, 4))
kayit.dropna(subset=["eval_loss"]).plot(x="step", y="eval_loss", label="doğrulama kaybı", ax=ax)
ax.figure.savefig(f"{CIKTI}/kayip_egrisi.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## Hızlı deneme (eğitimde görülmemiş bir test maddesinden)

# %%
test_qa = [json.loads(s) for s in open(f"{CIKTI}/qa_test.jsonl", encoding="utf-8")]
ornek = random.Random(3).choice(test_qa)
baglam = [maddeler[ornek["madde_id"]]]
girdi = tok.apply_chat_template(mesajlar(ornek["soru"], baglam), add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
egitici.model.eval()
with torch.no_grad():
    cikti = egitici.model.generate(**girdi, max_new_tokens=300, do_sample=False)
print("Soru:", ornek["soru"])
print("Model:", tok.decode(cikti[0, girdi["input_ids"].shape[1]:], skip_special_tokens=True))
print("Referans:", ornek["cevap"])
