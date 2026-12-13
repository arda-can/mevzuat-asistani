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
# - **Çalışma zamanı:** GPU (T4, L4 ya da A100; ayarlar otomatik seçilir)
# - **Süre / maliyet:** T4'te ~3-4 saat (~5 işlem birimi, örnekler 4.500 ile sınırlı); L4 ~3 saat, A100 ~1-1,5 saat
# - **Girdi:** 1. not defterinin çıktısı `qa_egitim.jsonl`
# - **Çıktı:** Hugging Face'te gizli `mevzuat-qwen2.5-7b-lora` deposunda LoRA adapter'ı (~160 MB);
#   `mevzuat-asistani-veri` deposunda `madde_vektorleri.npy`
#
# Bağlantı koparsa not defterini baştan çalıştır: eğitim Hugging Face'e yüklenen son kontrol noktasından devam eder.
#
# **Hazırlık (bir kez):** [huggingface.co](https://huggingface.co) hesabı aç → Settings → Access Tokens →
# *Create new token* (tür: **Write**). Colab'da sol menüdeki 🔑 anahtar simgesi → *Yeni gizli anahtar ekle* →
# ad: `HF_TOKEN`, değer: anahtar → **Not defteri erişimi** açık. Çıktılar Drive'a değil, Hugging Face'teki
# gizli depolara kaydedilir.

# %%
REPO_URL = "https://github.com/arda-can/mevzuat-asistani.git"
!git clone -q {REPO_URL} /content/mevzuat-asistani 2>/dev/null || git -C /content/mevzuat-asistani pull -q
%cd /content/mevzuat-asistani
import os
import shutil
import subprocess

# 1) GPU kontrolü
gpu = ""
if shutil.which("nvidia-smi"):
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
if not gpu:
    raise RuntimeError("GPU yok. Çalışma zamanı → Çalışma zamanı türünü değiştir → L4 GPU seç, sonra Tümünü çalıştır.")
print("GPU:", gpu)
bellek_mib = int(gpu.split(",")[1].strip().split()[0])
if bellek_mib < 14000:
    raise RuntimeError(f"Bu GPU'nun belleği {bellek_mib // 1024} GB; en az 15 GB (T4) gerekir.")
# Ayarlar GPU'ya göre seçilir: a100 (40 GB), l4 (24 GB), t4 (15 GB, bfloat16 desteklemez)
PROFIL = "a100" if bellek_mib >= 35000 else "l4" if bellek_mib >= 20000 else "t4"
print("Ayar profili:", PROFIL)

# 2) Kurulum: paketler PyTorch'u güncellediği için kurulumdan sonra oturum yeniden başlatılmalı.
#    İlk çalıştırmada oturum kendiliğinden yeniden başlar; bağlantı gelince tekrar "Tümünü çalıştır" de.
ISARET = "/content/.kurulum_tamam_02"
if not os.path.exists(ISARET):
    !pip install -q -U transformers peft trl bitsandbytes accelerate datasets sentence-transformers huggingface_hub
    open(ISARET, "w").close()
    print("Kurulum bitti, oturum yeniden başlatılıyor. Bağlantı gelince yeniden 'Tümünü çalıştır' de.")
    os.kill(os.getpid(), 9)

import sys

sys.path.insert(0, "/content/mevzuat-asistani")
from src.asistan.hub import MODEL_DEPOSU, VERI_DEPOSU, YEREL, giris, indir, yukle

kullanici = giris()
VERI = f"{kullanici}/{VERI_DEPOSU}"
MODEL = f"{kullanici}/{MODEL_DEPOSU}"
print("Hugging Face kullanıcısı:", kullanici)

# %%
import json
import random

import numpy as np

from src.asistan.bolme import maddeleri_oku
from src.asistan.istemler import CEVAP_YOK, mesajlar

maddeler = {m["id"]: m for m in maddeleri_oku()}
madde_idleri = list(maddeler)
qa = [json.loads(s) for s in open(indir("qa_egitim.jsonl", VERI), encoding="utf-8")]
assert all(k["bolum"] == "egitim" for k in qa), "Eğitim dosyasında test maddesi olmamalı"
print(len(qa), "eğitim sorusu,", len(maddeler), "madde")

# %% [markdown]
# ## Arama dizini (bge-m3)
# Tüm maddeler (test maddeleri dahil, çünkü gerçek kullanımda da aranırlar) vektöre çevrilir.
# Vektörler Hugging Face'e yüklenir; 3. not defteri ve API aynısını kullanır.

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
np.save(YEREL / "madde_vektorleri.npy", madde_vek.astype(np.float16))
json.dump(madde_idleri, open(YEREL / "madde_idleri.json", "w"))
yukle([YEREL / "madde_vektorleri.npy", YEREL / "madde_idleri.json"], VERI, mesaj="bge-m3 madde vektörleri")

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

# T4 yavaş olduğu için eğitim örnekleri sınırlanır (~3 saat); diğer GPU'larda hepsi kullanılır
if PROFIL == "t4" and len(ornekler) > 4500:
    ornekler = random.Random(11).sample(ornekler, 4500)
    print("T4: eğitim 4.500 örnekle sınırlandı")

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
HESAP_TIPI = torch.float16 if PROFIL == "t4" else torch.bfloat16  # T4 bfloat16 desteklemez
tok = AutoTokenizer.from_pretrained(TEMEL)
model = AutoModelForCausalLM.from_pretrained(
    TEMEL,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=HESAP_TIPI,
        bnb_4bit_use_double_quant=True,
    ),
    dtype=HESAP_TIPI,
    device_map={"": 0},
    attn_implementation="sdpa",
)

# Sınırı aşan örnek kırpılırsa cevabın sonu (kaynak etiketi) kaybolur; bu yüzden kırpmak yerine atılır
MAKS_TOKEN = 3072


def token_sayisi(ornek):
    metin = tok.apply_chat_template(ornek["prompt"] + ornek["completion"], tokenize=False)
    return len(tok(metin)["input_ids"])


onceki = len(ds_egitim)
ds_egitim = ds_egitim.filter(lambda o: token_sayisi(o) <= MAKS_TOKEN)
ds_dogrulama = ds_dogrulama.filter(lambda o: token_sayisi(o) <= MAKS_TOKEN)
if len(ds_dogrulama) > 200:  # doğrulama her 50 adımda bir çalışır; süre için sınırlanır
    ds_dogrulama = ds_dogrulama.shuffle(seed=0).select(range(200))
print(f"Uzunluk sınırını aşan {onceki - len(ds_egitim)} eğitim örneği atıldı; kalan {len(ds_egitim)}")

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
ayarlar = SFTConfig(
    output_dir=str(YEREL / "kontrol_noktalari"),
    num_train_epochs=1,
    # Etkin grup boyutu iki GPU'da da 16
    per_device_train_batch_size={"a100": 4, "l4": 2, "t4": 1}[PROFIL],
    gradient_accumulation_steps={"a100": 4, "l4": 8, "t4": 16}[PROFIL],
    per_device_eval_batch_size=1,  # büyük sözlükte (152k) doğrulama çıktıları çok bellek ister
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    max_length=MAKS_TOKEN,
    completion_only_loss=True,  # kayıp yalnızca cevap kısmında hesaplanır
    gradient_checkpointing=True,
    bf16=PROFIL != "t4",
    fp16=PROFIL == "t4",
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    # Kontrol noktaları gizli model deposuna yüklenir; bağlantı koparsa oradan devam edilir
    push_to_hub=True,
    hub_model_id=MODEL,
    hub_private_repo=True,
    hub_strategy="checkpoint",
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
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

# Önceki oturumdan kalan kontrol noktası varsa Hub'dan indirip devam et
api = HfApi()
son_nokta = None
if api.repo_exists(MODEL) and any(f.startswith("last-checkpoint/") for f in api.list_repo_files(MODEL)):
    snapshot_download(MODEL, allow_patterns="last-checkpoint/*", local_dir=ayarlar.output_dir)
    son_nokta = str(Path(ayarlar.output_dir) / "last-checkpoint")
    print("Kaldığı yerden devam ediliyor:", son_nokta)

egitici.train(resume_from_checkpoint=son_nokta)
egitici.save_model(str(YEREL / "adapter"))
egitici.push_to_hub(commit_message="Eğitim tamamlandı: en iyi adapter")
# Ara kontrol noktası (~500 MB, optimizer durumu dahil) artık gerekmiyor
if any(f.startswith("last-checkpoint/") for f in api.list_repo_files(MODEL)):
    api.delete_folder("last-checkpoint", repo_id=MODEL, commit_message="Ara kontrol noktası silindi")
print(f"Adapter → https://huggingface.co/{MODEL}")

# %%
import pandas as pd

kayit = pd.DataFrame(egitici.state.log_history)
ax = kayit.dropna(subset=["loss"]).plot(x="step", y="loss", label="eğitim kaybı", figsize=(8, 4))
kayit.dropna(subset=["eval_loss"]).plot(x="step", y="eval_loss", label="doğrulama kaybı", ax=ax)
ax.figure.savefig(YEREL / "kayip_egrisi.png", dpi=150, bbox_inches="tight")
yukle([YEREL / "kayip_egrisi.png"], VERI, mesaj="Kayıp eğrisi")

# %% [markdown]
# ## Hızlı deneme (eğitimde görülmemiş bir test maddesinden)

# %%
test_qa = [json.loads(s) for s in open(indir("qa_test.jsonl", VERI), encoding="utf-8")]
ornek = random.Random(3).choice(test_qa)
baglam = [maddeler[ornek["madde_id"]]]
girdi = tok.apply_chat_template(mesajlar(ornek["soru"], baglam), add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
egitici.model.eval()
with torch.no_grad():
    cikti = egitici.model.generate(**girdi, max_new_tokens=300, do_sample=False)
print("Soru:", ornek["soru"])
print("Model:", tok.decode(cikti[0, girdi["input_ids"].shape[1]:], skip_special_tokens=True))
print("Referans:", ornek["cevap"])
