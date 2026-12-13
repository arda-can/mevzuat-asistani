# %% [markdown]
# # 3 · Değerlendirme
#
# Test soruları, eğitimde hiç görülmemiş **368 maddeden** üretilmiştir.
#
# 1. **Arama:** bge-m3 (yoğun), BM25 (kelime) ve ikisinin birleşimi (RRF) → Recall@k, MRR
# 2. **Cevap:** üç sistem karşılaştırılır
#    - A: temel model, RAG yok
#    - B: temel model + RAG
#    - C: ince ayarlı model + RAG
#    Ölçüler: kaynak doğruluğu, "cevap yok" davranışı ve hakem model puanı (1-5).
#
# - **Çalışma zamanı:** GPU (T4, L4 ya da A100; ayarlar otomatik seçilir)
# - **Süre / maliyet:** T4'te ~1,5-2 saat (~2-3 işlem birimi); L4/A100'de daha hızlı
# - **Girdi:** Hugging Face'teki gizli depolardan `qa_test.jsonl`, `madde_vektorleri.npy` ve LoRA adapter'ı
# - **Çıktı:** `mevzuat-asistani-veri` deposunda `sonuclar.md`
#
# Not: vLLM aynı oturumda ikinci bir modeli yüklerken belleği tam boşaltamayabilir. 4. bölümden (hakem) önce
# **Çalışma zamanı → Oturumu yeniden başlat** yapıp ilk iki kod hücresini ve 4. bölümü çalıştır;
# önceki cevaplar Hugging Face'e kaydedilmiş olur.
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
ISARET = "/content/.kurulum_tamam_03"
if not os.path.exists(ISARET):
    !pip install -q vllm sentence-transformers rank_bm25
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
import re

import numpy as np
import pandas as pd

from src.asistan.bolme import maddeleri_oku
from src.asistan.istemler import CEVAP_YOK, mesajlar
from src.asistan.olcumler import cevap_ozeti, json_ayikla, mrr, recall_at_k

maddeler = {m["id"]: m for m in maddeleri_oku()}
madde_idleri = json.load(open(indir("madde_idleri.json", VERI)))
madde_vek = np.load(indir("madde_vektorleri.npy", VERI)).astype(np.float32)
test_qa = [json.loads(s) for s in open(indir("qa_test.jsonl", VERI), encoding="utf-8")]
assert all(k["bolum"] == "test" for k in test_qa)
print(len(test_qa), "test sorusu")

# %% [markdown]
# ## 1 · Arama değerlendirmesi

# %%
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def kelimeler(metin):
    return re.findall(r"\w+", metin.lower().replace("İ", "i").replace("I", "ı"))


bm25 = BM25Okapi([kelimeler(f"{maddeler[i]['baslik']} {maddeler[i]['metin']}") for i in madde_idleri])
gomucu = SentenceTransformer("BAAI/bge-m3", device="cuda")
soru_vek = gomucu.encode([k["soru"] for k in test_qa], batch_size=64, normalize_embeddings=True, show_progress_bar=True)

N = 20
yogun = np.argsort(-(soru_vek @ madde_vek.T), axis=1)[:, :N]
kelime = np.array([np.argsort(-bm25.get_scores(kelimeler(k["soru"])))[:N] for k in test_qa])


def rrf(*listeler, k=60):
    """Reciprocal Rank Fusion: iki sıralamayı birleştirir."""
    puan = {}
    for liste in listeler:
        for sira, j in enumerate(liste):
            puan[j] = puan.get(j, 0) + 1 / (k + sira + 1)
    return sorted(puan, key=puan.get, reverse=True)[:N]


birlesik = [rrf(a, b) for a, b in zip(yogun, kelime)]
dogrular = [k["madde_id"] for k in test_qa]
aramalar = {"bge-m3": yogun, "BM25": kelime, "Hibrit (RRF)": birlesik}
arama_tablosu = pd.DataFrame(
    {
        ad: {
            "Recall@1": recall_at_k([[madde_idleri[j] for j in s] for s in sonuc], dogrular, 1),
            "Recall@4": recall_at_k([[madde_idleri[j] for j in s] for s in sonuc], dogrular, 4),
            "Recall@10": recall_at_k([[madde_idleri[j] for j in s] for s in sonuc], dogrular, 10),
            "MRR@10": mrr([[madde_idleri[j] for j in s] for s in sonuc], dogrular, 10),
        }
        for ad, sonuc in aramalar.items()
    }
).T.round(3)
arama_tablosu.to_csv(YEREL / "arama_sonuclari.csv")
yukle([YEREL / "arama_sonuclari.csv"], VERI, mesaj="Arama sonuçları")
arama_tablosu

# %%
EN_IYI = arama_tablosu["Recall@4"].idxmax()
print("Cevap üretiminde kullanılacak arama:", EN_IYI)
K = 4
baglamlar = [[madde_idleri[j] for j in s[:K]] for s in aramalar[EN_IYI]]
for k, b in zip(test_qa, baglamlar):
    k["baglam"] = b
del gomucu

# %% [markdown]
# ## 2 · Cevap üretimi (A, B, C)

# %%
import torch
from vllm import LLM, SamplingParams
from huggingface_hub import snapshot_download
from vllm.lora.request import LoRARequest

# T4'te 7B model (15 GB) sığmaz: aynı modelin resmi 4-bit AWQ sürümü kullanılır, LoRA onun üstüne uygulanır
TEMEL = "Qwen/Qwen2.5-7B-Instruct" if PROFIL != "t4" else "Qwen/Qwen2.5-7B-Instruct-AWQ"
ORNEK_SAYISI = 400  # maliyet için alt küme; tamamı için len(test_qa)
ornekler = random.Random(0).sample(test_qa, min(ORNEK_SAYISI, len(test_qa)))

llm = LLM(
    model=TEMEL,
    dtype="float16" if PROFIL == "t4" else "bfloat16",
    max_model_len=8192 if PROFIL != "t4" else 4096,
    enable_lora=True,
    max_lora_rank=16,
    gpu_memory_utilization=0.85 if PROFIL != "t4" else 0.90,
)
ayar = SamplingParams(temperature=0.0, max_tokens=400)
adapter_yolu = snapshot_download(MODEL, local_dir=str(YEREL / "adapter"), ignore_patterns=["last-checkpoint/*"])
ince_ayar = LoRARequest("mevzuat", 1, adapter_yolu)

ragsiz = [
    [
        {"role": "system", "content": "Türk mevzuatı hakkında soruları sade Türkçeyle yanıtla. Dayandığın maddeyi [Kaynak: <kanun> md. <no>] biçiminde belirt."},
        {"role": "user", "content": k["soru"]},
    ]
    for k in ornekler
]
ragli = [mesajlar(k["soru"], [maddeler[i] for i in k["baglam"]]) for k in ornekler]

cevap_A = [o.outputs[0].text for o in llm.chat(ragsiz, ayar)]
cevap_B = [o.outputs[0].text for o in llm.chat(ragli, ayar)]
cevap_C = [o.outputs[0].text for o in llm.chat(ragli, ayar, lora_request=ince_ayar)]

for k, a, b, c in zip(ornekler, cevap_A, cevap_B, cevap_C):
    k.update(cevap_A=a, cevap_B=b, cevap_C=c)
with open(YEREL / "test_cevaplari.jsonl", "w", encoding="utf-8") as f:
    for k in ornekler:
        f.write(json.dumps(k, ensure_ascii=False) + "\n")
yukle([YEREL / "test_cevaplari.jsonl"], VERI, mesaj="Test cevapları (A, B, C)")

# %%
def beklenen(k):
    """Doğru madde bağlamda varsa beklenen kaynak, yoksa None (model 'cevap yok' demeli)."""
    m = maddeler[k["madde_id"]]
    return (m["kisa_ad"], m["madde"]) if k["madde_id"] in k["baglam"] else None


beklenenler = [beklenen(k) for k in ornekler]
print(f"Doğru madde bağlamda: {sum(b is not None for b in beklenenler)}/{len(ornekler)}")
kaynak_tablosu = pd.DataFrame(
    {
        "A: temel, RAG yok": cevap_ozeti(cevap_A, [(maddeler[k["madde_id"]]["kisa_ad"], maddeler[k["madde_id"]]["madde"]) for k in ornekler]),
        "B: temel + RAG": cevap_ozeti(cevap_B, beklenenler),
        "C: ince ayar + RAG": cevap_ozeti(cevap_C, beklenenler),
    }
).T.round(3)
kaynak_tablosu.to_csv(YEREL / "kaynak_sonuclari.csv")
yukle([YEREL / "kaynak_sonuclari.csv"], VERI, mesaj="Kaynak gösterme sonuçları")
kaynak_tablosu

# %% [markdown]
# ## 3 · Örnek karşılaştırma

# %%
for k in random.Random(5).sample(ornekler, 3):
    m = maddeler[k["madde_id"]]
    print(f"SORU ({m['kisa_ad']} md. {m['madde']}): {k['soru']}\n")
    for ad in "ABC":
        print(f"[{ad}] {k['cevap_' + ad]}\n")
    print("=" * 80)

# %% [markdown]
# ## 4 · Hakem model puanı
#
# Önce **oturumu yeniden başlat**, kurulum ve ikinci hücreyi çalıştır, sonra buradan devam et.
# Hakem: Qwen2.5-14B-Instruct (A100 dışında 4-bit AWQ). Referans cevap ve madde metni verilir, 1-5 arası puanlar.
# Sınır: soruları üreten model de aynı aile olduğu için hakem referans üslubunu kayırabilir;
# sonuçlar göreli karşılaştırma için anlamlıdır, mutlak doğruluk ölçüsü değildir.

# %%
from vllm import LLM, SamplingParams

ornekler = [json.loads(s) for s in open(indir("test_cevaplari.jsonl", VERI), encoding="utf-8")]
HAKEM = "Qwen/Qwen2.5-14B-Instruct" if PROFIL == "a100" else "Qwen/Qwen2.5-14B-Instruct-AWQ"
hakem = LLM(
    model=HAKEM,
    dtype="float16" if PROFIL == "t4" else "auto",
    max_model_len=8192 if PROFIL != "t4" else 4096,
    gpu_memory_utilization=0.90,
)

HAKEM_SABLON = """Bir hukuk asistanının cevabını değerlendir.

Kanun maddesi:
{madde}

Soru: {soru}
Referans cevap: {referans}
Değerlendirilecek cevap: {cevap}

Puanlama (yalnızca doğruluk ve eksiksizlik; üslup önemsiz):
5 = referansla aynı hükmü doğru ve eksiksiz veriyor
4 = doğru, küçük bir eksik var
3 = kısmen doğru, önemli bir eksik veya belirsizlik var
2 = çoğunlukla yanlış ya da alakasız
1 = yanlış, uydurma ya da cevap vermiyor

Yalnızca JSON döndür: {{"puan": <1-5>, "gerekce": "<tek cümle>"}}"""

istekler, anahtarlar = [], []
for i, k in enumerate(ornekler):
    m = maddeler[k["madde_id"]]
    for ad in "ABC":
        istekler.append([{"role": "user", "content": HAKEM_SABLON.format(madde=m["metin"][:4000], soru=k["soru"], referans=k["cevap"], cevap=k["cevap_" + ad])}])
        anahtarlar.append((i, ad))
yanitlar = hakem.chat(istekler, SamplingParams(temperature=0.0, max_tokens=150))
for (i, ad), y in zip(anahtarlar, yanitlar):
    veri = json_ayikla(y.outputs[0].text) or {}
    ornekler[i]["puan_" + ad] = veri.get("puan")

# %%
puan_tablosu = pd.DataFrame(
    {
        ad: {
            "ortalama puan": np.nanmean([k["puan_" + h] or np.nan for k in ornekler]),
            "puan ≥ 4 oranı": np.mean([(k["puan_" + h] or 0) >= 4 for k in ornekler]),
        }
        for ad, h in [("A: temel, RAG yok", "A"), ("B: temel + RAG", "B"), ("C: ince ayar + RAG", "C")]
    }
).T.round(3)
puan_tablosu

# %%
bolumler = [
    ("Arama (test soruları)", pd.read_csv(indir("arama_sonuclari.csv", VERI), index_col=0)),
    ("Kaynak gösterme", pd.read_csv(indir("kaynak_sonuclari.csv", VERI), index_col=0)),
    ("Hakem puanı", puan_tablosu),
]
with open(YEREL / "sonuclar.md", "w", encoding="utf-8") as f:
    for baslik, tablo in bolumler:
        f.write(f"### {baslik}\n\n{tablo.to_markdown()}\n\n")
yukle([YEREL / "sonuclar.md"], VERI, mesaj="Değerlendirme sonuçları")
print(open(YEREL / "sonuclar.md", encoding="utf-8").read())
