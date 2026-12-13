# %% [markdown]
# # 1 · Sentetik soru-cevap üretimi
#
# Her kanun maddesinden 3 soru-cevap çifti üretir (doğrudan, günlük dilde senaryo, ayrıntı).
# Üretici model **Qwen2.5-14B-Instruct** (Apache 2.0), **vLLM** ile toplu çalıştırılır; A100 dışında 4-bit AWQ sürümü kullanılır.
#
# - **Çalışma zamanı:** GPU (T4, L4 ya da A100; ayarlar otomatik seçilir) (Çalışma zamanı → Çalışma zamanı türünü değiştir)
# - **Süre / maliyet:** ~2.450 madde için T4'te ~2-3 saat (~3-4 işlem birimi); L4/A100'de daha hızlı
# - **Çıktı:** Hugging Face'te gizli `mevzuat-asistani-veri` deposunda `qa_egitim.jsonl` ve `qa_test.jsonl`
#
# Önce `DENEME = True` ile 20 maddede dene, çıktıları oku, sonra tamamını çalıştır.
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
ISARET = "/content/.kurulum_tamam_01"
if not os.path.exists(ISARET):
    !pip install -q vllm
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

from src.asistan.bolme import maddeleri_oku
from src.asistan.istemler import KAYNAK_RE, kaynak_etiketi, soru_uretim_mesajlari
from src.asistan.olcumler import json_ayikla

maddeler = {m["id"]: m for m in maddeleri_oku()}
bolme = json.load(open("data/processed/bolme.json", encoding="utf-8"))
test_idler = set(bolme["test"])
hedef_idler = bolme["egitim"] + bolme["test"]

DENEME = True  # Önce 20 maddeyle dene; çıktılar iyiyse False yapıp yeniden çalıştır
if DENEME:
    hedef_idler = random.Random(0).sample(hedef_idler, 20)
print(f"{len(hedef_idler)} madde için soru üretilecek")

# %%
from vllm import LLM, SamplingParams

# A100 dışında tam 14B model (~30 GB) sığmaz; resmi 4-bit AWQ sürümü (~10 GB) kullanılır
URETICI = "Qwen/Qwen2.5-14B-Instruct" if PROFIL == "a100" else "Qwen/Qwen2.5-14B-Instruct-AWQ"
llm = LLM(
    model=URETICI,
    dtype="float16" if PROFIL == "t4" else "auto",
    max_model_len=8192 if PROFIL != "t4" else 4096,
    gpu_memory_utilization=0.90,
)
ayarlar = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=1200, seed=0)

konusmalar = [soru_uretim_mesajlari(maddeler[i]) for i in hedef_idler]
ciktilar = llm.chat(konusmalar, ayarlar, use_tqdm=True)

# %%
kayitlar, hatali, gorulen = [], 0, set()
for mid, cikti in zip(hedef_idler, ciktilar):
    madde = maddeler[mid]
    veri = json_ayikla(cikti.outputs[0].text)
    if not veri or not isinstance(veri.get("sorular"), list):
        hatali += 1
        continue
    for s in veri["sorular"]:
        if not isinstance(s, dict):
            continue
        soru = str(s.get("soru", "")).strip()
        cevap = str(s.get("cevap", "")).strip()
        if len(soru) < 15 or len(cevap) < 30 or soru.lower() in gorulen:
            continue
        gorulen.add(soru.lower())
        # Modelin yazdığı kaynak etiketini sil, doğrusunu biz ekleyelim (yanlış madde numarasına karşı)
        cevap = KAYNAK_RE.sub("", cevap).strip() + " " + kaynak_etiketi(madde)
        kayitlar.append(
            {
                "madde_id": mid,
                "tur": str(s.get("tur", "")),
                "soru": soru,
                "cevap": cevap,
                "bolum": "test" if mid in test_idler else "egitim",
            }
        )

print(f"JSON'u okunamayan madde: {hatali}/{len(hedef_idler)}")
print(f"Üretilen soru: {len(kayitlar)}")
from collections import Counter

print(Counter(k["bolum"] for k in kayitlar), Counter(k["tur"] for k in kayitlar))

# %% [markdown]
# ## Elle kontrol
# Rastgele örnekleri oku. Bakılacaklar: soru maddeden cevaplanabiliyor mu, cevap maddede olmayan
# bilgi uyduruyor mu, senaryo soruları gerçekten günlük dilde mi?

# %%
for k in random.Random(1).sample(kayitlar, min(8, len(kayitlar))):
    m = maddeler[k["madde_id"]]
    print(f"— {m['kisa_ad']} md. {m['madde']} ({k['tur']})\nS: {k['soru']}\nC: {k['cevap']}\n")

# %%
if not DENEME:
    yollar = []
    for bolum in ("egitim", "test"):
        yol = YEREL / f"qa_{bolum}.jsonl"
        with open(yol, "w", encoding="utf-8") as f:
            for k in kayitlar:
                if k["bolum"] == bolum:
                    f.write(json.dumps(k, ensure_ascii=False) + "\n")
        yollar.append(yol)
    yukle(yollar, VERI, mesaj=f"Soru-cevaplar: {len(kayitlar)} soru")
else:
    print("DENEME modu: dosya kaydedilmedi. Çıktılar iyiyse DENEME = False yapıp baştan çalıştır.")
