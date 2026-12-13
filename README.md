# Mevzuat Asistanı

Türk kanunları hakkındaki soruları, ilgili maddeleri bulup **kaynak göstererek** yanıtlayan bir asistan.
Arama tarafında RAG (bge-m3 + BM25), cevap tarafında **QLoRA ile ince ayarlanmış Qwen2.5-7B** kullanılır.

> **Durum:** Veri hattı ve eğitim/değerlendirme not defterleri hazır; Colab'da eğitim ve sonuçlar bekleniyor.
> Bu proje eğitim amaçlıdır, hukuki danışmanlık değildir.

## Ne yapar?

```
Soru: "Kiraladığım evin kombisi bozuldu, ev sahibi yaptırmak zorunda mı?"
        │
        ▼
  Arama (bge-m3 + BM25, 2.523 madde) ──► en ilgili 4 madde
        │
        ▼
  İnce ayarlı Qwen2.5-7B ──► sade Türkçe cevap + [Kaynak: TBK md. 301]
                             ya da "Verilen kanun maddelerinde bu sorunun cevabı bulunmuyor."
```

## Veri

| Kanun | Madde |
|---|---:|
| Türk Medeni Kanunu (4721) | 1.019 |
| Türk Borçlar Kanunu (6098) | 648 |
| Türk Ceza Kanunu (5237) | 344 |
| Karayolları Trafik Kanunu (2918) | 180 |
| İş Kanunu (4857) | 117 |
| Tüketicinin Korunması Hakkında Kanun (6502) | 95 |
| Kat Mülkiyeti Kanunu (634) | 84 |
| Kişisel Verilerin Korunması Kanunu (6698) | 36 |
| **Toplam** | **2.523** |

- Metinler [mevzuat.gov.tr](https://www.mevzuat.gov.tr)'den indirilir. Kanun metinleri FSEK md. 31 gereği serbestçe çoğaltılabilir.
- `src/veri/ayristir.py` HTML'i madde madde ayırır: geçici ve ek maddeleri tanır, mülga maddeleri atar, madde başlığını çıkarır.
- **Bölme madde düzeyinde yapılır** (`src/asistan/bolme.py`): 2.087 eğitim, 368 test maddesi, her kanundan aynı oranda.
  Aynı maddeden üretilen sorular hem eğitimde hem testte olsaydı model maddeyi ezberler, test skoru yapay olarak yükselirdi.

## Yöntem

| Adım | Not defteri | Ne yapılır | Tahmini maliyet (T4) |
|---|---|---|---|
| 1 | [`01_soru_uretimi`](notebooks/01_soru_uretimi.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arda-can/mevzuat-asistani/blob/master/notebooks/01_soru_uretimi.ipynb) | Qwen2.5-14B-Instruct (vLLM) her maddeden 3 soru-cevap üretir: doğrudan, günlük dilde senaryo, ayrıntı | ~3-4 birim |
| 2 | [`02_qlora_egitim`](notebooks/02_qlora_egitim.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arda-can/mevzuat-asistani/blob/master/notebooks/02_qlora_egitim.ipynb) | bge-m3 dizini + RAFT tarzı eğitim verisi + Qwen2.5-7B QLoRA (4-bit, r=16) | ~5 birim |
| 3 | [`03_degerlendirme`](notebooks/03_degerlendirme.ipynb) [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arda-can/mevzuat-asistani/blob/master/notebooks/03_degerlendirme.ipynb) | Arama ölçümleri + üç sistemin karşılaştırması + hakem model puanı | ~3 birim |

**RAFT tarzı eğitim:** Model soruyu, aramanın gerçekten bulduğu 4 maddeyle birlikte görür.
Örneklerin %85'inde doğru madde bu dördün arasındadır (sırası karışık, yanında yanıltıcı maddeler);
%15'inde yoktur ve beklenen cevap "bu maddelerde cevap yok"tur. Böylece model hem doğru maddeyi seçmeyi
hem de uydurmamayı öğrenir.

**Değerlendirme:** Test soruları eğitimde görülmemiş maddelerden gelir. Ölçülenler:

- Arama: Recall@1/4/10 ve MRR (bge-m3, BM25 ve ikisinin RRF ile birleşimi)
- Cevap: doğru maddeyi kaynak gösterme oranı, gereksiz/doğru "cevap yok" oranı, hakem model puanı (1-5)
- Karşılaştırılan sistemler: A) temel model, RAG yok · B) temel model + RAG · C) ince ayarlı model + RAG

## Sonuçlar

_Colab çalıştırmasından sonra eklenecek._

## Çalıştırma

Veri hattı yalnızca Python standart kütüphanesini kullanır:

```sh
python -m src.veri.indir        # kanunları indir (data/raw, git'e girmez)
python -m src.veri.ayristir     # data/processed/maddeler.jsonl
python -m src.asistan.bolme     # data/processed/bolme.json
python -m pytest                # testler
python araclar/notebook_derle.py  # notebooks/kaynak/*.py -> notebooks/*.ipynb
```

Not defterleri Colab'da açılır: T4, L4 ya da A100; ayarlar GPU belleğine göre otomatik seçilir. A100 dışında 14B üretici ve hakem
modelin 4-bit AWQ sürümü kullanılır; T4'te float16 kullanılır ve eğitim 4.500 örnekle sınırlanır. Google Drive gerekmez: ara çıktılar (soru-cevaplar, vektörler,
LoRA adapter'ı, sonuçlar) Hugging Face Hub'da gizli depolarda tutulur. Bunun için Colab'ın gizli anahtarlarına
`HF_TOKEN` adıyla Write yetkili bir Hugging Face anahtarı eklenir (`src/asistan/hub.py`).
Not defterleri git'te `notebooks/kaynak/` altında düz Python olarak durur; `.ipynb` dosyaları bunlardan üretilir.

## Proje yapısı

```
src/veri/        indirme ve madde ayrıştırma
src/asistan/     bölme, istem şablonları, ölçümler (not defterleri ve API ortak kullanır)
notebooks/       Colab not defterleri (kaynak/ altında düz Python hâlleri)
data/processed/  maddeler.jsonl, bolme.json
tests/           birim testleri
```

## Sınırlar

- Soru-cevaplar bir dil modeliyle üretildi; elle örneklem kontrolü yapılır ama tamamı insan tarafından doğrulanmadı.
- Hakem model, soruları üreten modelle aynı aileden; puanlar sistemleri karşılaştırmak için anlamlıdır, mutlak doğruluk ölçüsü değildir.
- Madde başlıkları kaynak HTML'de ayrı işaretlenmediği için sezgisel olarak çıkarılır; bazılarında bölüm adı da yer alır.
- Mevzuat değişir; metinler indirildikleri tarihteki hâlleridir.

## Lisans

Kod MIT lisanslıdır. Kanun metinleri kamuya açıktır (FSEK md. 31).
