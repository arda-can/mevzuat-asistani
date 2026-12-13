"""İstem (prompt) şablonları ve kaynak gösterme biçimi.

Eğitimde, değerlendirmede ve API'de aynı şablonlar kullanılır; şablon
değişirse ince ayarlı model bunu görmemiş olur, bu yüzden tek yerde durur.
"""

from __future__ import annotations

import re

CEVAP_YOK = "Verilen kanun maddelerinde bu sorunun cevabı bulunmuyor."

SISTEM = (
    "Sen Türk mevzuatı hakkında soruları yanıtlayan bir asistansın. "
    "Yalnızca sana verilen kanun maddelerine dayanarak, sade ve doğru Türkçeyle cevap ver. "
    "Cevabın sonunda dayandığın her madde için [Kaynak: <kanun> md. <no>] biçiminde kaynak göster. "
    f'Verilen maddelerde cevap yoksa yalnızca "{CEVAP_YOK}" yaz; tahmin yürütme. '
    "Bu bir hukuki danışmanlık değildir; somut durumlar için avukata başvurulmalıdır."
)


def kaynak_etiketi(madde: dict) -> str:
    return f"[Kaynak: {madde['kisa_ad']} md. {madde['madde']}]"


def baglam_metni(maddeler: list[dict], maks_karakter: int = 2500) -> str:
    """RAG ile bulunan maddeleri modele verilecek metne çevirir."""
    parcalar = []
    for m in maddeler:
        baslik = f" – {m['baslik']}" if m.get("baslik") else ""
        govde = m["metin"] if len(m["metin"]) <= maks_karakter else m["metin"][:maks_karakter] + " […]"
        parcalar.append(f"### {m['kisa_ad']} md. {m['madde']}{baslik}\n{govde}")
    return "\n\n".join(parcalar)


def mesajlar(soru: str, maddeler: list[dict]) -> list[dict]:
    """Sohbet şablonuna verilecek mesaj listesi (cevap hariç)."""
    kullanici = f"Kanun maddeleri:\n\n{baglam_metni(maddeler)}\n\nSoru: {soru}"
    return [{"role": "system", "content": SISTEM}, {"role": "user", "content": kullanici}]


# ---- Kaynak çıkarma -------------------------------------------------------

KAYNAK_RE = re.compile(r"\[Kaynak:\s*(?P<kanun>[^\]]+?)\s+md\.\s*(?P<madde>[^\]]+?)\s*\]")


def kaynaklari_cikar(cevap: str) -> set[tuple[str, str]]:
    """Cevaptaki [Kaynak: X md. N] etiketlerini (kanun, madde) çiftleri olarak döndürür."""
    return {(m["kanun"].strip(), m["madde"].strip()) for m in KAYNAK_RE.finditer(cevap)}


def cevap_yok_mu(cevap: str) -> bool:
    return CEVAP_YOK.rstrip(".").lower() in cevap.lower()


# ---- Soru üretimi -----------------------------------------------------------

SORU_URETIM_SISTEM = (
    "Türk hukuku alanında eğitim verisi hazırlayan dikkatli bir uzmansın. "
    "Yalnızca verilen madde metnine dayanırsın; metinde olmayan bilgi eklemezsin."
)

SORU_URETIM_SABLON = """Aşağıdaki kanun maddesinden 3 soru-cevap çifti üret.

{kisa_ad} md. {madde}{baslik}
{metin}

Kurallar:
1. "dogrudan": Maddenin düzenlediği kuralı doğrudan soran bir soru.
2. "senaryo": Sıradan bir vatandaşın günlük dille soracağı, somut bir olay anlatan soru. Kanun adı veya madde numarası geçmesin.
3. "ayrinti": Bir süre, oran, istisna, şart ya da sonucu soran bir soru. Madde böyle bir ayrıntı içermiyorsa maddenin başka bir yönünü sor.
- Cevaplar 2-5 cümle olsun, yalnızca madde metnine dayansın ve sonunda tam olarak {etiket} yazsın.
- Maddeden cevaplanamayacak soru üretme.

Yalnızca şu JSON biçiminde yanıt ver:
{{"sorular": [{{"tur": "dogrudan", "soru": "...", "cevap": "..."}}, {{"tur": "senaryo", "soru": "...", "cevap": "..."}}, {{"tur": "ayrinti", "soru": "...", "cevap": "..."}}]}}"""


def soru_uretim_mesajlari(madde: dict, maks_karakter: int = 4000) -> list[dict]:
    baslik = f" – {madde['baslik']}" if madde.get("baslik") else ""
    metin = madde["metin"][:maks_karakter]
    icerik = SORU_URETIM_SABLON.format(
        kisa_ad=madde["kisa_ad"], madde=madde["madde"], baslik=baslik, metin=metin, etiket=kaynak_etiketi(madde)
    )
    return [{"role": "system", "content": SORU_URETIM_SISTEM}, {"role": "user", "content": icerik}]
