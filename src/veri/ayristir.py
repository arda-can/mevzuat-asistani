"""İndirilen kanun HTML'lerini madde madde JSONL'e çevirir.

Her satır bir maddedir: RAG'de bir arama birimi, soru üretiminde bir kaynak.
Madde başlığı (ör. "Gece süresi ve gece çalışmaları") en iyi çabayla çıkarılır;
kaynak HTML'de başlıklar ayrı bir etiketle işaretlenmediği için kusursuz değildir.

Kullanım:
    python -m src.veri.ayristir
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from pathlib import Path

from .indir import HAM_DIZIN, KOK
from .kanunlar import KANUNLAR, Kanun

CIKTI = KOK / "data" / "processed" / "maddeler.jsonl"

# "Madde 1 -", "MADDE 1-", "Madde\n17 –", "Ek Madde 2 -", "GEÇİCİ MADDE 3-", "Madde 5/A -"
MADDE_RE = re.compile(
    r"(?P<tur>(?:GEÇİCİ|Geçici|EK|Ek)\s+)?(?:MADDE|Madde)\s+(?P<no>\d+(?:\s*/\s*[A-ZÇĞİÖŞÜ])?)\s*[-–—]\s*"
)
# Bölüm başlıkları: "İKİNCİ BÖLÜM", "BİRİNCİ KISIM" vb.
BOLUM_RE = re.compile(r".*\b(?:KISIM|BÖLÜM|KİTAP|AYIRIM|KESİM)\b\s*", re.DOTALL)
# Başlığı gövdeden ayıran son cümle sonu. "I." / "D." gibi numaralandırmaları cümle sonu saymaz.
CUMLE_SONU_RE = re.compile(r"(?<![A-ZÇĞİÖŞÜ])(?<!\b[IVX]{2})(?<!\b[IVX]{3})[.;:)]\s")
# Son maddeden sonra gelen ekler (değişiklik listeleri, cetveller) gövdeye karışmasın.
SON_EK_RE = re.compile(
    r"(KANUNA EK VE DEĞİŞİKLİK GETİREN|İŞLENEMEYEN HÜKÜMLER|DEĞİŞİKLİK İŞLEYEN MEVZUATIN|"
    r"YÜRÜRLÜĞE İŞLENEMEYEN|EK CETVEL|\(1\) SAYILI CETVEL)",
)
MAKS_GOVDE = 8000


def duz_metin(ham_html: str) -> str:
    s = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", ham_html)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s).replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def baslik_ayir(ara: str) -> tuple[str, str]:
    """İki madde arasındaki metni (önceki maddenin gövdesi, sonraki maddenin başlığı) olarak böler."""
    # Eski kanunlarda (2918, 634) başlıklar ":" ile biter; o iki nokta cümle sonu sayılmasın.
    ara = ara.rstrip()
    arama_sonu = len(ara) - 1 if ara.endswith(":") else len(ara)
    kuyruk_basi = max(0, arama_sonu - 300)
    son = None
    for m in CUMLE_SONU_RE.finditer(ara, kuyruk_basi, arama_sonu):
        son = m
    if son is None:
        govde, baslik = "", ara
    else:
        govde, baslik = ara[: son.end()].strip(), ara[son.end():].strip()
    baslik = BOLUM_RE.sub("", baslik).strip(" :-–")
    if re.fullmatch(r"[\d\s()]*", baslik):  # dipnot numarası gibi kalıntılar
        baslik = ""
    if len(baslik) > 150:  # büyük olasılıkla başlık değil, gövdenin devamı
        govde, baslik = ara.strip(), ""
    return govde, baslik


def ayristir(kanun: Kanun, metin: str) -> list[dict]:
    eslesmeler = list(MADDE_RE.finditer(metin))
    maddeler: list[dict] = []
    onceki_baslik = baslik_ayir(metin[: eslesmeler[0].start()])[1] if eslesmeler else ""
    for i, m in enumerate(eslesmeler):
        bitis = eslesmeler[i + 1].start() if i + 1 < len(eslesmeler) else len(metin)
        ara = metin[m.end():bitis]
        if i + 1 < len(eslesmeler):
            govde, sonraki_baslik = baslik_ayir(ara)
        else:
            kes = SON_EK_RE.search(ara)
            govde, sonraki_baslik = (ara[: kes.start()] if kes else ara).strip(), ""
        # str.capitalize() Türkçe İ'yi bozar ("GEÇİCİ" -> "Geçi̇ci̇"); türü ilk harften çıkar.
        tur_ham = (m.group("tur") or "").strip()
        tur = "" if not tur_ham else "Geçici" if tur_ham[0] in "Gg" else "Ek"
        no = re.sub(r"\s+", "", m.group("no"))
        madde_adi = f"{tur} {no}".strip() if tur else no
        maddeler.append(
            {
                "id": f"{kanun.no}-{'g' if tur == 'Geçici' else 'e' if tur == 'Ek' else 'm'}{no.replace('/', '')}",
                "kanun_no": kanun.no,
                "kanun": kanun.ad,
                "kisa_ad": kanun.kisa_ad,
                "madde": madde_adi,
                "baslik": onceki_baslik,
                "metin": govde[:MAKS_GOVDE],
            }
        )
        onceki_baslik = sonraki_baslik
    return maddeler


def temizle(maddeler: list[dict]) -> list[dict]:
    """Yürürlükten kalkmış, boş ve tekrar eden maddeleri ayıklar."""
    sonuc, gorulen = [], set()
    for m in maddeler:
        govde = m["metin"]
        mulga = govde.startswith("(Mülga") and len(govde) < 200
        if mulga or len(govde) < 25 or m["id"] in gorulen:
            continue
        gorulen.add(m["id"])
        sonuc.append(m)
    return sonuc


def main() -> None:
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    tum: list[dict] = []
    for kanun in KANUNLAR:
        metin = duz_metin((HAM_DIZIN / f"{kanun.no}.html").read_text(encoding="utf-8"))
        ham = ayristir(kanun, metin)
        temiz = temizle(ham)
        tum.extend(temiz)
        print(f"{kanun.kisa_ad:<24} {len(ham):5d} madde bulundu, {len(temiz):5d} kaldı")
    with CIKTI.open("w", encoding="utf-8") as f:
        for m in tum:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    uzunluk = sorted(len(m["metin"]) for m in tum)
    print(f"\nToplam {len(tum)} madde -> {CIKTI.relative_to(KOK)}")
    print(f"Gövde uzunluğu (karakter): medyan {uzunluk[len(uzunluk) // 2]}, en uzun {uzunluk[-1]}")
    print(f"Başlığı boş olan: {sum(1 for m in tum if not m['baslik'])}")
    print("Kanun başına:", dict(Counter(m["kisa_ad"] for m in tum)))


if __name__ == "__main__":
    main()
