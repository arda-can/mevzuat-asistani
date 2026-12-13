"""Maddeleri eğitim/test olarak böler.

Bölme SORU düzeyinde değil MADDE düzeyinde yapılır: aynı maddeden üretilen
sorular hem eğitimde hem testte olursa model maddeyi ezberler ve test skoru
şişer (veri sızıntısı). Test maddelerinin soruları eğitimde hiç görülmez;
ama bu maddeler RAG dizininde durur, çünkü gerçek kullanımda da aranabilirler.

Kullanım:
    python -m src.asistan.bolme
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
MADDELER = KOK / "data" / "processed" / "maddeler.jsonl"
BOLME = KOK / "data" / "processed" / "bolme.json"
TEST_ORANI = 0.15
TOHUM = 42

# Soru üretmeye değmeyecek usul maddeleri
ATLANACAK_BASLIKLAR = {"yürürlük", "yürütme", "yönetmelik", "yönetmelikler", "değiştirilen ve eklenen hükümler"}


def maddeleri_oku(yol: Path = MADDELER) -> list[dict]:
    with yol.open(encoding="utf-8") as f:
        return [json.loads(satir) for satir in f if satir.strip()]


def soru_uretilebilir(madde: dict) -> bool:
    return madde["baslik"].strip().lower() not in ATLANACAK_BASLIKLAR and len(madde["metin"]) >= 80


def bol(maddeler: list[dict], test_orani: float = TEST_ORANI, tohum: int = TOHUM) -> dict[str, list[str]]:
    """Her kanundan aynı oranda test maddesi seçer (katmanlı bölme)."""
    kanuna_gore: dict[str, list[str]] = defaultdict(list)
    for m in maddeler:
        if soru_uretilebilir(m):
            kanuna_gore[m["kanun_no"]].append(m["id"])
    rng = random.Random(tohum)
    egitim, test = [], []
    for kanun_no in sorted(kanuna_gore):
        idler = sorted(kanuna_gore[kanun_no])
        rng.shuffle(idler)
        n_test = max(1, round(len(idler) * test_orani))
        test.extend(idler[:n_test])
        egitim.extend(idler[n_test:])
    return {"egitim": sorted(egitim), "test": sorted(test)}


def main() -> None:
    maddeler = maddeleri_oku()
    bolme = bol(maddeler)
    BOLME.write_text(json.dumps(bolme, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Eğitim: {len(bolme['egitim'])} madde, test: {len(bolme['test'])} madde -> {BOLME.relative_to(KOK)}")


if __name__ == "__main__":
    main()
