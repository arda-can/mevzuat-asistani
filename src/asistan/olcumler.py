"""Arama ve cevap kalitesi ölçümleri."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from .istemler import cevap_yok_mu, kaynaklari_cikar


def recall_at_k(sonuclar: Sequence[Sequence[str]], dogrular: Sequence[str], k: int) -> float:
    """Doğru maddenin ilk k sonuç içinde olduğu soruların oranı."""
    if not dogrular:
        return 0.0
    isabet = sum(1 for bulunan, dogru in zip(sonuclar, dogrular, strict=True) if dogru in list(bulunan)[:k])
    return isabet / len(dogrular)


def mrr(sonuclar: Sequence[Sequence[str]], dogrular: Sequence[str], k: int = 10) -> float:
    """Ortalama karşılıklı sıra (Mean Reciprocal Rank), ilk k sonuç üzerinden."""
    if not dogrular:
        return 0.0
    toplam = 0.0
    for bulunan, dogru in zip(sonuclar, dogrular, strict=True):
        liste = list(bulunan)[:k]
        if dogru in liste:
            toplam += 1.0 / (liste.index(dogru) + 1)
    return toplam / len(dogrular)


def kaynak_dogru_mu(cevap: str, kisa_ad: str, madde: str) -> bool:
    return (kisa_ad, madde) in kaynaklari_cikar(cevap)


def cevap_ozeti(cevaplar: Sequence[str], dogru_kaynaklar: Sequence[tuple[str, str] | None]) -> dict[str, float]:
    """Kaynak doğruluğu ve cevap-yok davranışını özetler.

    dogru_kaynaklar[i] None ise o soruda doğru madde bağlamda yoktu ve modelin
    "cevap yok" demesi beklenir.
    """
    cevapli = [(c, k) for c, k in zip(cevaplar, dogru_kaynaklar, strict=True) if k is not None]
    cevapsiz = [c for c, k in zip(cevaplar, dogru_kaynaklar, strict=True) if k is None]
    sonuc = {
        "kaynak_dogrulugu": sum(kaynak_dogru_mu(c, *k) for c, k in cevapli) / len(cevapli) if cevapli else 0.0,
        "kaynak_gosterme_orani": sum(bool(kaynaklari_cikar(c)) for c, _ in cevapli) / len(cevapli) if cevapli else 0.0,
        "gereksiz_red_orani": sum(cevap_yok_mu(c) for c, _ in cevapli) / len(cevapli) if cevapli else 0.0,
    }
    if cevapsiz:
        sonuc["dogru_red_orani"] = sum(cevap_yok_mu(c) for c in cevapsiz) / len(cevapsiz)
    return sonuc


def json_ayikla(metin: str) -> dict | None:
    """Model çıktısındaki ilk JSON nesnesini ayıklar (```json bloklarını da tanır)."""
    metin = re.sub(r"```(?:json)?", "", metin)
    bas, son = metin.find("{"), metin.rfind("}")
    if bas == -1 or son <= bas:
        return None
    try:
        return json.loads(metin[bas : son + 1])
    except json.JSONDecodeError:
        return None
