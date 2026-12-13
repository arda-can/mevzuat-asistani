"""mevzuat.gov.tr'den kanun metinlerini indirir.

Kanun metinleri FSEK md. 31 gereği serbestçe çoğaltılabilir. Siteye yük
bindirmemek için istekler arasında bekleme yapılır ve indirilen dosyalar
önbellekte tutulur (tekrar çalıştırınca yeniden indirilmez).

Kullanım:
    python -m src.veri.indir
"""

from __future__ import annotations

import re
import time
import urllib.request
from pathlib import Path

from .kanunlar import KANUNLAR

KOK = Path(__file__).resolve().parents[2]
HAM_DIZIN = KOK / "data" / "raw"
URL = "https://www.mevzuat.gov.tr/anasayfa/MevzuatFihristDetayIframe?MevzuatTur=1&MevzuatNo={no}&MevzuatTertip={tertip}"
USER_AGENT = "mevzuat-asistani/0.1 (egitim amacli arastirma projesi)"
BEKLEME_SN = 2.0


def _getir(url: str) -> str:
    istek = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(istek, timeout=60) as yanit:
        return yanit.read().decode("utf-8", errors="replace")


def indir(no: str, tertipler: tuple[int, ...] = (5, 4, 3)) -> Path:
    """Kanunu indirir; hangi tertipte yayımlandığı bilinmediği için sırayla dener."""
    hedef = HAM_DIZIN / f"{no}.html"
    if hedef.exists() and hedef.stat().st_size > 10_000:
        return hedef
    for tertip in tertipler:
        html = _getir(URL.format(no=no, tertip=tertip))
        time.sleep(BEKLEME_SN)
        if len(re.findall(r"madde\s*\d", re.sub(r"<[^>]+>", " ", html), re.IGNORECASE)) >= 3:
            hedef.parent.mkdir(parents=True, exist_ok=True)
            hedef.write_text(html, encoding="utf-8")
            return hedef
    raise RuntimeError(f"{no} numaralı kanun bulunamadı (tertip {tertipler})")


def main() -> None:
    for kanun in KANUNLAR:
        yol = indir(kanun.no)
        print(f"{kanun.no:>5}  {kanun.kisa_ad:<28} {yol.stat().st_size / 1024:8.0f} KB")


if __name__ == "__main__":
    main()
