"""Projede kullanılan kanunlar: günlük hayatta en çok soru sorulan alanlar."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Kanun:
    no: str
    ad: str
    kisa_ad: str


KANUNLAR: tuple[Kanun, ...] = (
    Kanun("6698", "Kişisel Verilerin Korunması Kanunu", "KVKK"),
    Kanun("4857", "İş Kanunu", "İş Kanunu"),
    Kanun("6502", "Tüketicinin Korunması Hakkında Kanun", "Tüketici Kanunu"),
    Kanun("6098", "Türk Borçlar Kanunu", "TBK"),
    Kanun("4721", "Türk Medeni Kanunu", "TMK"),
    Kanun("634", "Kat Mülkiyeti Kanunu", "Kat Mülkiyeti Kanunu"),
    Kanun("5237", "Türk Ceza Kanunu", "TCK"),
    Kanun("2918", "Karayolları Trafik Kanunu", "Trafik Kanunu"),
)

KANUN_SOZLUK = {k.no: k for k in KANUNLAR}
