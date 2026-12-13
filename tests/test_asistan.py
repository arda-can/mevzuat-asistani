import pytest

from src.asistan.bolme import bol, soru_uretilebilir
from src.asistan.istemler import (
    CEVAP_YOK,
    baglam_metni,
    cevap_yok_mu,
    kaynak_etiketi,
    kaynaklari_cikar,
    mesajlar,
    soru_uretim_mesajlari,
)
from src.asistan.olcumler import cevap_ozeti, json_ayikla, mrr, recall_at_k


def madde(no, kanun_no="4857", baslik="Başlık", metin="Bu madde yeterince uzun bir deneme metnidir; " * 3):
    return {
        "id": f"{kanun_no}-m{no}",
        "kanun_no": kanun_no,
        "kanun": "İş Kanunu",
        "kisa_ad": "İş Kanunu",
        "madde": str(no),
        "baslik": baslik,
        "metin": metin,
    }


# ---- bölme --------------------------------------------------------------


def test_bolme_madde_duzeyinde_ve_kesisimsiz():
    maddeler = [madde(i) for i in range(100)] + [madde(i, kanun_no="6698") for i in range(20)]
    b = bol(maddeler, test_orani=0.2, tohum=1)
    assert not set(b["egitim"]) & set(b["test"])
    assert len(b["egitim"]) + len(b["test"]) == 120
    assert sum(i.startswith("6698") for i in b["test"]) == 4  # katmanlı: her kanundan %20


def test_bolme_tekrarlanabilir():
    maddeler = [madde(i) for i in range(50)]
    assert bol(maddeler, tohum=3) == bol(maddeler, tohum=3)


def test_usul_maddelerinden_soru_uretilmez():
    assert not soru_uretilebilir(madde(1, baslik="Yürürlük"))
    assert not soru_uretilebilir(madde(1, metin="Kısa."))
    assert soru_uretilebilir(madde(1))


# ---- istemler ----------------------------------------------------------


def test_kaynak_etiketi_geri_okunabilir():
    m = madde(69)
    cevap = f"Gece çalışması 7,5 saati geçemez. {kaynak_etiketi(m)}"
    assert kaynaklari_cikar(cevap) == {("İş Kanunu", "69")}


def test_birden_fazla_ve_ozel_madde_numarali_kaynak():
    cevap = "… [Kaynak: TBK md. 299] ve [Kaynak: KVKK md. Geçici 1]"
    assert kaynaklari_cikar(cevap) == {("TBK", "299"), ("KVKK", "Geçici 1")}


def test_cevap_yok_tanima():
    assert cevap_yok_mu(CEVAP_YOK)
    assert cevap_yok_mu("verilen kanun maddelerinde bu sorunun cevabı bulunmuyor")
    assert not cevap_yok_mu("Cevap şudur. [Kaynak: TBK md. 1]")


def test_mesajlar_baglami_icerir_ve_uzun_metni_kirpar():
    uzun = madde(1, metin="a" * 5000)
    metin = baglam_metni([uzun, madde(2)], maks_karakter=100)
    assert "### İş Kanunu md. 1 – Başlık" in metin
    assert "[…]" in metin and len(metin) < 600
    m = mesajlar("Soru?", [madde(2)])
    assert m[0]["role"] == "system" and m[1]["content"].endswith("Soru: Soru?")


def test_soru_uretim_isteminde_etiket_var():
    icerik = soru_uretim_mesajlari(madde(17))[1]["content"]
    assert "[Kaynak: İş Kanunu md. 17]" in icerik
    assert '"sorular"' in icerik


# ---- ölçümler ----------------------------------------------------------


def test_recall_ve_mrr():
    sonuclar = [["a", "b", "c"], ["x", "y", "z"], ["q", "w", "e"]]
    dogrular = ["a", "y", "yok"]
    assert recall_at_k(sonuclar, dogrular, 1) == pytest.approx(1 / 3)
    assert recall_at_k(sonuclar, dogrular, 2) == pytest.approx(2 / 3)
    assert mrr(sonuclar, dogrular) == pytest.approx((1 + 0.5 + 0) / 3)


def test_cevap_ozeti():
    cevaplar = [
        "Doğru. [Kaynak: TBK md. 1]",
        "Yanlış madde. [Kaynak: TBK md. 2]",
        CEVAP_YOK,  # gereksiz red
        CEVAP_YOK,  # doğru red
    ]
    beklenen = [("TBK", "1"), ("TBK", "1"), ("TBK", "1"), None]
    ozet = cevap_ozeti(cevaplar, beklenen)
    assert ozet["kaynak_dogrulugu"] == pytest.approx(1 / 3)
    assert ozet["kaynak_gosterme_orani"] == pytest.approx(2 / 3)
    assert ozet["gereksiz_red_orani"] == pytest.approx(1 / 3)
    assert ozet["dogru_red_orani"] == 1.0


def test_json_ayikla():
    assert json_ayikla('Tabii:\n```json\n{"puan": 4, "gerekce": "iyi"}\n```') == {"puan": 4, "gerekce": "iyi"}
    assert json_ayikla("json yok") is None
    assert json_ayikla("{bozuk json") is None
