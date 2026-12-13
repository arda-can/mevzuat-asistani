from src.veri.ayristir import ayristir, baslik_ayir, duz_metin, temizle
from src.veri.kanunlar import Kanun

KANUN = Kanun("9999", "Deneme Kanunu", "Deneme")


def test_duz_metin_etiketleri_ve_bosluklari_temizler():
    html = "<html><style>p{}</style><p>Madde&nbsp;1 -</p>\n<script>x()</script><b>Bu   Kanun</b></html>"
    assert duz_metin(html) == "Madde 1 - Bu Kanun"


def test_baslik_sonraki_maddeye_gider():
    govde, baslik = baslik_ayir("Bu Kanun herkese uygulanır. Tanımlar ")
    assert govde == "Bu Kanun herkese uygulanır."
    assert baslik == "Tanımlar"


def test_iki_nokta_ile_biten_eski_usul_baslik():
    govde, baslik = baslik_ayir("Tazminat ödenir. Maddi ve manevi tazminat: ")
    assert govde == "Tazminat ödenir."
    assert baslik == "Maddi ve manevi tazminat"


def test_bolum_basligi_ve_numaralandirma():
    _, baslik = baslik_ayir("son hüküm budur. İKİNCİ BÖLÜM Genel Esaslar D. Belirli mal bırakma I. Konusu ")
    assert baslik == "Genel Esaslar D. Belirli mal bırakma I. Konusu"


def test_ayristir_madde_turlerini_tanir():
    metin = (
        "Amaç MADDE 1- (1) Bu Kanunun amacı denemedir. Kapsam Madde 2 – Herkese uygulanır. "
        "Geçiş GEÇİCİ MADDE 1- (1) Eski işlemler sürer. Ek kural Ek Madde 3/A - Yeni hüküm eklendi."
    )
    maddeler = ayristir(KANUN, metin)
    assert [m["id"] for m in maddeler] == ["9999-m1", "9999-m2", "9999-g1", "9999-e3A"]
    assert [m["madde"] for m in maddeler] == ["1", "2", "Geçici 1", "Ek 3/A"]
    assert maddeler[0]["baslik"] == "Amaç"
    assert maddeler[1]["baslik"] == "Kapsam"
    assert maddeler[1]["metin"] == "Herkese uygulanır."


def test_metin_icindeki_kucuk_harfli_atiflar_madde_sayilmaz():
    metin = "MADDE 1- Bu hüküm, 5 inci madde 2 - fıkrasına bakılmaksızın uygulanır. Son MADDE 2- Son."
    assert [m["id"] for m in ayristir(KANUN, metin)] == ["9999-m1", "9999-m2"]


def test_temizle_mulga_ve_tekrarlari_atar():
    ortak = {"kanun_no": "9999", "kanun": "D", "kisa_ad": "D", "baslik": ""}
    maddeler = [
        {**ortak, "id": "9999-m1", "madde": "1", "metin": "Geçerli ve yeterince uzun bir hüküm metni."},
        {**ortak, "id": "9999-m2", "madde": "2", "metin": "(Mülga: 1/1/2020-1/1 md.)"},
        {**ortak, "id": "9999-m1", "madde": "1", "metin": "Tekrar eden madde metni, atılmalı tabii."},
    ]
    assert [m["id"] for m in temizle(maddeler)] == ["9999-m1"]
