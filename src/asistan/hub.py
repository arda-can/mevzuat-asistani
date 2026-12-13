"""Ara çıktıları Hugging Face Hub'da gizli depolarda saklar (Google Drive gerekmez).

Colab'da kullanılır. Önce Colab'ın sol menüsündeki anahtar simgesinden (Gizli anahtarlar)
HF_TOKEN adıyla "Write" yetkili bir Hugging Face erişim anahtarı ekleyip
"Not defteri erişimi"ni açmak gerekir.

İki depo kullanılır (ikisi de gizli oluşturulur):
- <kullanıcı>/mevzuat-asistani-veri   (dataset): soru-cevaplar, vektörler, sonuçlar
- <kullanıcı>/mevzuat-qwen2.5-7b-lora  (model):   LoRA adapter'ı ve eğitim kontrol noktası
"""

from __future__ import annotations

from pathlib import Path

YEREL = Path("/content/cikti")
VERI_DEPOSU = "mevzuat-asistani-veri"
MODEL_DEPOSU = "mevzuat-qwen2.5-7b-lora"


def giris() -> str:
    """Colab gizli anahtarındaki HF_TOKEN ile giriş yapar, kullanıcı adını döndürür."""
    from google.colab import userdata
    from huggingface_hub import login, whoami

    try:
        anahtar = userdata.get("HF_TOKEN")
    except Exception as hata:  # SecretNotFoundError / NotebookAccessError
        raise RuntimeError(
            "HF_TOKEN bulunamadı. Sol menüdeki anahtar simgesinden HF_TOKEN adında, Write yetkili bir "
            "Hugging Face anahtarı ekle ve 'Not defteri erişimi'ni aç."
        ) from hata
    login(token=anahtar, add_to_git_credential=False)
    YEREL.mkdir(parents=True, exist_ok=True)
    return whoami()["name"]


def yukle(yollar: list[str | Path], repo_id: str, repo_type: str = "dataset", mesaj: str = "Çıktı yüklendi") -> None:
    """Dosyaları gizli bir Hub deposunun köküne yükler (depo yoksa oluşturur)."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
    islemler = [CommitOperationAdd(path_in_repo=Path(y).name, path_or_fileobj=str(y)) for y in yollar]
    api.create_commit(repo_id=repo_id, repo_type=repo_type, operations=islemler, commit_message=mesaj)
    print(f"Yüklendi → https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}")


def indir(dosya: str, repo_id: str, repo_type: str = "dataset") -> Path:
    """Hub deposundaki bir dosyayı /content/cikti altına indirir."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=dosya, repo_type=repo_type, local_dir=YEREL))
