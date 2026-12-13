"""notebooks/kaynak/*.py dosyalarını (# %% hücreli) Colab not defterlerine çevirir.

Not defterleri git'te düz Python olarak tutulur; böylece değişiklikler okunabilir.
Kullanım:
    python araclar/notebook_derle.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
KAYNAK = KOK / "notebooks" / "kaynak"
HEDEF = KOK / "notebooks"
HUCRE_RE = re.compile(r"^# %%(?P<md> \[markdown\])?[^\n]*$", re.MULTILINE)


def hucrelere_bol(metin: str) -> list[dict]:
    hucreler = []
    baslangiclar = list(HUCRE_RE.finditer(metin))
    for i, m in enumerate(baslangiclar):
        son = baslangiclar[i + 1].start() if i + 1 < len(baslangiclar) else len(metin)
        govde = metin[m.end():son].strip("\n")
        if m.group("md"):
            satirlar = [re.sub(r"^# ?", "", s) for s in govde.splitlines()]
            hucreler.append({"cell_type": "markdown", "metadata": {}, "source": _satirla("\n".join(satirlar))})
        elif govde.strip():
            hucreler.append(
                {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": _satirla(govde)}
            )
    return hucreler


def _satirla(metin: str) -> list[str]:
    satirlar = metin.split("\n")
    return [s + "\n" for s in satirlar[:-1]] + [satirlar[-1]]


def derle(kaynak: Path) -> dict:
    return {
        "cells": hucrelere_bol(kaynak.read_text(encoding="utf-8")),
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "machine_shape": "hm", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> None:
    for kaynak in sorted(KAYNAK.glob("*.py")):
        hedef = HEDEF / f"{kaynak.stem}.ipynb"
        not_defteri = derle(kaynak)
        hedef.write_text(json.dumps(not_defteri, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{hedef.relative_to(KOK)}: {len(not_defteri['cells'])} hücre")


if __name__ == "__main__":
    main()
