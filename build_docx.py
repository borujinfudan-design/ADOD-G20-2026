# -*- coding: utf-8 -*-
"""Regenerate DOCX versions of the EN and CN manuscripts from their .md
sources using pandoc (via pypandoc)."""
from pathlib import Path
import pypandoc

ROOT = Path("/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版")
FIGS = ROOT / "13_正文图表_v2"

PAIRS = [
    (FIGS / "manuscript_english_v2.md",
     FIGS / "Manuscript_ADOD_G20_English.docx"),
    (FIGS / "manuscript_chinese_v2.md",
     FIGS / "Manuscript_ADOD_G20_Chinese.docx"),
]

for src, dst in PAIRS:
    pypandoc.convert_file(
        str(src), 'docx', outputfile=str(dst),
        extra_args=['--standalone', '--from=gfm+tex_math_dollars'])
    print(f"  → {dst.name}  ({dst.stat().st_size/1024:.1f} KB)")

print("done.")
