#!/usr/bin/env python3
"""给候选目录生成一个带勾选框的预览页 preview.html（浏览器打开，勾完点按钮导出 manual_pick.txt）。

用法：python scripts/make_preview.py [--dir data/02_candidates]
手动挑图流程（AUTO_MODE=0）：
  1) 打开 data/02_candidates/preview.html，勾选要保留的图（全不勾 = 全部用）
  2) 点「导出选择」下载 manual_pick.txt
  3) 把文件放到 data/00_pick.txt（一行一个文件名）
  4) 把 config/pipeline.env 的 AUTO_MODE 改回 1，重跑 bash run_pipeline.sh
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

from PIL import Image

from common import D, iter_images, log


def make_preview(directory: Path, title: str = "候选预览") -> Path:
    imgs = iter_images(directory)
    cards = []
    for p in imgs:
        try:
            w, h = Image.open(p).size
        except Exception:  # noqa: BLE001
            w = h = 0
        name = html.escape(p.name)
        cards.append(
            f'<label class="card"><input type="checkbox" value="{name}">'
            f'<img loading="lazy" src="{name}"><span>{name} · {w}×{h}</span></label>'
        )
    page = f"""<!doctype html>
<meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:16px}}
.toolbar{{position:sticky;top:0;background:#111;padding:8px 0;z-index:9;border-bottom:1px solid #333}}
.toolbar button{{font-size:15px;padding:6px 14px;margin-right:10px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px;margin-top:12px}}
.card{{display:flex;flex-direction:column;background:#1c1c1c;border-radius:8px;padding:6px;position:relative}}
.card input{{position:absolute;top:10px;left:10px;width:22px;height:22px;z-index:2}}
.card img{{width:100%;height:260px;object-fit:contain;background:#000;border-radius:4px}}
.card span{{font-size:11px;word-break:break-all;margin-top:4px;color:#bbb}}
</style>
<div class="toolbar">
  <b>{html.escape(title)}</b> · 共 {len(imgs)} 张 · 勾选要保留的图（全不勾 = 全部使用）
  <button onclick="exportSel()">导出选择 manual_pick.txt</button>
  <span id="cnt"></span>
</div>
<div class="grid">
{''.join(cards)}
</div>
<script>
const boxes=[...document.querySelectorAll('input[type=checkbox]')];
const cnt=document.getElementById('cnt');
const upd=()=>cnt.textContent='已选 '+boxes.filter(b=>b.checked).length;
boxes.forEach(b=>b.addEventListener('change',upd)); upd();
function exportSel(){{
  const names=boxes.filter(b=>b.checked).map(b=>b.value);
  const blob=new Blob([names.join('\\n')+'\\n'],{{type:'text/plain'}});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob);
  a.download='manual_pick.txt'; a.click();
}}
</script>
"""
    out = directory / "preview.html"
    out.write_text(page, encoding="utf-8")
    log("preview", f"{out} （{len(imgs)} 张）")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(D("02_candidates")))
    args = ap.parse_args()
    make_preview(Path(args.dir))