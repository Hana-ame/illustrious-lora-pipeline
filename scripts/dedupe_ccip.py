#!/usr/bin/env python3
"""STEP 1b：去重 + 单人/半身过滤 + CCIP 相似度排序

输入：data/01_panels/（切好的图）+ data/00_ref/（可选：1–5 张角色参考图）
输出：data/02_candidates/（保留下来的候选图）+ _report.csv + preview.html

规则（阈值都在 config/pipeline.env）：
  - dhash 汉明距离 ≤ DEDUP_HAMMING → 重复，剔除
  - imgutils detect_heads 数头 > MAX_HEADS → 多人，剔除（库缺失/加载失败时跳过这项）
  - 有参考图 且 CCIP 距离 > CCIP_KEEP_MAX → 不像这个角色，剔除
  - 另记 彩/黑白 判定（饱和度占比），供后面分目录和配比用
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

from PIL import Image

from common import D, ENV, dhash, hamming, is_color_image, iter_images, log, open_rgb
from make_preview import make_preview

_head_fn = None
_head_err = None


def count_heads(p: Path):
    """返回检测到的头数；库不可用/失败返回 None（跳过该过滤）。"""
    global _head_fn, _head_err
    if _head_fn is None and _head_err is None:
        try:
            from imgutils.detect import detect_heads  # type: ignore

            _head_fn = detect_heads
        except Exception as e:  # noqa: BLE001
            _head_err = repr(e)
            _head_fn = False
    if not _head_fn:
        return None
    try:
        res = _head_fn(str(p))
        return len(res)
    except Exception as e:  # noqa: BLE001
        _head_err = repr(e)
        return None


_ccip_fn = None


def ccip_difference(a: Path, b: Path):
    """imgutils CCIP 差异（越小越像）；库缺失/失败返回 None。"""
    global _ccip_fn
    if _ccip_fn is None:
        try:
            from imgutils.metrics import ccip_difference as fn  # type: ignore

            _ccip_fn = fn
        except Exception as e:  # noqa: BLE001
            log("ccip", f"imgutils.metrics.ccip_difference 不可用，跳过 CCIP 过滤：{e!r}")
            _ccip_fn = False
    if not _ccip_fn:
        return None
    try:
        return float(_ccip_fn(str(a), str(b)))
    except Exception as e:  # noqa: BLE001
        log("ccip", f"CCIP 计算失败 {a.name}: {e!r}")
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(D("01_panels")))
    ap.add_argument("--ref", default=str(D("00_ref")))
    ap.add_argument("--output", default=str(D("02_candidates")))
    args = ap.parse_args()

    src, ref_dir, out = Path(args.input), Path(args.ref), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    files = iter_images(src)
    refs = iter_images(ref_dir)
    log("dedupe", f"输入 {len(files)} 张；参考图 {len(refs)} 张")
    if not files:
        log("dedupe", "01_panels 为空，先跑 split_panels.py")
        return 1

    use_ccip = bool(refs) and ENV.get("CCIP_ENABLE", "1") == "1"
    if ENV.get("CCIP_ENABLE", "1") == "1" and not refs:
        log("dedupe", "⚠ data/00_ref 为空 → CCIP 过滤未启用（只剩 dhash + 头数过滤）；"
                      "强烈建议放 3–10 张同角色参考图，异角色面板才不会混进来")
    elif ENV.get("CCIP_ENABLE", "1") != "1":
        log("dedupe", "CCIP_ENABLE != 1 → 跳过 CCIP 过滤（只剩 dhash + 头数过滤）")
    max_heads = int(ENV.get("MAX_HEADS", "1"))
    dedup_h = int(ENV.get("DEDUP_HAMMING", "5"))
    keep_max = float(ENV.get("CCIP_KEEP_MAX", "0.32"))

    kept_hashes: list[tuple[str, int]] = []
    rows = []
    n_keep = 0
    heads_missing = 0
    for p in files:
        reason = ""
        try:
            img = open_rgb(p)
            hsh = dhash(img)
            col, sat = is_color_image(img)
            w, h = img.size
        except Exception as e:  # noqa: BLE001
            rows.append([p.name, 0, f"open_error:{e!r}", 0, 0, "", "", "", ""])
            continue

        # 1) dhash 去重
        near = [n for (n, hh) in kept_hashes if hamming(hsh, hh) <= dedup_h]
        if near:
            reason = f"dup_of:{near[0]}"
        # 2) 头数
        heads = "" if reason else count_heads(p)
        if not reason and heads is None:
            heads_missing += 1
        if not reason and heads is not None and heads > max_heads:
            reason = f"multi_head:{heads}"
        # 3) CCIP
        cc = ""
        if not reason and use_ccip:
            ds = [d for d in (ccip_difference(p, r) for r in refs) if d is not None]
            if ds:
                cc = f"{min(ds):.4f}"
                if min(ds) > keep_max:
                    reason = f"far_from_ref:{min(ds):.3f}"

        keep = 1 if not reason else 0
        if keep:
            kept_hashes.append((p.name, hsh))
            dst = out / p.name
            if not dst.exists():
                shutil.copy2(p, dst)
            n_keep += 1
        rows.append([p.name, keep, reason, w, h, "color" if col else "manga", f"{sat:.3f}", heads, cc])

    with open(out / "_report.csv", "w", newline="", encoding="utf-8") as fp:
        wtr = csv.writer(fp)
        wtr.writerow(["file", "keep", "reason", "w", "h", "kind", "sat_ratio", "heads", "ccip_to_ref"])
        wtr.writerows(rows)

    make_preview(out, "02_candidates 候选（勾完导出 manual_pick.txt → 存成 data/00_pick.txt）")
    n_col = sum(1 for r in rows if r[1] and r[5] == "color")
    n_bw = sum(1 for r in rows if r[1] and r[5] == "manga")
    log("dedupe", f"保留 {n_keep}（彩 {n_col} / 黑白 {n_bw}），剔除 {len(files) - n_keep}；报告 {out / '_report.csv'}")
    if heads_missing:
        log("dedupe", f"注意：{heads_missing} 张的 detect_heads 没跑成（{_head_err!r}）→ 头数过滤已跳过")
    if use_ccip and _ccip_fn is False:
        log("dedupe", "CCIP 未生效（库不可用），只做了去重")
    if n_keep == 0:
        log("dedupe", "全被剔了！检查阈值（可把 MAX_HEADS 调大 / CCIP_KEEP_MAX 调大 / DEDUP_HAMMING 调小）")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())