#!/usr/bin/env python3
"""Auto-label raw Pi Camera frames, build an 80/20 YOLO dataset, and generate a visual review gallery.

Defaults to '--mode blue_hsv' tuned for bright blue crumpled painter's tape balls on beige tile,
filtering out darker distant objects (like background bowls) and ceiling reflections.
Also supports '--mode yolo_world' if you later add non-blue trash props.

Usage:
  python tools/autolabel_and_split.py
  open data/review.html
"""

from __future__ import annotations

import argparse
import html
import random
import shutil
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def detect_blue_balls_hsv(
    bgr: np.ndarray,
    is_grab_view: bool = False,
) -> List[Tuple[int, int, int, int]]:
    """Detect cobalt-blue painter's tape balls via hysteresis (bright core + shaded underside).

    Using a strict bright-blue seed mask (excludes dark navy bowls / shadows) grown into a
    looser connected-blue mask captures the shaded bottom edge of close-up balls accurately
    for floor-contact y2_norm calibration while keeping near-zero false positives.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Strict seed mask: vivid cobalt blue cores (catches far & near balls, rejects dark bowl)
    seed_mask = cv2.inRange(hsv, np.array([100, 95, 95], dtype=np.uint8), np.array([134, 255, 255], dtype=np.uint8))
    # Full ball mask: includes shaded underside of close balls attached to a bright seed
    full_mask = cv2.inRange(hsv, np.array([98, 65, 35], dtype=np.uint8), np.array([136, 255, 255], dtype=np.uint8))

    # Ignore upper horizon/cabinet/ceiling area in patrol view (floor sits below ~y=0.45)
    y_cutoff = int(h * (0.04 if is_grab_view else 0.45))
    seed_mask[:y_cutoff, :] = 0
    full_mask[:y_cutoff, :] = 0

    # Clean tiny speckle noise on seeds, bridge slight motion blur on full mask
    seed_mask = cv2.morphologyEx(seed_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    # Keep only full_mask connected components that contain enough bright cobalt seed pixels
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(full_mask, connectivity=8)
    min_seed_px = 180 if is_grab_view else 40
    min_area = 300 if is_grab_view else 55
    max_area = int(h * w * 0.45)

    boxes: List[Tuple[int, int, int, int]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        comp = labels[y : y + bh, x : x + bw] == lbl
        seed_roi = seed_mask[y : y + bh, x : x + bw] > 0
        seed_count = int(np.count_nonzero(comp & seed_roi))
        if seed_count < min_seed_px:
            continue

        aspect = bw / max(1, bh)
        if aspect < 0.25 or aspect > 3.0:
            continue

        # Reject dim background blobs (e.g. dark blue bowl) by checking 75th-percentile V of seed pixels
        v_roi = hsv[y : y + bh, x : x + bw, 2]
        seed_v = v_roi[comp & seed_roi]
        if len(seed_v) == 0 or float(np.percentile(seed_v, 75)) < 115.0:
            continue

        pad_x = max(2, int(round(bw * 0.06)))
        pad_y = max(2, int(round(bh * 0.06)))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)
        boxes.append((x1, y1, x2, y2))

    boxes = _merge_close_boxes(boxes, pad=6)
    return boxes


def _merge_close_boxes(
    boxes: List[Tuple[int, int, int, int]],
    pad: int = 6,
) -> List[Tuple[int, int, int, int]]:
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        out: List[Tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            x1, y1, x2, y2 = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx1, by1, bx2, by2 = merged[j]
                if not (x2 + pad < bx1 or bx2 + pad < x1 or y2 + pad < by1 or by2 + pad < y1):
                    x1, y1 = min(x1, bx1), min(y1, by1)
                    x2, y2 = max(x2, bx2), max(y2, by2)
                    used[j] = True
                    changed = True
            out.append((x1, y1, x2, y2))
        merged = out
    return merged


def detect_yolo_world(
    bgr: np.ndarray,
    model,
    conf: float = 0.25,
) -> List[Tuple[int, int, int, int]]:
    res = model.predict(bgr, conf=conf, verbose=False)[0]
    boxes: List[Tuple[int, int, int, int]] = []
    if res.boxes is None:
        return boxes
    for xyxy in res.boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
        boxes.append((x1, y1, x2, y2))
    return boxes


def to_yolo_lines(boxes: List[Tuple[int, int, int, int]], w: int, h: int) -> List[str]:
    lines = []
    for x1, y1, x2, y2 in boxes:
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def draw_preview(bgr: np.ndarray, boxes: List[Tuple[int, int, int, int]], tag: str) -> np.ndarray:
    vis = bgr.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(
        vis,
        f"{tag} | boxes={len(boxes)}",
        (6, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0) if boxes else (0, 200, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


def estimate_arena_hsv(bg_images: List[Path]) -> None:
    """Measure real OV5647 HSV distributions for green painter's tape & red drop-off backplate."""
    green_pixels = []
    red_pixels = []
    for p in bg_images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w = img.shape[:2]

        # Sample candidate green tape pixels in lower 65% of frame
        floor_hsv = hsv[int(h * 0.35) :, :]
        g_mask = cv2.inRange(floor_hsv, np.array([45, 35, 65]), np.array([98, 255, 255]))
        if np.count_nonzero(g_mask) > 200:
            green_pixels.append(floor_hsv[g_mask > 0])

        # Sample vivid red backplate pixels
        r_mask1 = cv2.inRange(hsv, np.array([0, 120, 80]), np.array([12, 255, 255]))
        r_mask2 = cv2.inRange(hsv, np.array([168, 120, 80]), np.array([180, 255, 255]))
        r_mask = cv2.bitwise_or(r_mask1, r_mask2)
        if np.count_nonzero(r_mask) > 300:
            red_pixels.append(hsv[r_mask > 0])

    print("\n=== Measured OV5647 Arena HSV Stats (from background/ frames) ===")
    if green_pixels:
        gp = np.vstack(green_pixels)
        lo = np.percentile(gp, 5, axis=0).astype(int)
        hi = np.percentile(gp, 95, axis=0).astype(int)
        print(f"  Green tape 5th-95th pct HSV: lower={lo.tolist()}  upper={hi.tolist()}  (from {len(green_pixels)} frames)")
    else:
        print("  Green tape: not enough pixels detected in background/")

    if red_pixels:
        rp = np.vstack(red_pixels)
        lo_h = rp[rp[:, 0] < 90]
        hi_h = rp[rp[:, 0] >= 90]
        if len(lo_h):
            print(f"  Red box (low H)  5th-95th: lower={np.percentile(lo_h, 5, axis=0).astype(int).tolist()}  upper={np.percentile(lo_h, 95, axis=0).astype(int).tolist()}")
        if len(hi_h):
            print(f"  Red box (high H) 5th-95th: lower={np.percentile(hi_h, 5, axis=0).astype(int).tolist()}  upper={np.percentile(hi_h, 95, axis=0).astype(int).tolist()}")
    else:
        print("  Red box: not enough pixels detected in background/")


def write_review_html(
    out_html: Path,
    sections: List[Tuple[str, List[Tuple[str, Path, int]]]],
) -> None:
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>RaspTank Auto-Label Review</title>",
        "<style>",
        "body{font-family:-apple-system,sans-serif;background:#111;color:#eee;margin:20px;}",
        "h2{margin-top:28px;border-bottom:1px solid #333;padding-bottom:6px;}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px;}",
        ".card{background:#1c1c1c;padding:6px;border-radius:6px;font-size:12px;}",
        ".card img{width:100%;height:auto;border-radius:4px;display:block;}",
        ".meta{margin-top:4px;color:#aaa;word-break:break-all;}",
        "</style></head><body>",
        "<h1>RaspTank Auto-Label Visual Review</h1>",
        "<p>Skim the green boxes below. If any image has a bad box, delete that image from <code>data/raw/</code> (or adjust thresholds) and re-run <code>autolabel_and_split.py</code>.</p>",
    ]
    for title, items in sections:
        parts.append(f"<h2>{html.escape(title)} ({len(items)})</h2><div class='grid'>")
        for label, rel_path, n_boxes in items:
            parts.append(
                f"<div class='card'><img loading='lazy' src='{html.escape(str(rel_path))}'>"
                f"<div class='meta'>{html.escape(label)} ({n_boxes} boxes)</div></div>"
            )
        parts.append("</div>")
    parts.append("</body></html>")
    out_html.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-label Pi-Cam frames and create 80/20 YOLO dataset")
    parser.add_argument("--raw-dir", type=str, default=str(ROOT / "data" / "raw"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "data" / "dataset"))
    parser.add_argument("--mode", choices=["blue_hsv", "yolo_world"], default="blue_hsv")
    parser.add_argument("--prompts", nargs="+", default=["blue ball", "crumpled blue tape", "trash"])
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    preview_dir = ROOT / "data" / "preview"

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data folder not found: {raw_dir}")

    # Clean output & preview dirs for a fresh deterministic split
    if out_dir.exists():
        shutil.rmtree(out_dir)
    if preview_dir.exists():
        shutil.rmtree(preview_dir)

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    yw_model = None
    if args.mode == "yolo_world":
        from ultralytics import YOLOWorld

        yw_model = YOLOWorld("yolov8l-worldv2.pt")
        yw_model.set_classes(args.prompts)

    rng = random.Random(args.seed)
    labeled_records = []  # (group_name, img_path, boxes, yolo_lines)
    missed_preview = []
    labeled_preview = []
    bg_preview = []
    bg_paths: List[Path] = []

    for sub in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        imgs = sorted(p for p in sub.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not imgs:
            continue
        group = sub.name
        is_bg = group.lower().startswith("back") or group.lower().startswith("neg")
        is_grab = "grab" in group.lower()

        if is_bg:
            bg_paths.extend(imgs)

        group_labeled = []
        group_missed = 0
        total_boxes = 0

        for p in imgs:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]

            if is_bg:
                boxes = []
                lines = []
                prev_path = preview_dir / f"bg_{p.name}"
                cv2.imwrite(str(prev_path), draw_preview(bgr, boxes, f"{group}/{p.name}"))
                bg_preview.append((f"{group}/{p.name}", Path("preview") / prev_path.name, 0))
                group_labeled.append((group, p, boxes, lines))
                continue

            if args.mode == "blue_hsv":
                boxes = detect_blue_balls_hsv(bgr, is_grab_view=is_grab)
            else:
                boxes = detect_yolo_world(bgr, yw_model)

            if not boxes:
                group_missed += 1
                prev_path = preview_dir / f"missed_{p.name}"
                cv2.imwrite(str(prev_path), draw_preview(bgr, [], f"MISSED {group}/{p.name}"))
                missed_preview.append((f"{group}/{p.name}", Path("preview") / prev_path.name, 0))
                continue

            total_boxes += len(boxes)
            lines = to_yolo_lines(boxes, w, h)
            prev_path = preview_dir / f"{group}_{p.name}"
            cv2.imwrite(str(prev_path), draw_preview(bgr, boxes, f"{group}/{p.name}"))
            labeled_preview.append((f"{group}/{p.name}", Path("preview") / prev_path.name, len(boxes)))
            group_labeled.append((group, p, boxes, lines))

        print(f"[{group}] total={len(imgs)}  kept={len(group_labeled)}  missed={group_missed}  boxes={total_boxes}")

        # Stratified split per subfolder so train and val have identical ratios of patrol/grab/background
        rng.shuffle(group_labeled)
        n_val = max(1, int(round(len(group_labeled) * args.val_ratio))) if len(group_labeled) > 1 else 0
        for idx, rec in enumerate(group_labeled):
            split = "val" if idx < n_val else "train"
            labeled_records.append((split, *rec))

    # Write dataset files
    counts = {"train": 0, "val": 0}
    for split, group, img_path, boxes, lines in labeled_records:
        dst_img = out_dir / "images" / split / img_path.name
        dst_lbl = out_dir / "labels" / split / f"{img_path.stem}.txt"
        shutil.copy2(img_path, dst_img)
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[split] += 1

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "trash"},
    }
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    review_html = ROOT / "data" / "review.html"
    write_review_html(
        review_html,
        [
            ("Missed Trash Frames (excluded — inspect!)", missed_preview),
            ("Auto-Labeled Trash Frames", labeled_preview),
            ("Background / Hard Negatives (0 boxes)", bg_preview),
        ],
    )

    if bg_paths:
        estimate_arena_hsv(bg_paths)

    print(f"\nDataset written to {out_dir}")
    print(f"  Train: {counts['train']} images | Val: {counts['val']} images")
    print(f"  YAML:  {yaml_path}")
    print(f"  Visual review gallery: {review_html}")


if __name__ == "__main__":
    main()
