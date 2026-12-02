"""Sources that already carry a full FDI number per box, stored as COCO with `category_id` = FDI code.

Used for the panoramic sets: several sources are pooled, near-identical images are grouped so that
they cannot straddle two splits, and one source can be kept out entirely as an external test.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from ..fdi import CODE2IDX
from .typed_union import box_label_line

Image.MAX_IMAGE_PIXELS = None
HASH_SIDE = 16                                  # difference hash of HASH_SIDE x HASH_SIDE bits


def load_source(tag: str, root: str | Path, annotations: str) -> list[dict]:
    """-> one record per image that has at least one tooth: {tag, stem, path, codes, boxes (xyxy)}."""
    root = Path(root)
    coco = json.load(open(root / annotations))
    per = {}
    for a in coco["annotations"]:
        if a["category_id"] in CODE2IDX:
            x, y, w, h = a["bbox"]
            per.setdefault(a["image_id"], []).append((a["category_id"], [x, y, x + w, y + h]))
    return [dict(tag=tag, stem=f"pano_{tag}_{im['id']:05d}", path=str(root / im["file_name"]), file_name=im["file_name"],
                 codes=[c for c, _ in per[im["id"]]], boxes=[b for _, b in per[im["id"]]])
            for im in coco["images"] if im["id"] in per]


def dhash(path: str) -> int:
    """Difference hash on the grey image; near-identical pictures differ in a few bits only."""
    im = Image.open(path).convert("L").resize((HASH_SIDE + 1, HASH_SIDE), Image.LANCZOS)
    px, bits = list(im.getdata()), 0
    for r in range(HASH_SIDE):
        for c in range(HASH_SIDE):
            bits = (bits << 1) | (px[r * (HASH_SIDE + 1) + c] > px[r * (HASH_SIDE + 1) + c + 1])
    return bits


def group_near_duplicates(hashes: list[int], max_bits: int) -> tuple[list[int], list[tuple[int, int, int]]]:
    """-> (group id per image, [(i, j, differing bits)] for every pair within `max_bits`)."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            d = bin(hashes[i] ^ hashes[j]).count("1")
            if d <= max_bits:
                pairs.append((i, j, d))
                parent[find(j)] = find(i)
    return [find(i) for i in range(len(hashes))], pairs


def write_record(rec: dict, split: str, root: str | Path, max_side: int, jpeg_quality: int) -> dict:
    root = Path(root)
    im = Image.open(rec["path"]).convert("RGB")
    w0, h0 = im.size
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    im.save(root / "images" / split / f"{rec['stem']}.jpg", quality=jpeg_quality)
    (root / "labels" / split / f"{rec['stem']}.txt").write_text(
        "\n".join(box_label_line(CODE2IDX[c], b, w0, h0) for c, b in zip(rec["codes"], rec["boxes"])) + "\n")
    return dict(stem=rec["stem"], source=rec["tag"], file_name=rec["file_name"], split=split,
                orig_size=[w0, h0], size=list(im.size), n_teeth=len(rec["codes"]))
