#!/usr/bin/env python
"""Step 9 -- pooled FDI-numbered COCO sources -> YOLO dataset, plus one source kept out as an external test.

    python scripts/09_prepare_coco_fdi.py --data configs/data/pano_fdi.yaml [--workers 16]

Writes <yolo_root>/{images, labels, dataset.yaml, manifest.jsonl, prepare_report.json} for the pooled
sources (split train / val / test) and the same under the external config's <yolo_root> with every
image in `test`. Near-identical images are grouped: a group never straddles two splits, and a pooled
image that matches an external image is dropped.
"""
import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import _bootstrap  # noqa: F401
from toothid.config import load_data_cfg
from toothid.data.coco_fdi import dhash, group_near_duplicates, load_source, write_record
from toothid.data.split import split_patients
from toothid.data.yolo_format import write_dataset_yaml


def _write(a):
    return write_record(*a)


def records(cfg):
    return [r for s in cfg["sources"] for r in load_source(s["tag"], Path(cfg["raw_root"]) / s["root"], s["annotations"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_data_cfg(args.data)
    ext = load_data_cfg(cfg["external_config"])
    root, xroot = Path(cfg["yolo_root"]), Path(ext["yolo_root"])
    pool_recs, ext_recs = records(cfg), records(ext)
    recs = pool_recs + ext_recs

    with Pool(args.workers) as pool:
        hashes = pool.map(dhash, [r["path"] for r in recs], chunksize=8)
        groups, pairs = group_near_duplicates(hashes, cfg["duplicates"]["max_bits"])
        n_pool = len(pool_recs)
        ext_groups = set(groups[n_pool:])
        kept = [(r, g) for r, g in zip(pool_recs, groups[:n_pool]) if g not in ext_groups]
        split = split_patients([str(g) for _, g in kept], cfg["split"]["ratios"], cfg["split"]["seed"])
        names = list(cfg["split"]["ratios"])
        for base, ss in ((root, names), (xroot, ["test"])):
            for s in ss:
                (base / "images" / s).mkdir(parents=True, exist_ok=True)
                (base / "labels" / s).mkdir(parents=True, exist_ok=True)
        img = cfg["image"]
        manifest = pool.map(_write, [(r, split[str(g)], root, img["max_side"], img["jpeg_quality"]) for r, g in kept], chunksize=8)
        xmanifest = pool.map(_write, [(r, "test", xroot, img["max_side"], img["jpeg_quality"]) for r in ext_recs], chunksize=8)

    for base, man in ((root, manifest), (xroot, xmanifest)):
        (base / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    write_dataset_yaml(root, names)
    write_dataset_yaml(xroot, {"train": "images/test", "val": "images/test", "test": "images/test"})   # test-only

    def pair(i, j, d):
        return dict(a=recs[i]["stem"], a_file=recs[i]["file_name"], b=recs[j]["stem"], b_file=recs[j]["file_name"], bits=d)

    report = dict(
        pooled_candidates=len(pool_recs), pooled_kept=len(kept), dropped_matching_external=len(pool_recs) - len(kept),
        external_images=len(ext_recs), max_bits=cfg["duplicates"]["max_bits"],
        duplicate_pairs_by_sources=dict(Counter(" / ".join(sorted((recs[i]["tag"], recs[j]["tag"]))) for i, j, _ in pairs)),
        splits={s: dict(Counter(m["source"] for m in manifest if m["split"] == s)) for s in names},
        teeth={s: sum(m["n_teeth"] for m in manifest if m["split"] == s) for s in names},
        external=dict(images=dict(Counter(m["source"] for m in xmanifest)), teeth=sum(m["n_teeth"] for m in xmanifest)),
        pairs=[pair(*p) for p in pairs])
    (root / "prepare_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}, indent=1))
    print("dataset yaml:", root / "dataset.yaml", "| external:", xroot / "dataset.yaml")


if __name__ == "__main__":
    main()
