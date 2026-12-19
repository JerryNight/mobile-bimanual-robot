#!/usr/bin/env python3
"""把 tools/sim_dataset_generator.py 生成的源数据集导出成 Ultralytics YOLO-seg 格式。

  datasets/head_rgbd_seg_v0.1/samples/sample_0001/{rgb.png, depth.npy, labels.json, masks/}
      ->  datasets/head_rgbd_seg_v0.1/exports/yolo_seg/
              images/{train,val,test}/sample_0001.png
              labels/{train,val,test}/sample_0001.txt     (class x1 y1 ... xn yn，归一化 0~1)
              dataset.yaml

用法：
  python3 tools/export_yolo_seg.py --dataset datasets/head_rgbd_seg_v0.1
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ['red_cube', 'blue_cube', 'green_cylinder', 'can']
EPSILON_RATIO = 0.002
MIN_POLYGON_IOU = 0.90


def polygon_from_mask(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    largest = max(contours, key=cv2.contourArea)
    total = sum(cv2.contourArea(c) for c in contours)
    if total <= 0 or cv2.contourArea(largest) / total < 0.98:
        return None, 0.0
    perimeter = cv2.arcLength(largest, True)
    polygon = cv2.approxPolyDP(largest, max(0.75, perimeter * EPSILON_RATIO), True)
    polygon = polygon.reshape(-1, 2)
    if len(polygon) < 3:
        return None, 0.0
    raster = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillPoly(raster, [polygon.astype(np.int32)], 1)
    inter = int(np.count_nonzero((mask > 0) & (raster > 0)))
    union = int(np.count_nonzero((mask > 0) | (raster > 0)))
    return polygon, (inter / union if union else 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='datasets/head_rgbd_seg_v0.1')
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        dataset = (ROOT / dataset).resolve()
    samples_dir = dataset / 'samples'
    export_root = dataset / 'exports' / 'yolo_seg'

    if export_root.exists():
        shutil.rmtree(export_root)
    for split in ('train', 'val', 'test'):
        (export_root / 'images' / split).mkdir(parents=True, exist_ok=True)
        (export_root / 'labels' / split).mkdir(parents=True, exist_ok=True)

    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))
    split_of = {item['sample_id']: item['split'] for item in manifest['items']}

    counts = {'train': 0, 'val': 0, 'test': 0}
    instances = 0
    skipped = 0
    ious = []

    for sample_dir in sorted(samples_dir.glob('sample_*')):
        sample_id = sample_dir.name
        split = split_of.get(sample_id)
        if split is None:
            continue
        labels = json.loads((sample_dir / 'labels.json').read_text(encoding='utf-8'))['labels']
        lines = []
        for inst, lab in enumerate(labels):
            mask_path = sample_dir / 'masks' / ('instance_%04d.png' % inst)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                skipped += 1
                continue
            polygon, iou = polygon_from_mask(mask)
            if polygon is None or iou < MIN_POLYGON_IOU:
                skipped += 1
                continue
            h, w = mask.shape
            normalized = polygon / np.array([w, h], dtype=np.float64)
            coords = ' '.join('%.6f %.6f' % (x, y) for x, y in normalized)
            lines.append('%d %s' % (lab['class_id'], coords))
            ious.append(iou)
            instances += 1

        image_src = sample_dir / 'rgb.png'
        image_dst = export_root / 'images' / split / (sample_id + '.png')
        shutil.copyfile(image_src, image_dst)
        (export_root / 'labels' / split / (sample_id + '.txt')).write_text(
            '\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
        counts[split] += 1

    yaml_path = export_root / 'dataset.yaml'
    yaml.safe_dump({
        'path': str(export_root),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {i: name for i, name in enumerate(CLASSES)},
    }, open(yaml_path, 'w'), allow_unicode=True, sort_keys=False)

    report = dict(samples=counts, instances=instances, skipped=skipped,
                  polygon_iou=dict(min=round(min(ious), 4), max=round(max(ious), 4),
                                   mean=round(float(np.mean(ious)), 4)) if ious else None)
    (export_root / 'export_report.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('dataset.yaml ->', yaml_path)


if __name__ == '__main__':
    main()