#!/usr/bin/env python
# -*- coding: utf-8 -*-


""" 
File: roi_filter.py
author: shumao, liyingying
"""
from pathlib import Path

from PIL import Image


def filter(txt_path, output_dir, calib_dir, files=None):
    txt_path, output_dir = Path(txt_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if files is None:
        files = [p.name for p in txt_path.glob('*.txt')]

    mask_dir = Path(__file__).parent / 'mask'
    masks = {}
    for name in files:
        with (Path(calib_dir) / name).open() as calibration:
            focal_length = calibration.readline().split()[1]
        if focal_length not in masks:
            path = next(mask_dir.glob(focal_length + '*.jpg'), None)
            if path is None:
                raise FileNotFoundError(f'No ROI mask for {name} (focal length {focal_length})')
            with Image.open(path) as image:
                masks[focal_length] = image.copy()
        mask = masks[focal_length]

        with (txt_path / name).open() as source, (output_dir / name).open('w') as target:
            for line in source:
                if not line.strip():
                    continue
                xmin, ymin, xmax, ymax = map(float, line.split()[4:8])
                x, y = int((xmin + xmax) / 2), int((ymin + ymax) / 2)
                if x >= mask.width or y >= mask.height or y < 200:
                    continue
                if mask.getpixel((x, y)) == (255, 255, 255):
                    target.write(line)
