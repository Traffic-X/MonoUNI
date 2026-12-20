"""Rope3D vehicle scores at IoU 0.50, using the released similarity metrics."""
from pathlib import Path

import numpy as np
from tqdm import tqdm

from lib.eval_tools import run_eval_distance_v2x_ground_4categories as similarity


def summarize_class(ap3d, matches):
    result = {'AP3D': ap3d, 'matches': len(matches)}
    if not matches:
        # Similarities are undefined without matched boxes.
        result.update(ACS=None, AOS=None, AAS=None, AGS=None, RopeScore=[None] * len(ap3d))
        return result

    acs, aos, aas, *_, ags = similarity.compute_similarity(matches)[1]
    # AP3D is a percentage. The four similarities are fractions shared by
    # the three difficulty columns, so convert their mean to a percentage.
    similarity_pct = 100 * np.mean([acs, aos, aas, ags])
    result.update(ACS=acs, AOS=aos, AAS=aas, AGS=ags,
                  RopeScore=[0.8 * ap + 0.2 * similarity_pct for ap in ap3d])
    return result


def compute_scores(metrics, names, label_dir, det_dir, calib_dir, denorm_dir, ap_mode):
    matches = {cls: [] for cls in metrics}
    for name in tqdm(names, desc='Rope3D similarities'):
        camera = np.asmatrix(similarity.read_kitti_cal(Path(calib_dir) / name))
        plane = similarity.read_kitti_denorm(Path(denorm_dir) / name)
        for cls in metrics:
            _, _, pairs = similarity.calc_relative_error_of_files_Surver_ground(
                Path(det_dir) / name, Path(label_dir) / name, camera, None, plane,
                set_type=[cls], iou_thres=0.5)
            matches[cls].extend(pairs)

    scores = {'n_images': len(names), 'iou': 0.5, 'recall_points': ap_mode,
              'order': ['easy', 'moderate', 'hard']}
    for cls in metrics:
        scores[cls] = summarize_class(metrics[cls]['3d@0.50'], matches[cls])
    return scores
