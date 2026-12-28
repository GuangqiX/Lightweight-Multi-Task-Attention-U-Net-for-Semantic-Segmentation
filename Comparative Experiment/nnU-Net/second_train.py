import os
import re
import json
import time
import random
import sys
import glob
import numpy as np
import pandas as pd
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
from typing import List, Dict

try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None


# ============================================================
# FLOPs calculation
# ============================================================

try:
    from fvcore.nn import FlopCountAnalysis
except ImportError:
    FlopCountAnalysis = None


# ============================================================
# 1. Config
# ============================================================

IMG_FOLDER = 'train_sample'

VIS_DIR = 'feature_vis_nnunet'
TEST_VIS_DIR = 'test_vis_nnunet'
SAVE_DIR = 'features_output'

CHECKPOINT_PATH = os.path.join(
    SAVE_DIR,
    'nnunet_best.pth'
)

LOG_PATH = os.path.join(
    SAVE_DIR,
    'training_log_nnunet.csv'
)

DATASET_MANIFEST_PATH = os.path.join(
    SAVE_DIR,
    'dataset_manifest_nnunet.csv'
)

SPLIT_MANIFEST_PATH = os.path.join(
    SAVE_DIR,
    'dataset_split_manifest_nnunet.csv'
)

TEST_METRICS_PATH = os.path.join(
    SAVE_DIR,
    'test_metrics_summary_nnunet.csv'
)

TEST_PER_IMAGE_PATH = os.path.join(
    SAVE_DIR,
    'test_metrics_per_image_nnunet.csv'
)

TEST_JSON_PATH = os.path.join(
    SAVE_DIR,
    'test_metrics_summary_nnunet.json'
)

ALL_SPLITS_METRICS_PATH = os.path.join(
    SAVE_DIR,
    'final_metrics_train_val_test_nnunet.csv'
)

ALL_SPLITS_JSON_PATH = os.path.join(
    SAVE_DIR,
    'final_metrics_train_val_test_nnunet.json'
)

DEVICE = torch.device(
    'cuda'
    if torch.cuda.is_available()
    else 'cpu'
)

# ============================================================
# Training parameters synchronized with main model
# ============================================================

BATCH_SIZE = 4

NUM_EPOCHS = 40

LEARNING_RATE = 3e-4

INPUT_SIZE = (400, 400)

TRAIN_SAMPLES_PER_EPOCH = 1000

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 28
NUM_WORKERS = 0

USE_TTA = True

PRED_THRESHOLD = 0.55

BOUNDARY_TOLERANCE = 2

# Gradient clipping
GRAD_CLIP_MAX_NORM = 5.0

# nnU-Net-style 2D PlainConvUNet
BASE_CHANNELS = 32


# ============================================================
# 5-fold specimen-level cross-validation configuration
# ============================================================

CV_FOLDS = 5
CV_SPLIT_TRIALS = 50000
CV_VAL_TRIALS = 30000
CV_BOOTSTRAP_REPEATS = 5000
CV_PERMUTATION_REPEATS = 50000
CV_ALPHA = 0.05

# Validation keeps the original nominal 15% dataset proportion.
# The outer 5-fold test split is fixed by CV at approximately 20%.
CV_VAL_RATIO = VAL_RATIO

MODEL_NAME = 'nnU-Net'
MODEL_TAG = 'nnunet'

CV_ROOT_DIR = os.path.join(
    SAVE_DIR,
    'cv5_specimen_level'
)

CV_MODEL_DIR = os.path.join(
    CV_ROOT_DIR,
    MODEL_TAG
)

# This split plan is deliberately shared across all model scripts.
# All comparison models should use this exact path.
CV_SHARED_SPLIT_PLAN_PATH = os.path.join(
    CV_ROOT_DIR,
    'shared_specimen_5fold_split_plan.json'
)

CV_SPLIT_MANIFEST_PATH = os.path.join(
    CV_MODEL_DIR,
    f'{MODEL_TAG}_cv_split_manifest.csv'
)

CV_SPLIT_BALANCE_PATH = os.path.join(
    CV_MODEL_DIR,
    f'{MODEL_TAG}_cv_split_balance.csv'
)

CV_FOLD_RESULTS_PATH = os.path.join(
    CV_MODEL_DIR,
    f'{MODEL_TAG}_cv_fold_test_metrics.csv'
)

CV_FOLD_SUMMARY_PATH = os.path.join(
    CV_MODEL_DIR,
    f'{MODEL_TAG}_cv_fold_mean_sd.csv'
)

CV_OOF_PER_IMAGE_PATH = os.path.join(
    CV_MODEL_DIR,
    f'{MODEL_TAG}_cv_oof_per_image.csv'
)

CV_OOF_PER_SPECIMEN_PATH = os.path.join(
    CV_MODEL_DIR,
    f'{MODEL_TAG}_cv_oof_per_specimen.csv'
)

CV_CI_RESULTS_PATH = os.path.join(
    CV_MODEL_DIR,
    f'{MODEL_TAG}_cv_specimen_mean_sd_95ci.csv'
)

CV_PAPER_TABLE_PATH = os.path.join(
    CV_MODEL_DIR,
    f'{MODEL_TAG}_cv_paper_results_table.csv'
)

CV_SIGNIFICANCE_PATH = os.path.join(
    CV_MODEL_DIR,
    f'{MODEL_TAG}_cv_statistical_significance.csv'
)

CV_SIGNIFICANCE_JSON_PATH = os.path.join(
    CV_MODEL_DIR,
    f'{MODEL_TAG}_cv_statistical_significance.json'
)

PRIMARY_STAT_METRICS = [
    'Dice',
    'mIoU',
    'Accuracy',
    'Edge_Dice',
    'Boundary_F1'
]

os.makedirs(
    CV_ROOT_DIR,
    exist_ok=True
)

os.makedirs(
    CV_MODEL_DIR,
    exist_ok=True
)


os.makedirs(
    VIS_DIR,
    exist_ok=True
)

os.makedirs(
    TEST_VIS_DIR,
    exist_ok=True
)

os.makedirs(
    SAVE_DIR,
    exist_ok=True
)


# ============================================================
# 2. Reproducibility
# ============================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


set_seed(SEED)


# ============================================================
# 3. Dataset scan
# ============================================================

IMAGE_EXTENSIONS = (
    '.tif',
    '.tiff',
    '.png',
    '.jpg',
    '.jpeg',
    '.bmp'
)


def extract_sample_id(filename):

    stem = os.path.splitext(
        os.path.basename(filename)
    )[0]

    match = re.match(
        '^(S\\d+)-',
        stem,
        flags=re.IGNORECASE
    )

    if match:

        return match.group(1).upper()

    if '-' in stem:

        return stem.split('-')[0]

    return stem


def scan_dataset(img_folder):

    records = []

    missing_labels = []

    files = sorted(
        os.listdir(img_folder)
    )

    image_files = [
        f
        for f in files
        if (
            f.lower().endswith(
                IMAGE_EXTENSIONS
            )
            and '-lab' not in f.lower()
        )
    ]

    image_stems = set()

    for image_name in image_files:

        image_path = os.path.join(
            img_folder,
            image_name
        )

        stem = os.path.splitext(
            image_name
        )[0]

        image_stems.add(
            stem
        )

        label_name = (
            stem
            + '-lab.json'
        )

        label_path = os.path.join(
            img_folder,
            label_name
        )

        if not os.path.exists(
            label_path
        ):

            missing_labels.append(
                image_name
            )

            continue

        sample_id = extract_sample_id(
            image_name
        )

        records.append({
            'sample_id':
                sample_id,

            'image_name':
                image_name,

            'image_path':
                image_path,

            'label_name':
                label_name,

            'label_path':
                label_path
        })

    orphan_labels = []

    for f in files:

        if not f.lower().endswith(
            '-lab.json'
        ):

            continue

        stem = f[:-len('-lab.json')]

        if stem not in image_stems:

            orphan_labels.append(
                f
            )

    records = sorted(
        records,
        key=lambda x: (
            x['sample_id'],
            x['image_name']
        )
    )

    sample_counts = {}

    for r in records:

        sid = r['sample_id']

        sample_counts[sid] = (
            sample_counts.get(
                sid,
                0
            )
            + 1
        )

    print(
        '\n'
        + '=' * 70
    )

    print(
        'DATASET SCAN RESULT'
    )

    print(
        '=' * 70
    )

    print(
        f'Folder                : '
        f'{img_folder}'
    )

    print(
        f'Valid labelled images : '
        f'{len(records)}'
    )

    print(
        f'Independent samples   : '
        f'{len(sample_counts)}'
    )

    print(
        f'Images missing labels : '
        f'{len(missing_labels)}'
    )

    print(
        f'Labels missing images : '
        f'{len(orphan_labels)}'
    )

    print(
        '-' * 70
    )

    print(
        'Images per sample:'
    )

    for sid in sorted(
        sample_counts.keys()
    ):

        print(
            f'  {sid:<10s}: '
            f'{sample_counts[sid]} images'
        )

    print(
        '=' * 70
    )

    if missing_labels:

        print(
            '\n[WARNING] '
            'Images without LabelMe JSON:'
        )

        for f in missing_labels:

            print(
                ' ',
                f
            )

    if orphan_labels:

        print(
            '\n[WARNING] '
            'JSON labels without image:'
        )

        for f in orphan_labels:

            print(
                ' ',
                f
            )

    if len(records) == 0:

        raise RuntimeError(
            'No valid image-label pairs '
            'were found.'
        )

    pd.DataFrame(
        records
    ).to_csv(
        DATASET_MANIFEST_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    return records


# ============================================================
# 4. Group-wise split
# ============================================================

def allocate_group_counts(
    n_groups,
    ratios=(0.7, 0.15, 0.15)
):

    if n_groups < 3:

        raise RuntimeError(
            'Independent sample groups < 3. '
            'Group-wise Train/Val/Test split '
            'is impossible.'
        )

    ratios = np.array(
        ratios,
        dtype=float
    )

    ratios = (
        ratios
        / ratios.sum()
    )

    raw = (
        ratios
        * n_groups
    )

    counts = np.floor(
        raw
    ).astype(
        int
    )

    fractions = (
        raw
        - counts
    )

    remaining = (
        n_groups
        - counts.sum()
    )

    order = np.argsort(
        -fractions
    )

    for i in range(
        remaining
    ):

        counts[
            order[
                i % len(order)
            ]
        ] += 1

    for i in range(3):

        if counts[i] == 0:

            donor = int(
                np.argmax(
                    counts
                )
            )

            if counts[donor] <= 1:

                raise RuntimeError(
                    'Too few sample groups.'
                )

            counts[donor] -= 1

            counts[i] += 1

    return (
        int(counts[0]),
        int(counts[1]),
        int(counts[2])
    )


def grouped_split(
    records,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42,
    trials=5000
):

    group_dict = {}

    for r in records:

        sid = r[
            'sample_id'
        ]

        group_dict.setdefault(
            sid,
            []
        ).append(
            r
        )

    group_ids = sorted(
        group_dict.keys()
    )

    n_groups = len(
        group_ids
    )

    (
        n_train_g,
        n_val_g,
        n_test_g
    ) = allocate_group_counts(
        n_groups,
        (
            train_ratio,
            val_ratio,
            test_ratio
        )
    )

    total_images = len(
        records
    )

    target_counts = np.array([
        train_ratio * total_images,
        val_ratio * total_images,
        test_ratio * total_images
    ])

    rng = np.random.default_rng(
        seed
    )

    best_score = float(
        'inf'
    )

    best_split = None

    for _ in range(
        trials
    ):

        perm = rng.permutation(
            group_ids
        )

        train_ids = set(
            perm[:n_train_g]
        )

        val_ids = set(
            perm[
                n_train_g:
                n_train_g + n_val_g
            ]
        )

        test_ids = set(
            perm[
                n_train_g + n_val_g:
            ]
        )

        train_count = sum(
            len(group_dict[x])
            for x in train_ids
        )

        val_count = sum(
            len(group_dict[x])
            for x in val_ids
        )

        test_count = sum(
            len(group_dict[x])
            for x in test_ids
        )

        actual = np.array([
            train_count,
            val_count,
            test_count
        ])

        score = np.sum(
            (
                (
                    actual
                    - target_counts
                )
                /
                (
                    target_counts
                    + 1e-08
                )
            ) ** 2
        )

        if score < best_score:

            best_score = score

            best_split = (
                train_ids,
                val_ids,
                test_ids
            )

    (
        train_ids,
        val_ids,
        test_ids
    ) = best_split

    train_records = [
        r
        for r in records
        if r['sample_id']
        in train_ids
    ]

    val_records = [
        r
        for r in records
        if r['sample_id']
        in val_ids
    ]

    test_records = [
        r
        for r in records
        if r['sample_id']
        in test_ids
    ]

    print(
        '\n'
        + '=' * 70
    )

    print(
        'GROUP-WISE DATASET SPLIT'
    )

    print(
        '=' * 70
    )

    print(
        f'Total images  : '
        f'{len(records)}'
    )

    print(
        f'Total samples : '
        f'{n_groups}'
    )

    print(
        '-' * 70
    )

    print(
        f'Train: '
        f'{len(train_records):4d} images | '
        f'{len(train_ids):3d} samples | '
        f'{len(train_records) / len(records) * 100:6.2f}%'
    )

    print(
        f'Val  : '
        f'{len(val_records):4d} images | '
        f'{len(val_ids):3d} samples | '
        f'{len(val_records) / len(records) * 100:6.2f}%'
    )

    print(
        f'Test : '
        f'{len(test_records):4d} images | '
        f'{len(test_ids):3d} samples | '
        f'{len(test_records) / len(records) * 100:6.2f}%'
    )

    print(
        '-' * 70
    )

    print(
        'Train sample IDs:',
        sorted(train_ids)
    )

    print(
        'Val sample IDs  :',
        sorted(val_ids)
    )

    print(
        'Test sample IDs :',
        sorted(test_ids)
    )

    print(
        '=' * 70
    )

    assert train_ids.isdisjoint(
        val_ids
    )

    assert train_ids.isdisjoint(
        test_ids
    )

    assert val_ids.isdisjoint(
        test_ids
    )

    manifest = []

    for r in train_records:

        row = r.copy()

        row[
            'split'
        ] = 'train'

        manifest.append(
            row
        )

    for r in val_records:

        row = r.copy()

        row[
            'split'
        ] = 'val'

        manifest.append(
            row
        )

    for r in test_records:

        row = r.copy()

        row[
            'split'
        ] = 'test'

        manifest.append(
            row
        )

    pd.DataFrame(
        manifest
    ).to_csv(
        SPLIT_MANIFEST_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    return (
        train_records,
        val_records,
        test_records
    )


# 4B. Specimen-level 5-fold cross-validation split
# ============================================================

def _build_group_dict(records):

    group_dict = {}

    for r in records:

        sid = r['sample_id']

        group_dict.setdefault(
            sid,
            []
        ).append(
            r
        )

    return group_dict


def _dataset_signature(group_dict):

    return [
        {
            'sample_id': sid,
            'image_count': len(group_dict[sid])
        }
        for sid in sorted(group_dict.keys())
    ]


def _balanced_group_counts(n_groups, n_folds):

    if n_groups < n_folds:

        raise RuntimeError(
            f'Independent samples ({n_groups}) '
            f'< CV folds ({n_folds}).'
        )

    base = n_groups // n_folds
    remainder = n_groups % n_folds

    return [
        base + (1 if i < remainder else 0)
        for i in range(n_folds)
    ]


def _partition_by_counts(sequence, counts):

    folds = []
    cursor = 0

    for count in counts:

        folds.append(
            list(
                sequence[
                    cursor:
                    cursor + count
                ]
            )
        )

        cursor += count

    return folds


def _find_balanced_test_folds(
    group_dict,
    n_folds=5,
    seed=42,
    trials=50000
):

    group_ids = sorted(
        group_dict.keys()
    )

    group_counts = _balanced_group_counts(
        len(group_ids),
        n_folds
    )

    image_counts = {
        sid: len(group_dict[sid])
        for sid in group_ids
    }

    target_images = (
        sum(image_counts.values())
        / float(n_folds)
    )

    rng = np.random.default_rng(
        seed
    )

    best_score = float('inf')
    best_folds = None
    best_image_counts = None

    # Randomized constrained search keeps the number of specimens
    # per fold fixed while minimizing image-count imbalance.
    for _ in range(trials):

        perm = rng.permutation(
            group_ids
        )

        candidate_folds = (
            _partition_by_counts(
                perm,
                group_counts
            )
        )

        fold_image_counts = np.array(
            [
                sum(
                    image_counts[sid]
                    for sid in fold_ids
                )
                for fold_ids in candidate_folds
            ],
            dtype=float
        )

        squared_error = np.sum(
            (
                fold_image_counts
                - target_images
            ) ** 2
        )

        range_penalty = (
            fold_image_counts.max()
            - fold_image_counts.min()
        ) ** 2

        score = (
            squared_error
            + 0.25 * range_penalty
        )

        if score < best_score:

            best_score = score
            best_folds = [
                sorted(list(x))
                for x in candidate_folds
            ]
            best_image_counts = (
                fold_image_counts.copy()
            )

            # This is the theoretical best practical balance:
            # all test folds differ by at most one image.
            if (
                best_image_counts.max()
                - best_image_counts.min()
                <= 1
            ):

                break

    if best_folds is None:

        raise RuntimeError(
            'Failed to construct balanced 5-fold test partitions.'
        )

    return best_folds


def _choose_balanced_validation_ids(
    candidate_ids,
    group_dict,
    target_group_count,
    target_image_count,
    seed,
    trials=30000
):

    candidate_ids = sorted(
        candidate_ids
    )

    if target_group_count <= 0:

        raise RuntimeError(
            'Validation specimen count must be positive.'
        )

    if target_group_count >= len(candidate_ids):

        raise RuntimeError(
            'Validation specimen count must be smaller '
            'than the available non-test specimens.'
        )

    image_counts = {
        sid: len(group_dict[sid])
        for sid in candidate_ids
    }

    rng = np.random.default_rng(
        seed
    )

    best_ids = None
    best_score = float('inf')

    for _ in range(trials):

        perm = rng.permutation(
            candidate_ids
        )

        selected = list(
            perm[:target_group_count]
        )

        image_count = sum(
            image_counts[sid]
            for sid in selected
        )

        score = abs(
            image_count
            - target_image_count
        )

        if score < best_score:

            best_score = score
            best_ids = sorted(
                selected
            )

            if score == 0:

                break

    if best_ids is None:

        raise RuntimeError(
            'Failed to construct validation split.'
        )

    return best_ids


def _validate_split_plan(
    plan,
    group_dict,
    n_folds
):

    expected_signature = (
        _dataset_signature(
            group_dict
        )
    )

    if plan.get('dataset_signature') != expected_signature:

        raise RuntimeError(
            'Existing shared CV split plan does not match '
            'the current dataset specimen IDs/image counts. '
            'Delete the old shared split plan only if the '
            'dataset has intentionally changed.'
        )

    if int(plan.get('n_folds', -1)) != int(n_folds):

        raise RuntimeError(
            'Existing shared CV split plan uses a different '
            'number of folds.'
        )

    all_ids = set(
        group_dict.keys()
    )

    seen_test_ids = []

    for fold in plan.get('folds', []):

        train_ids = set(
            fold['train_ids']
        )

        val_ids = set(
            fold['val_ids']
        )

        test_ids = set(
            fold['test_ids']
        )

        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

        if (
            train_ids
            | val_ids
            | test_ids
        ) != all_ids:

            raise RuntimeError(
                'A CV fold does not cover all specimens exactly once.'
            )

        seen_test_ids.extend(
            sorted(test_ids)
        )

    if sorted(seen_test_ids) != sorted(all_ids):

        raise RuntimeError(
            'Across the five folds, each specimen must appear '
            'in the test set exactly once.'
        )


def build_or_load_cv_split_plan(
    records,
    n_folds=5,
    seed=42
):

    group_dict = _build_group_dict(
        records
    )

    if os.path.exists(
        CV_SHARED_SPLIT_PLAN_PATH
    ):

        with open(
            CV_SHARED_SPLIT_PLAN_PATH,
            'r',
            encoding='utf-8'
        ) as f:

            plan = json.load(
                f
            )

        _validate_split_plan(
            plan,
            group_dict,
            n_folds
        )

        print(
            '\n[CV] Loaded shared specimen-level split plan:'
        )

        print(
            CV_SHARED_SPLIT_PLAN_PATH
        )

        return plan

    group_ids = sorted(
        group_dict.keys()
    )

    total_images = len(
        records
    )

    total_groups = len(
        group_ids
    )

    test_folds = (
        _find_balanced_test_folds(
            group_dict,
            n_folds=n_folds,
            seed=seed,
            trials=CV_SPLIT_TRIALS
        )
    )

    target_val_groups = max(
        1,
        int(
            round(
                CV_VAL_RATIO
                * total_groups
            )
        )
    )

    target_val_images = max(
        1,
        int(
            round(
                CV_VAL_RATIO
                * total_images
            )
        )
    )

    folds = []

    all_ids = set(
        group_ids
    )

    for fold_idx, test_ids_list in enumerate(
        test_folds,
        start=1
    ):

        test_ids = set(
            test_ids_list
        )

        non_test_ids = sorted(
            all_ids
            - test_ids
        )

        val_ids = set(
            _choose_balanced_validation_ids(
                non_test_ids,
                group_dict,
                target_group_count=(
                    target_val_groups
                ),
                target_image_count=(
                    target_val_images
                ),
                seed=(
                    seed
                    + 1000
                    + fold_idx
                ),
                trials=CV_VAL_TRIALS
            )
        )

        train_ids = (
            all_ids
            - test_ids
            - val_ids
        )

        fold = {
            'fold': fold_idx,
            'train_ids': sorted(train_ids),
            'val_ids': sorted(val_ids),
            'test_ids': sorted(test_ids)
        }

        folds.append(
            fold
        )

    plan = {
        'n_folds': int(n_folds),
        'seed': int(seed),
        'validation_target_ratio': float(CV_VAL_RATIO),
        'dataset_signature': _dataset_signature(group_dict),
        'folds': folds
    }

    _validate_split_plan(
        plan,
        group_dict,
        n_folds
    )

    os.makedirs(
        os.path.dirname(
            CV_SHARED_SPLIT_PLAN_PATH
        ),
        exist_ok=True
    )

    with open(
        CV_SHARED_SPLIT_PLAN_PATH,
        'w',
        encoding='utf-8'
    ) as f:

        json.dump(
            plan,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(
        '\n[CV] Created shared specimen-level split plan:'
    )

    print(
        CV_SHARED_SPLIT_PLAN_PATH
    )

    return plan


def records_from_ids(
    records,
    sample_ids
):

    sample_ids = set(
        sample_ids
    )

    return [
        r
        for r in records
        if r['sample_id'] in sample_ids
    ]


def export_cv_split_manifests(
    records,
    plan
):

    manifest_rows = []
    balance_rows = []

    for fold in plan['folds']:

        fold_idx = int(
            fold['fold']
        )

        role_to_ids = {
            'Train': set(fold['train_ids']),
            'Validation': set(fold['val_ids']),
            'Test': set(fold['test_ids'])
        }

        for role, ids in role_to_ids.items():

            role_records = records_from_ids(
                records,
                ids
            )

            balance_rows.append({
                'Fold': fold_idx,
                'Split': role,
                'Specimens': len(ids),
                'Images': len(role_records),
                'Image_Percent': (
                    len(role_records)
                    / len(records)
                    * 100.0
                )
            })

            for r in role_records:

                row = r.copy()
                row['Fold'] = fold_idx
                row['Split'] = role

                manifest_rows.append(
                    row
                )

    pd.DataFrame(
        manifest_rows
    ).to_csv(
        CV_SPLIT_MANIFEST_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    balance_df = pd.DataFrame(
        balance_rows
    )

    balance_df.to_csv(
        CV_SPLIT_BALANCE_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    print(
        '\n'
        + '=' * 88
    )

    print(
        '5-FOLD SPECIMEN-LEVEL SPLIT BALANCE'
    )

    print(
        '=' * 88
    )

    print(
        balance_df.to_string(
            index=False
        )
    )

    print(
        '=' * 88
    )

    return balance_df


# ============================================================


# ============================================================
# 5. Pre-processing
# ============================================================

def apply_clahe_rgb(
    img_pil
):

    img_np = np.array(
        img_pil
    )

    lab = cv2.cvtColor(
        img_np,
        cv2.COLOR_RGB2LAB
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    lab[:, :, 0] = clahe.apply(
        lab[:, :, 0]
    )

    rgb_clahe = cv2.cvtColor(
        lab,
        cv2.COLOR_LAB2RGB
    )

    return Image.fromarray(
        rgb_clahe
    )


def json_to_mask(
    json_path,
    height,
    width
):

    with open(
        json_path,
        'r',
        encoding='utf-8'
    ) as f:

        data = json.load(
            f
        )

    semantic_mask = np.zeros(
        (
            height,
            width
        ),
        dtype=np.uint8
    )

    for shape in data.get(
        'shapes',
        []
    ):

        if (
            shape.get(
                'shape_type'
            )
            != 'polygon'
        ):

            continue

        points = np.array(
            shape[
                'points'
            ],
            dtype=np.int32
        )

        if len(points) < 3:

            continue

        cv2.fillPoly(
            semantic_mask,
            [points],
            color=1
        )

    semantic_mask = (
        semantic_mask
        * 255
    ).astype(
        np.uint8
    )

    return semantic_mask


def json_to_mask_and_edge(
    json_path,
    height,
    width
):

    with open(
        json_path,
        'r',
        encoding='utf-8'
    ) as f:

        data = json.load(
            f
        )

    semantic_mask = np.zeros(
        (
            height,
            width
        ),
        dtype=np.uint8
    )

    instance_edge = np.zeros(
        (
            height,
            width
        ),
        dtype=np.uint8
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    for shape in data.get(
        'shapes',
        []
    ):

        if (
            shape.get(
                'shape_type'
            )
            != 'polygon'
        ):

            continue

        points = np.array(
            shape[
                'points'
            ],
            dtype=np.int32
        )

        if len(points) < 3:

            continue

        instance_mask = np.zeros(
            (
                height,
                width
            ),
            dtype=np.uint8
        )

        cv2.fillPoly(
            instance_mask,
            [points],
            color=1
        )

        semantic_mask = np.maximum(
            semantic_mask,
            instance_mask
        )

        dilated = cv2.dilate(
            instance_mask,
            kernel,
            iterations=1
        )

        eroded = cv2.erode(
            instance_mask,
            kernel,
            iterations=1
        )

        boundary = (
            dilated
            - eroded
        )

        instance_edge = np.maximum(
            instance_edge,
            boundary
        )

    semantic_mask = (
        semantic_mask
        * 255
    ).astype(
        np.uint8
    )

    instance_edge = (
        (
            instance_edge > 0
        ).astype(
            np.uint8
        )
        * 255
    )

    return (
        semantic_mask,
        instance_edge
    )


def normalize_to_tensor(
    img_pil
):

    img_np = (
        np.array(
            img_pil
        ).astype(
            np.float32
        )
        / 255.0
    )

    return torch.from_numpy(
        img_np
    ).permute(
        2,
        0,
        1
    )


# ============================================================
# 6. Online augmentation
# ============================================================

def get_image_fill_value(
    img
):

    arr = np.array(
        img
    )

    if arr.ndim == 3:

        med = np.median(
            arr,
            axis=(0, 1)
        ).astype(
            int
        )

        return tuple(
            int(x)
            for x in med
        )

    return int(
        np.median(
            arr
        )
    )


def add_mild_gaussian_noise(
    img,
    sigma_range=(1.0, 4.0)
):

    arr = np.array(
        img
    ).astype(
        np.float32
    )

    h, w = arr.shape[:2]

    sigma = random.uniform(
        *sigma_range
    )

    noise = np.random.normal(
        0,
        sigma,
        (
            h,
            w,
            1
        )
    )

    if arr.ndim == 3:

        noise = np.repeat(
            noise,
            arr.shape[2],
            axis=2
        )

    arr = np.clip(
        arr + noise,
        0,
        255
    ).astype(
        np.uint8
    )

    return Image.fromarray(
        arr
    )


def _sample_factor_away_from_one(
    low,
    high,
    min_delta
):

    if random.random() < 0.5:

        return random.uniform(
            low,
            1.0 - min_delta
        )

    return random.uniform(
        1.0 + min_delta,
        high
    )


def _sample_nonzero_angle(
    min_abs=7.0,
    max_abs=20.0
):

    magnitude = random.uniform(
        min_abs,
        max_abs
    )

    if random.random() < 0.5:

        return -magnitude

    return magnitude


def mild_augmentation(
    img,
    mask
):

    geometric_choice = random.choice(
        [
            'crop',
            'rotate90',
            'small_rotate',
            'hflip',
            'vflip'
        ]
    )

    if geometric_choice == 'crop':

        i, j, h, w = (
            transforms
            .RandomResizedCrop
            .get_params(
                img,
                scale=(0.78, 0.95),
                ratio=(0.92, 1.08)
            )
        )

        img = TF.resized_crop(
            img,
            i,
            j,
            h,
            w,
            INPUT_SIZE,
            interpolation=(
                transforms
                .InterpolationMode
                .BILINEAR
            )
        )

        mask = TF.resized_crop(
            mask,
            i,
            j,
            h,
            w,
            INPUT_SIZE,
            interpolation=(
                transforms
                .InterpolationMode
                .NEAREST
            )
        )

    elif geometric_choice == 'rotate90':

        angle_90 = random.choice(
            [
                90,
                180,
                270
            ]
        )

        img = TF.rotate(
            img,
            angle_90,
            interpolation=(
                transforms
                .InterpolationMode
                .BILINEAR
            )
        )

        mask = TF.rotate(
            mask,
            angle_90,
            interpolation=(
                transforms
                .InterpolationMode
                .NEAREST
            )
        )

    elif geometric_choice == 'small_rotate':

        angle = _sample_nonzero_angle(
            min_abs=7.0,
            max_abs=20.0
        )

        fill_value = get_image_fill_value(
            img
        )

        img = TF.rotate(
            img,
            angle,
            interpolation=(
                transforms
                .InterpolationMode
                .BILINEAR
            ),
            fill=fill_value
        )

        mask = TF.rotate(
            mask,
            angle,
            interpolation=(
                transforms
                .InterpolationMode
                .NEAREST
            ),
            fill=0
        )

    elif geometric_choice == 'hflip':

        img = TF.hflip(
            img
        )

        mask = TF.hflip(
            mask
        )

    elif geometric_choice == 'vflip':

        img = TF.vflip(
            img
        )

        mask = TF.vflip(
            mask
        )

    if random.random() < 0.35:

        angle = _sample_nonzero_angle(
            min_abs=5.0,
            max_abs=15.0
        )

        fill_value = get_image_fill_value(
            img
        )

        img = TF.rotate(
            img,
            angle,
            interpolation=(
                transforms
                .InterpolationMode
                .BILINEAR
            ),
            fill=fill_value
        )

        mask = TF.rotate(
            mask,
            angle,
            interpolation=(
                transforms
                .InterpolationMode
                .NEAREST
            ),
            fill=0
        )

    if random.random() < 0.35:

        img = TF.hflip(
            img
        )

        mask = TF.hflip(
            mask
        )

    if random.random() < 0.35:

        img = TF.vflip(
            img
        )

        mask = TF.vflip(
            mask
        )

    appearance_choice = random.choice(
        [
            'brightness',
            'contrast',
            'gamma',
            'noise'
        ]
    )

    if appearance_choice == 'brightness':

        brightness_factor = (
            _sample_factor_away_from_one(
                0.75,
                1.25,
                0.08
            )
        )

        img = TF.adjust_brightness(
            img,
            brightness_factor
        )

    elif appearance_choice == 'contrast':

        contrast_factor = (
            _sample_factor_away_from_one(
                0.75,
                1.25,
                0.08
            )
        )

        img = TF.adjust_contrast(
            img,
            contrast_factor
        )

    elif appearance_choice == 'gamma':

        gamma = (
            _sample_factor_away_from_one(
                0.82,
                1.18,
                0.06
            )
        )

        img = TF.adjust_gamma(
            img,
            gamma=gamma,
            gain=1.0
        )

    elif appearance_choice == 'noise':

        img = add_mild_gaussian_noise(
            img,
            sigma_range=(2.0, 6.0)
        )

    if random.random() < 0.45:

        img = TF.adjust_brightness(
            img,
            random.uniform(
                0.85,
                1.15
            )
        )

    if random.random() < 0.45:

        img = TF.adjust_contrast(
            img,
            random.uniform(
                0.85,
                1.15
            )
        )

    if random.random() < 0.25:

        img = TF.adjust_gamma(
            img,
            gamma=random.uniform(
                0.9,
                1.1
            ),
            gain=1.0
        )

    if random.random() < 0.2:

        img = add_mild_gaussian_noise(
            img,
            sigma_range=(1.0, 4.0)
        )

    if random.random() < 0.15:

        sigma = random.uniform(
            0.2,
            0.9
        )

        img = TF.gaussian_blur(
            img,
            kernel_size=[3, 3],
            sigma=[
                sigma,
                sigma
            ]
        )

    if random.random() < 0.15:

        img = TF.adjust_sharpness(
            img,
            sharpness_factor=random.uniform(
                1.1,
                1.4
            )
        )

    return (
        img,
        mask
    )


# ============================================================
# 7. Morphology
# ============================================================

class MorphologyProcessor:

    @staticmethod
    def process(
        mask_bin
    ):

        kernel_open = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (3, 3)
            )
        )

        refined = cv2.morphologyEx(
            mask_bin,
            cv2.MORPH_OPEN,
            kernel_open
        )

        contours, _ = cv2.findContours(
            refined,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        filled_mask = np.zeros_like(
            refined
        )

        cv2.drawContours(
            filled_mask,
            contours,
            -1,
            255,
            thickness=cv2.FILLED
        )

        return filled_mask


# ============================================================
# 8. Evaluation-only edge extraction
# ============================================================

def mask_to_eval_edge(
    mask
):

    """
    Evaluation only.

    No Edge Head exists in this model.

    Predicted edge is extracted from the final
    semantic segmentation mask using a 3x3
    morphological gradient.

    This function does NOT participate in
    training or backpropagation.
    """

    mask = (
        mask > 0
    ).astype(
        np.uint8
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    dilated = cv2.dilate(
        mask,
        kernel,
        iterations=1
    )

    eroded = cv2.erode(
        mask,
        kernel,
        iterations=1
    )

    edge = (
        dilated
        - eroded
    )

    return (
        edge > 0
    ).astype(
        np.uint8
    )


# ============================================================
# 9. nnU-Net-style 2D PlainConvUNet, single-output version
# ============================================================

class NNUNetConvBlock(nn.Module):
    """
    nnU-Net-style stacked convolution block:
    Conv2d -> InstanceNorm2d -> LeakyReLU, repeated twice.

    The first convolution can use stride=2 for encoder downsampling.
    """

    def __init__(
        self,
        in_c,
        out_c,
        first_stride=1
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_c,
                out_c,
                kernel_size=3,
                stride=first_stride,
                padding=1,
                bias=True
            ),

            nn.InstanceNorm2d(
                out_c,
                eps=1e-5,
                affine=True
            ),

            nn.LeakyReLU(
                negative_slope=1e-2,
                inplace=True
            ),

            nn.Conv2d(
                out_c,
                out_c,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True
            ),

            nn.InstanceNorm2d(
                out_c,
                eps=1e-5,
                affine=True
            ),

            nn.LeakyReLU(
                negative_slope=1e-2,
                inplace=True
            )
        )

    def forward(
        self,
        x
    ):

        return self.block(
            x
        )


class NNUNet2D(nn.Module):
    """
    Fixed 2D nnU-Net-style PlainConvUNet backbone.

    Encoder channels:
        32 -> 64 -> 128 -> 256 -> 512 -> 1024

    Design choices kept inside the model only:
        - strided convolutions for encoder downsampling
        - InstanceNorm2d
        - LeakyReLU
        - convolution bias enabled
        - transposed-convolution decoder
        - skip connections
        - single full-resolution mask-logit output
        - no deep supervision, so the existing training interface is unchanged

    Input:
        [N, 3, H, W]

    Output:
        [N, 1, H, W] logits
    """

    def __init__(
        self,
        in_channels=3,
        base_c=32
    ):

        super().__init__()

        # Feature channels:
        # 32 -> 64 -> 128 -> 256 -> 512 -> 1024
        c0 = base_c
        c1 = base_c * 2
        c2 = base_c * 4
        c3 = base_c * 8
        c4 = base_c * 16
        c5 = base_c * 32

        # Encoder.
        self.enc0 = NNUNetConvBlock(
            in_channels,
            c0,
            first_stride=1
        )

        self.enc1 = NNUNetConvBlock(
            c0,
            c1,
            first_stride=2
        )

        self.enc2 = NNUNetConvBlock(
            c1,
            c2,
            first_stride=2
        )

        self.enc3 = NNUNetConvBlock(
            c2,
            c3,
            first_stride=2
        )

        self.enc4 = NNUNetConvBlock(
            c3,
            c4,
            first_stride=2
        )

        self.enc5 = NNUNetConvBlock(
            c4,
            c5,
            first_stride=2
        )

        # Decoder: 1024 -> 512.
        self.up4 = nn.ConvTranspose2d(
            c5,
            c4,
            kernel_size=2,
            stride=2,
            bias=True
        )

        self.dec4 = NNUNetConvBlock(
            c4 + c4,
            c4,
            first_stride=1
        )

        # Decoder: 512 -> 256.
        self.up3 = nn.ConvTranspose2d(
            c4,
            c3,
            kernel_size=2,
            stride=2,
            bias=True
        )

        self.dec3 = NNUNetConvBlock(
            c3 + c3,
            c3,
            first_stride=1
        )

        # Decoder: 256 -> 128.
        self.up2 = nn.ConvTranspose2d(
            c3,
            c2,
            kernel_size=2,
            stride=2,
            bias=True
        )

        self.dec2 = NNUNetConvBlock(
            c2 + c2,
            c2,
            first_stride=1
        )

        # Decoder: 128 -> 64.
        self.up1 = nn.ConvTranspose2d(
            c2,
            c1,
            kernel_size=2,
            stride=2,
            bias=True
        )

        self.dec1 = NNUNetConvBlock(
            c1 + c1,
            c1,
            first_stride=1
        )

        # Decoder: 64 -> 32.
        self.up0 = nn.ConvTranspose2d(
            c1,
            c0,
            kernel_size=2,
            stride=2,
            bias=True
        )

        self.dec0 = NNUNetConvBlock(
            c0 + c0,
            c0,
            first_stride=1
        )

        self.mask_out = nn.Conv2d(
            c0,
            1,
            kernel_size=1,
            bias=True
        )

        self.apply(
            self._initialize_weights
        )

    @staticmethod
    def _initialize_weights(
        module
    ):

        if isinstance(
            module,
            (
                nn.Conv2d,
                nn.ConvTranspose2d
            )
        ):

            nn.init.kaiming_normal_(
                module.weight,
                a=1e-2,
                mode='fan_out',
                nonlinearity='leaky_relu'
            )

            if module.bias is not None:

                nn.init.constant_(
                    module.bias,
                    0
                )

        elif isinstance(
            module,
            nn.InstanceNorm2d
        ):

            if module.weight is not None:

                nn.init.constant_(
                    module.weight,
                    1
                )

            if module.bias is not None:

                nn.init.constant_(
                    module.bias,
                    0
                )

    @staticmethod
    def _match_size(
        x,
        target
    ):
        """
        Safety alignment for arbitrary H/W.

        INPUT_SIZE=(400, 400) is not evenly divisible by 32 at every
        downsampling stage, so this preserves exact skip-connection
        alignment and the required [N, 1, H, W] output interface.
        """

        if (
            x.shape[2:]
            != target.shape[2:]
        ):

            x = nn.functional.interpolate(
                x,
                size=target.shape[2:],
                mode='bilinear',
                align_corners=False
            )

        return x

    def forward(
        self,
        x
    ):

        input_size = x.shape[2:]

        # Encoder.
        e0 = self.enc0(
            x
        )

        e1 = self.enc1(
            e0
        )

        e2 = self.enc2(
            e1
        )

        e3 = self.enc3(
            e2
        )

        e4 = self.enc4(
            e3
        )

        e5 = self.enc5(
            e4
        )

        # Decoder stage 4.
        d4 = self.up4(
            e5
        )

        d4 = self._match_size(
            d4,
            e4
        )

        d4 = torch.cat(
            [
                e4,
                d4
            ],
            dim=1
        )

        d4 = self.dec4(
            d4
        )

        # Decoder stage 3.
        d3 = self.up3(
            d4
        )

        d3 = self._match_size(
            d3,
            e3
        )

        d3 = torch.cat(
            [
                e3,
                d3
            ],
            dim=1
        )

        d3 = self.dec3(
            d3
        )

        # Decoder stage 2.
        d2 = self.up2(
            d3
        )

        d2 = self._match_size(
            d2,
            e2
        )

        d2 = torch.cat(
            [
                e2,
                d2
            ],
            dim=1
        )

        d2 = self.dec2(
            d2
        )

        # Decoder stage 1.
        d1 = self.up1(
            d2
        )

        d1 = self._match_size(
            d1,
            e1
        )

        d1 = torch.cat(
            [
                e1,
                d1
            ],
            dim=1
        )

        d1 = self.dec1(
            d1
        )

        # Decoder stage 0.
        d0 = self.up0(
            d1
        )

        d0 = self._match_size(
            d0,
            e0
        )

        d0 = torch.cat(
            [
                e0,
                d0
            ],
            dim=1
        )

        d0 = self.dec0(
            d0
        )

        mask_logit = self.mask_out(
            d0
        )

        if (
            mask_logit.shape[2:]
            != input_size
        ):

            mask_logit = nn.functional.interpolate(
                mask_logit,
                size=input_size,
                mode='bilinear',
                align_corners=False
            )

        return mask_logit


# ============================================================
# 10. Dataset
# ============================================================

class SegmentationDataset(Dataset):

    def __init__(
        self,
        records: List[Dict],
        is_train=True,
        virtual_size=None,
        return_meta=False,
        return_edge_gt=False
    ):

        self.records = records

        self.is_train = (
            is_train
        )

        self.virtual_size = (
            virtual_size
        )

        self.return_meta = (
            return_meta
        )

        self.return_edge_gt = (
            return_edge_gt
        )

        if len(records) == 0:

            raise RuntimeError(
                'Dataset is empty.'
            )

    def __len__(
        self
    ):

        if (
            self.is_train
            and self.virtual_size
            is not None
        ):

            return self.virtual_size

        return len(
            self.records
        )

    def __getitem__(
        self,
        idx
    ):

        if (
            self.is_train
            and self.virtual_size
            is not None
        ):

            source_idx = (
                idx
                % len(
                    self.records
                )
            )

        else:

            source_idx = idx

        record = self.records[
            source_idx
        ]

        img = Image.open(
            record[
                'image_path'
            ]
        ).convert(
            'RGB'
        )

        if self.return_edge_gt:

            (
                mask_orig,
                edge_orig
            ) = json_to_mask_and_edge(
                record[
                    'label_path'
                ],
                img.height,
                img.width
            )

        else:

            mask_orig = json_to_mask(
                record[
                    'label_path'
                ],
                img.height,
                img.width
            )

            edge_orig = None

        img = apply_clahe_rgb(
            img
        )

        mask = Image.fromarray(
            mask_orig.astype(
                np.uint8
            ),
            mode='L'
        )

        img = TF.resize(
            img,
            INPUT_SIZE,
            interpolation=(
                transforms
                .InterpolationMode
                .BILINEAR
            )
        )

        mask = TF.resize(
            mask,
            INPUT_SIZE,
            interpolation=(
                transforms
                .InterpolationMode
                .NEAREST
            )
        )

        if self.return_edge_gt:

            edge = Image.fromarray(
                edge_orig.astype(
                    np.uint8
                ),
                mode='L'
            )

            edge = TF.resize(
                edge,
                INPUT_SIZE,
                interpolation=(
                    transforms
                    .InterpolationMode
                    .NEAREST
                )
            )

        if self.is_train:

            (
                img,
                mask
            ) = mild_augmentation(
                img,
                mask
            )

        mask_bin = (
            np.array(
                mask
            )
            > 127
        ).astype(
            np.uint8
        )

        img_tensor = normalize_to_tensor(
            img
        )

        mask_tensor = torch.from_numpy(
            mask_bin.astype(
                np.float32
            )
        ).unsqueeze(
            0
        )

        if self.return_edge_gt:

            edge_bin = (
                np.array(
                    edge
                )
                > 127
            ).astype(
                np.uint8
            )

            edge_tensor = torch.from_numpy(
                edge_bin.astype(
                    np.float32
                )
            ).unsqueeze(
                0
            )

            label_tensor = torch.cat(
                [
                    mask_tensor,
                    edge_tensor
                ],
                dim=0
            )

        else:

            label_tensor = (
                mask_tensor
            )

        if self.return_meta:

            return (
                img_tensor,
                label_tensor,
                record[
                    'image_name'
                ],
                record[
                    'sample_id'
                ]
            )

        return (
            img_tensor,
            label_tensor
        )


# ============================================================
# 11. Mask Loss ONLY
# ============================================================

class MaskLoss(nn.Module):

    """
    nnU-Net comparison uses mask supervision only.

    To ensure fair comparison with the main model,
    the mask-loss parameters are kept identical:

    L_mask =
        0.6 * BCEWithLogitsLoss
        +
        1.2 * DiceLoss
    """

    def __init__(
        self
    ):

        super().__init__()

        self.bce_mask = (
            nn.BCEWithLogitsLoss()
        )

    def dice_loss(
        self,
        pred,
        target,
        smooth=0.001
    ):

        pred = torch.sigmoid(
            pred
        )

        intersection = (
            pred
            * target
        ).sum(
            dim=(2, 3)
        )

        union = (
            pred.sum(
                dim=(2, 3)
            )
            +
            target.sum(
                dim=(2, 3)
            )
        )

        dice = (
            2.0
            * intersection
            + smooth
        ) / (
            union
            + smooth
        )

        return (
            1
            - dice.mean()
        )

    def forward(
        self,
        preds,
        targets
    ):

        if targets.shape[1] > 1:

            target_mask = (
                targets[:, 0:1]
            )

        else:

            target_mask = targets

        l_mask_bce = (
            self.bce_mask(
                preds,
                target_mask
            )
        )

        l_mask_dice = (
            self.dice_loss(
                preds,
                target_mask
            )
        )

        loss_mask = (
            0.6
            * l_mask_bce
            +
            1.2
            * l_mask_dice
        )

        return loss_mask


# ============================================================
# 12. Metrics
# ============================================================

EPS = 1e-10


def calculate_confusion(
    pred,
    target
):

    pred = pred.astype(
        np.uint8
    )

    target = target.astype(
        np.uint8
    )

    tp = np.logical_and(
        pred == 1,
        target == 1
    ).sum()

    fp = np.logical_and(
        pred == 1,
        target == 0
    ).sum()

    tn = np.logical_and(
        pred == 0,
        target == 0
    ).sum()

    fn = np.logical_and(
        pred == 0,
        target == 1
    ).sum()

    return (
        float(tp),
        float(fp),
        float(tn),
        float(fn)
    )


def mask_to_boundary(
    mask,
    width=1
):

    mask = (
        mask > 0
    ).astype(
        np.uint8
    )

    width = max(
        width,
        1
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    eroded = cv2.erode(
        mask,
        kernel,
        iterations=width
    )

    return (
        (
            mask
            - eroded
        )
        > 0
    ).astype(
        np.uint8
    )


def boundary_f1_score(
    pred,
    target,
    tolerance=2
):

    pred_boundary = (
        mask_to_boundary(
            pred,
            1
        )
    )

    target_boundary = (
        mask_to_boundary(
            target,
            1
        )
    )

    pred_count = (
        pred_boundary.sum()
    )

    target_count = (
        target_boundary.sum()
    )

    if (
        pred_count == 0
        and target_count == 0
    ):

        return 1.0

    if (
        pred_count == 0
        or target_count == 0
    ):

        return 0.0

    size = (
        2 * tolerance
        + 1
    )

    kernel_tol = (
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (size, size)
        )
    )

    target_dilated = (
        cv2.dilate(
            target_boundary,
            kernel_tol
        )
    )

    pred_dilated = (
        cv2.dilate(
            pred_boundary,
            kernel_tol
        )
    )

    matched_pred = (
        np.logical_and(
            pred_boundary > 0,
            target_dilated > 0
        ).sum()
    )

    matched_target = (
        np.logical_and(
            target_boundary > 0,
            pred_dilated > 0
        ).sum()
    )

    precision = (
        matched_pred
        /
        (
            pred_count
            + EPS
        )
    )

    recall = (
        matched_target
        /
        (
            target_count
            + EPS
        )
    )

    return float(
        2
        * precision
        * recall
        /
        (
            precision
            + recall
            + EPS
        )
    )


def boundary_iou_score(
    pred,
    target,
    width=2
):

    pred_boundary = (
        mask_to_boundary(
            pred,
            width
        )
    )

    target_boundary = (
        mask_to_boundary(
            target,
            width
        )
    )

    intersection = (
        np.logical_and(
            pred_boundary > 0,
            target_boundary > 0
        ).sum()
    )

    union = (
        np.logical_or(
            pred_boundary > 0,
            target_boundary > 0
        ).sum()
    )

    if union == 0:

        return 1.0

    return float(
        intersection
        /
        (
            union
            + EPS
        )
    )


def surface_distance_metrics(
    pred,
    target
):

    pred = (
        pred > 0
    ).astype(
        np.uint8
    )

    target = (
        target > 0
    ).astype(
        np.uint8
    )

    pred_boundary = (
        mask_to_boundary(
            pred,
            1
        )
    )

    target_boundary = (
        mask_to_boundary(
            target,
            1
        )
    )

    pred_count = (
        pred_boundary.sum()
    )

    target_count = (
        target_boundary.sum()
    )

    h, w = pred.shape

    max_distance = float(
        np.sqrt(
            h ** 2
            + w ** 2
        )
    )

    if (
        pred_count == 0
        and target_count == 0
    ):

        return (
            0.0,
            0.0
        )

    if (
        pred_count == 0
        or target_count == 0
    ):

        return (
            max_distance,
            max_distance
        )

    target_inverse = (
        1
        - target_boundary
    ).astype(
        np.uint8
    )

    pred_inverse = (
        1
        - pred_boundary
    ).astype(
        np.uint8
    )

    dist_to_target = (
        cv2.distanceTransform(
            target_inverse,
            cv2.DIST_L2,
            5
        )
    )

    dist_to_pred = (
        cv2.distanceTransform(
            pred_inverse,
            cv2.DIST_L2,
            5
        )
    )

    pred_to_gt = (
        dist_to_target[
            pred_boundary > 0
        ]
    )

    gt_to_pred = (
        dist_to_pred[
            target_boundary > 0
        ]
    )

    hd95 = max(
        np.percentile(
            pred_to_gt,
            95
        ),
        np.percentile(
            gt_to_pred,
            95
        )
    )

    assd = (
        pred_to_gt.mean()
        + gt_to_pred.mean()
    ) / 2.0

    return (
        float(hd95),
        float(assd)
    )


def count_connected_components(
    mask
):

    mask = mask.astype(
        np.uint8
    )

    num_labels, _ = (
        cv2.connectedComponents(
            mask,
            connectivity=8
        )
    )

    return max(
        0,
        num_labels - 1
    )


def safe_r2(
    y_true,
    y_pred
):

    y_true = np.asarray(
        y_true,
        dtype=np.float64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64
    )

    if len(y_true) < 2:

        return np.nan

    ss_res = np.sum(
        (
            y_true
            - y_pred
        ) ** 2
    )

    ss_tot = np.sum(
        (
            y_true
            - np.mean(
                y_true
            )
        ) ** 2
    )

    if ss_tot < EPS:

        return np.nan

    return float(
        1.0
        - ss_res
        / ss_tot
    )


class SegmentationEvaluator:

    def __init__(
        self
    ):

        self.reset()

    def reset(
        self
    ):

        self.tp = 0.0
        self.fp = 0.0
        self.tn = 0.0
        self.fn = 0.0

        self.edge_tp = 0.0
        self.edge_fp = 0.0
        self.edge_tn = 0.0
        self.edge_fn = 0.0

        self.boundary_f1_list = []
        self.boundary_iou_list = []
        self.hd95_list = []
        self.assd_list = []

        self.true_area_fraction = []
        self.pred_area_fraction = []

        self.true_object_count = []
        self.pred_object_count = []

        self.per_image_rows = []

    def update(
        self,
        pred_mask,
        true_mask,
        pred_edge=None,
        true_edge=None,
        image_name=None,
        sample_id=None
    ):

        pred = (
            pred_mask > 0
        ).astype(
            np.uint8
        )

        true = (
            true_mask > 0
        ).astype(
            np.uint8
        )

        (
            tp,
            fp,
            tn,
            fn
        ) = calculate_confusion(
            pred,
            true
        )

        self.tp += tp
        self.fp += fp
        self.tn += tn
        self.fn += fn

        iou_fg = (
            tp
            /
            (
                tp
                + fp
                + fn
                + EPS
            )
        )

        iou_bg = (
            tn
            /
            (
                tn
                + fp
                + fn
                + EPS
            )
        )

        miou = (
            iou_fg
            + iou_bg
        ) / 2.0

        dice = (
            2
            * tp
            /
            (
                2
                * tp
                + fp
                + fn
                + EPS
            )
        )

        precision = (
            tp
            /
            (
                tp
                + fp
                + EPS
            )
        )

        recall = (
            tp
            /
            (
                tp
                + fn
                + EPS
            )
        )

        specificity = (
            tn
            /
            (
                tn
                + fp
                + EPS
            )
        )

        accuracy = (
            tp
            + tn
        ) / (
            tp
            + tn
            + fp
            + fn
            + EPS
        )

        bf1 = boundary_f1_score(
            pred,
            true,
            tolerance=(
                BOUNDARY_TOLERANCE
            )
        )

        biou = boundary_iou_score(
            pred,
            true,
            width=(
                BOUNDARY_TOLERANCE
            )
        )

        (
            hd95,
            assd
        ) = surface_distance_metrics(
            pred,
            true
        )

        self.boundary_f1_list.append(
            bf1
        )

        self.boundary_iou_list.append(
            biou
        )

        self.hd95_list.append(
            hd95
        )

        self.assd_list.append(
            assd
        )

        true_fraction = float(
            true.mean()
        )

        pred_fraction = float(
            pred.mean()
        )

        self.true_area_fraction.append(
            true_fraction
        )

        self.pred_area_fraction.append(
            pred_fraction
        )

        true_count = (
            count_connected_components(
                true
            )
        )

        pred_count = (
            count_connected_components(
                pred
            )
        )

        self.true_object_count.append(
            true_count
        )

        self.pred_object_count.append(
            pred_count
        )

        edge_dice = np.nan
        edge_iou = np.nan
        edge_precision = np.nan
        edge_recall = np.nan
        edge_f1 = np.nan

        if (
            pred_edge is not None
            and true_edge is not None
        ):

            pe = (
                pred_edge > 0
            ).astype(
                np.uint8
            )

            te = (
                true_edge > 0
            ).astype(
                np.uint8
            )

            (
                etp,
                efp,
                etn,
                efn
            ) = calculate_confusion(
                pe,
                te
            )

            self.edge_tp += etp
            self.edge_fp += efp
            self.edge_tn += etn
            self.edge_fn += efn

            edge_iou = (
                etp
                /
                (
                    etp
                    + efp
                    + efn
                    + EPS
                )
            )

            edge_dice = (
                2
                * etp
                /
                (
                    2
                    * etp
                    + efp
                    + efn
                    + EPS
                )
            )

            edge_precision = (
                etp
                /
                (
                    etp
                    + efp
                    + EPS
                )
            )

            edge_recall = (
                etp
                /
                (
                    etp
                    + efn
                    + EPS
                )
            )

            edge_f1 = (
                2
                * edge_precision
                * edge_recall
                /
                (
                    edge_precision
                    + edge_recall
                    + EPS
                )
            )

        if image_name is not None:

            self.per_image_rows.append({

                'Image':
                    image_name,

                'Sample_ID':
                    sample_id,

                'Dice':
                    dice,

                'IoU':
                    iou_fg,

                'IoU_FG':
                    iou_fg,

                'IoU_BG':
                    iou_bg,

                'mIoU':
                    miou,

                'Precision':
                    precision,

                'Recall':
                    recall,

                'Recall_Sensitivity':
                    recall,

                'Specificity':
                    specificity,

                'Accuracy':
                    accuracy,

                'Boundary_F1':
                    bf1,

                'Boundary_IoU':
                    biou,

                'HD95':
                    hd95,

                'ASSD':
                    assd,

                'Edge_Dice':
                    edge_dice,

                'Edge_IoU':
                    edge_iou,

                'Edge_Precision':
                    edge_precision,

                'Edge_Recall':
                    edge_recall,

                'Edge_F1':
                    edge_f1,

                'GT_AreaFraction_percent':
                    true_fraction * 100,

                'Pred_AreaFraction_percent':
                    pred_fraction * 100,

                'AreaFraction_Error_pp':
                    (
                        pred_fraction
                        - true_fraction
                    ) * 100,

                'GT_ObjectCount':
                    true_count,

                'Pred_ObjectCount':
                    pred_count,

                'ObjectCount_Error':
                    (
                        pred_count
                        - true_count
                    )
            })

    def get_metrics(
        self
    ):

        (
            tp,
            fp,
            tn,
            fn
        ) = (
            self.tp,
            self.fp,
            self.tn,
            self.fn
        )

        iou_fg = (
            tp
            /
            (
                tp
                + fp
                + fn
                + EPS
            )
        )

        iou_bg = (
            tn
            /
            (
                tn
                + fp
                + fn
                + EPS
            )
        )

        miou = (
            iou_fg
            + iou_bg
        ) / 2.0

        dice = (
            2
            * tp
            /
            (
                2
                * tp
                + fp
                + fn
                + EPS
            )
        )

        precision = (
            tp
            /
            (
                tp
                + fp
                + EPS
            )
        )

        recall = (
            tp
            /
            (
                tp
                + fn
                + EPS
            )
        )

        specificity = (
            tn
            /
            (
                tn
                + fp
                + EPS
            )
        )

        accuracy = (
            tp
            + tn
        ) / (
            tp
            + tn
            + fp
            + fn
            + EPS
        )

        balanced_accuracy = (
            recall
            + specificity
        ) / 2.0

        mcc_numerator = (
            tp
            * tn
            - fp
            * fn
        )

        mcc_denominator = np.sqrt(
            (
                tp + fp
            )
            *
            (
                tp + fn
            )
            *
            (
                tn + fp
            )
            *
            (
                tn + fn
            )
        )

        mcc = (
            mcc_numerator
            /
            (
                mcc_denominator
                + EPS
            )
        )

        boundary_f1 = (
            float(
                np.mean(
                    self.boundary_f1_list
                )
            )
            if self.boundary_f1_list
            else np.nan
        )

        boundary_iou = (
            float(
                np.mean(
                    self.boundary_iou_list
                )
            )
            if self.boundary_iou_list
            else np.nan
        )

        hd95 = (
            float(
                np.mean(
                    self.hd95_list
                )
            )
            if self.hd95_list
            else np.nan
        )

        assd = (
            float(
                np.mean(
                    self.assd_list
                )
            )
            if self.assd_list
            else np.nan
        )

        (
            etp,
            efp,
            etn,
            efn
        ) = (
            self.edge_tp,
            self.edge_fp,
            self.edge_tn,
            self.edge_fn
        )

        edge_iou = (
            etp
            /
            (
                etp
                + efp
                + efn
                + EPS
            )
        )

        edge_dice = (
            2
            * etp
            /
            (
                2
                * etp
                + efp
                + efn
                + EPS
            )
        )

        edge_precision = (
            etp
            /
            (
                etp
                + efp
                + EPS
            )
        )

        edge_recall = (
            etp
            /
            (
                etp
                + efn
                + EPS
            )
        )

        edge_f1 = (
            2
            * edge_precision
            * edge_recall
            /
            (
                edge_precision
                + edge_recall
                + EPS
            )
        )

        y_true = np.asarray(
            self.true_area_fraction,
            dtype=np.float64
        )

        y_pred = np.asarray(
            self.pred_area_fraction,
            dtype=np.float64
        )

        area_r2 = safe_r2(
            y_true,
            y_pred
        )

        area_rmse_pp = (
            np.sqrt(
                np.mean(
                    (
                        y_pred
                        - y_true
                    ) ** 2
                )
            )
            * 100
        )

        area_mae_pp = (
            np.mean(
                np.abs(
                    y_pred
                    - y_true
                )
            )
            * 100
        )

        valid = (
            y_true > 1e-08
        )

        if np.any(
            valid
        ):

            area_mape = (
                np.mean(
                    np.abs(
                        (
                            y_pred[valid]
                            - y_true[valid]
                        )
                        /
                        y_true[valid]
                    )
                )
                * 100
            )

        else:

            area_mape = (
                np.nan
            )

        true_counts = np.asarray(
            self.true_object_count,
            dtype=np.float64
        )

        pred_counts = np.asarray(
            self.pred_object_count,
            dtype=np.float64
        )

        object_mae = float(
            np.mean(
                np.abs(
                    pred_counts
                    - true_counts
                )
            )
        )

        valid_count = (
            true_counts > 0
        )

        if np.any(
            valid_count
        ):

            object_mape = float(
                np.mean(
                    np.abs(
                        (
                            pred_counts[
                                valid_count
                            ]
                            -
                            true_counts[
                                valid_count
                            ]
                        )
                        /
                        true_counts[
                            valid_count
                        ]
                    )
                )
                * 100
            )

        else:

            object_mape = (
                np.nan
            )

        return {

            'Dice':
                float(dice),

            'Dice_F1':
                float(dice),

            'IoU':
                float(iou_fg),

            'IoU_FG':
                float(iou_fg),

            'IoU_BG':
                float(iou_bg),

            'mIoU':
                float(miou),

            'Precision':
                float(precision),

            'Recall':
                float(recall),

            'Recall_Sensitivity':
                float(recall),

            'Specificity':
                float(specificity),

            'Accuracy':
                float(accuracy),

            'Balanced_Accuracy':
                float(
                    balanced_accuracy
                ),

            'MCC':
                float(mcc),

            'Boundary_F1':
                float(boundary_f1),

            'Boundary_IoU':
                float(boundary_iou),

            'HD95':
                float(hd95),

            'ASSD':
                float(assd),

            'Edge_Dice':
                float(edge_dice),

            'Edge_IoU':
                float(edge_iou),

            'Edge_Precision':
                float(edge_precision),

            'Edge_Recall':
                float(edge_recall),

            'Edge_F1':
                float(edge_f1),

            'AreaFraction_R2':
                float(area_r2),

            'AreaFraction_RMSE_pp':
                float(area_rmse_pp),

            'AreaFraction_MAE_pp':
                float(area_mae_pp),

            'AreaFraction_MAPE_percent':
                float(area_mape),

            'ObjectCount_MAE':
                float(object_mae),

            'ObjectCount_MAPE_percent':
                float(object_mape)
        }


# ============================================================
# 13. TTA
# ============================================================

def predict_with_tta(
    model,
    imgs
):

    pred_orig = model(
        imgs
    )

    if not USE_TTA:

        return pred_orig

    imgs_h = torch.flip(
        imgs,
        dims=[3]
    )

    pred_h = torch.flip(
        model(
            imgs_h
        ),
        dims=[3]
    )

    imgs_v = torch.flip(
        imgs,
        dims=[2]
    )

    pred_v = torch.flip(
        model(
            imgs_v
        ),
        dims=[2]
    )

    return (
        pred_orig
        + pred_h
        + pred_v
    ) / 3.0


# ============================================================
# 14. Prediction post-processing
# ============================================================

def logits_to_final_masks(
    preds
):

    mask_prob = torch.sigmoid(
        preds[:, 0]
    )

    pred_bin = (
        mask_prob
        > PRED_THRESHOLD
    ).cpu().numpy().astype(
        np.uint8
    ) * 255

    refined_list = [
        MorphologyProcessor.process(
            pred_bin[i]
        )
        for i in range(
            pred_bin.shape[0]
        )
    ]

    edge_eval_list = []

    for refined in refined_list:

        pred_mask = (
            refined
            // 255
        ).astype(
            np.uint8
        )

        pred_edge = mask_to_eval_edge(
            pred_mask
        )

        edge_eval_list.append(
            pred_edge
        )

    edge_eval_bin = np.stack(
        edge_eval_list,
        axis=0
    )

    return (
        pred_bin,
        refined_list,
        mask_prob,
        edge_eval_bin
    )


# ============================================================
# 15. Model information + FLOPs
# ============================================================

def calculate_model_flops(
    model,
    input_size=(400, 400),
    in_channels=3
):

    """
    Calculate FLOPs using fvcore.

    Calculation condition:
        Input shape:
        1 x 3 x 400 x 400

        One standard forward pass only.

    Not included:
        TTA
        Thresholding
        Morphological post-processing
        Evaluation-only edge extraction
    """

    if FlopCountAnalysis is None:

        print(
            '\n'
            + '=' * 70
        )

        print(
            '[WARNING] fvcore is not installed.'
        )

        print(
            'FLOPs cannot be calculated.'
        )

        print(
            'Install it with:'
        )

        print(
            'pip install fvcore'
        )

        print(
            '=' * 70
        )

        return (
            np.nan,
            np.nan
        )

    was_training = (
        model.training
    )

    model.eval()

    dummy_input = torch.randn(
        1,
        in_channels,
        input_size[0],
        input_size[1],
        device=DEVICE
    )

    try:

        with torch.no_grad():

            flop_analyzer = (
                FlopCountAnalysis(
                    model,
                    dummy_input
                )
            )

            flop_analyzer.unsupported_ops_warnings(
                False
            )

            flop_analyzer.uncalled_modules_warnings(
                False
            )

            total_flops = float(
                flop_analyzer.total()
            )

            unsupported_ops = (
                flop_analyzer.unsupported_ops()
            )

        if unsupported_ops:

            print(
                '\n[WARNING] '
                'fvcore found unsupported operators:'
            )

            for (
                op_name,
                op_count
            ) in unsupported_ops.items():

                print(
                    f'  {op_name:<30s}: '
                    f'{op_count}'
                )

            print(
                'Unsupported operators are not '
                'included in reported FLOPs.'
            )

        gflops = (
            total_flops
            / 1e9
        )

    except Exception as e:

        print(
            '\n'
            + '=' * 70
        )

        print(
            '[WARNING] FLOPs calculation failed.'
        )

        print(
            f'Reason: {e}'
        )

        print(
            'Training will continue normally.'
        )

        print(
            '=' * 70
        )

        total_flops = (
            np.nan
        )

        gflops = (
            np.nan
        )

    if was_training:

        model.train()

    return (
        total_flops,
        gflops
    )


def print_model_information(
    model
):

    total_params = sum(
        p.numel()
        for p
        in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p
        in model.parameters()
        if p.requires_grad
    )

    model_size_mb = (
        total_params
        * 4
        / 1024
        / 1024
    )

    (
        total_flops,
        gflops
    ) = calculate_model_flops(
        model,
        input_size=INPUT_SIZE,
        in_channels=3
    )

    print(
        '\n'
        + '=' * 70
    )

    print(
        'MODEL INFORMATION'
    )

    print(
        '=' * 70
    )

    print(
        'Model                : '
        'nnU-Net-style 2D PlainConvUNet'
    )

    print(
        f'Base channels        : '
        f'{BASE_CHANNELS}'
    )

    print(
        'Encoder channels     : '
        '32-64-128-256-512-1024'
    )

    print(
        'Attention module     : NONE'
    )

    print(
        'Edge training branch : NONE'
    )

    print(
        'Training loss        : MASK ONLY'
    )

    print(
        f'Total parameters     : '
        f'{total_params:,}'
    )

    print(
        f'Trainable parameters : '
        f'{trainable_params:,}'
    )

    print(
        f'Approx. FP32 size    : '
        f'{model_size_mb:.2f} MB'
    )

    if np.isfinite(
        total_flops
    ):

        print(
            f'Total FLOPs          : '
            f'{total_flops:,.0f}'
        )

        print(
            f'GFLOPs               : '
            f'{gflops:.4f} G'
        )

    else:

        print(
            'Total FLOPs          : N/A'
        )

        print(
            'GFLOPs               : N/A'
        )

    print(
        'FLOPs input          : '
        '1 x 3 x 400 x 400'
    )

    print(
        'FLOPs method         : '
        'fvcore'
    )

    print(
        'TTA included         : NO'
    )

    print(
        'Post-processing      : NOT INCLUDED'
    )

    print(
        f'Device               : '
        f'{DEVICE}'
    )

    print(
        '=' * 70
    )

    return {

        'Parameters':
            total_params,

        'Trainable_parameters':
            trainable_params,

        'FP32_Model_Size_MB':
            model_size_mb,

        'FLOPs':
            float(
                total_flops
            ),

        'GFLOPs':
            float(
                gflops
            )
    }


# ============================================================
# 16. Visualization
# ============================================================

def save_test_visualization(
    image_tensor,
    true_mask,
    pred_mask,
    image_name,
    output_dir
):

    img_np = (
        image_tensor
        .cpu()
        .permute(
            1,
            2,
            0
        )
        .numpy()
    )

    img_np = np.clip(
        img_np * 255,
        0,
        255
    ).astype(
        np.uint8
    )

    true_mask = (
        true_mask > 0
    ).astype(
        np.uint8
    )

    pred_mask = (
        pred_mask > 0
    ).astype(
        np.uint8
    )

    stem = os.path.splitext(
        image_name
    )[0]

    cv2.imwrite(
        os.path.join(
            output_dir,
            stem + '_gt.png'
        ),
        true_mask * 255
    )

    cv2.imwrite(
        os.path.join(
            output_dir,
            stem + '_pred.png'
        ),
        pred_mask * 255
    )

    gt_contours, _ = (
        cv2.findContours(
            true_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
    )

    pred_contours, _ = (
        cv2.findContours(
            pred_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
    )

    overlay_bgr = cv2.cvtColor(
        img_np.copy(),
        cv2.COLOR_RGB2BGR
    )

    cv2.drawContours(
        overlay_bgr,
        gt_contours,
        -1,
        (0, 255, 0),
        1
    )

    cv2.drawContours(
        overlay_bgr,
        pred_contours,
        -1,
        (0, 0, 255),
        1
    )

    cv2.imwrite(
        os.path.join(
            output_dir,
            stem + '_overlay.jpg'
        ),
        overlay_bgr
    )


# ============================================================
# 17. Metric printing
# ============================================================

def print_metric_block(
    split_name,
    metrics
):

    print(
        f'\n[{split_name}] '
        'REGION METRICS'
    )

    print(
        f"Dice:{metrics['Dice']:.4f} | "
        f"IoU:{metrics['IoU']:.4f} | "
        f"mIoU:{metrics['mIoU']:.4f} | "
        f"Precision:{metrics['Precision']:.4f} | "
        f"Recall:{metrics['Recall']:.4f} | "
        f"Specificity:{metrics['Specificity']:.4f} | "
        f"Accuracy:{metrics['Accuracy']:.4f} | "
        f"MCC:{metrics['MCC']:.4f}"
    )

    print(
        f'[{split_name}] '
        'MASK BOUNDARY METRICS'
    )

    print(
        f"BoundaryF1:"
        f"{metrics['Boundary_F1']:.4f} | "
        f"BoundaryIoU:"
        f"{metrics['Boundary_IoU']:.4f} | "
        f"HD95:"
        f"{metrics['HD95']:.4f} | "
        f"ASSD:"
        f"{metrics['ASSD']:.4f}"
    )

    print(
        f'[{split_name}] '
        'EDGE METRICS '
        '(MASK-DERIVED, EVALUATION ONLY)'
    )

    print(
        f"EdgeDice:"
        f"{metrics['Edge_Dice']:.4f} | "
        f"EdgeIoU:"
        f"{metrics['Edge_IoU']:.4f} | "
        f"EdgePrecision:"
        f"{metrics['Edge_Precision']:.4f} | "
        f"EdgeRecall:"
        f"{metrics['Edge_Recall']:.4f} | "
        f"EdgeF1:"
        f"{metrics['Edge_F1']:.4f}"
    )


# ============================================================
# 18. Generic evaluation
# ============================================================

def evaluate_metrics_only(
    model,
    loader
):

    model.eval()

    evaluator = (
        SegmentationEvaluator()
    )

    with torch.no_grad():

        for batch in loader:

            imgs = batch[0].to(
                DEVICE
            )

            labels = batch[1].to(
                DEVICE
            )

            preds = predict_with_tta(
                model,
                imgs
            )

            (
                _,
                refined_masks,
                _,
                edge_eval_bin
            ) = logits_to_final_masks(
                preds
            )

            true_mask_batch = (
                labels[:, 0]
                .cpu()
                .numpy()
            )

            true_edge_batch = (
                labels[:, 1]
                .cpu()
                .numpy()
            )

            for i in range(
                imgs.shape[0]
            ):

                pred_mask = (
                    refined_masks[i]
                    // 255
                ).astype(
                    np.uint8
                )

                true_mask = (
                    true_mask_batch[i]
                    > 0.5
                ).astype(
                    np.uint8
                )

                pred_edge = (
                    edge_eval_bin[i]
                    .astype(
                        np.uint8
                    )
                )

                true_edge = (
                    true_edge_batch[i]
                    > 0.5
                ).astype(
                    np.uint8
                )

                evaluator.update(
                    pred_mask,
                    true_mask,
                    pred_edge=pred_edge,
                    true_edge=true_edge
                )

    return (
        evaluator.get_metrics()
    )


# ============================================================
# 19. Final test
# ============================================================

def evaluate_test_set(
    model,
    test_loader,
    model_info
):

    model.eval()

    evaluator = (
        SegmentationEvaluator()
    )

    inference_times = []

    with torch.no_grad():

        for (
            imgs,
            labels,
            image_names,
            sample_ids
        ) in test_loader:

            imgs = imgs.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            if torch.cuda.is_available():

                torch.cuda.synchronize()

            start_time = (
                time.perf_counter()
            )

            preds = predict_with_tta(
                model,
                imgs
            )

            if torch.cuda.is_available():

                torch.cuda.synchronize()

            elapsed = (
                time.perf_counter()
                - start_time
            )

            per_image_time = (
                elapsed
                / imgs.shape[0]
            )

            inference_times.extend(
                [per_image_time]
                * imgs.shape[0]
            )

            (
                pred_bin,
                refined_masks,
                mask_prob,
                edge_eval_bin
            ) = logits_to_final_masks(
                preds
            )

            true_mask_batch = (
                labels[:, 0]
                .cpu()
                .numpy()
            )

            true_edge_batch = (
                labels[:, 1]
                .cpu()
                .numpy()
            )

            for i in range(
                imgs.shape[0]
            ):

                true_mask = (
                    true_mask_batch[i]
                    > 0.5
                ).astype(
                    np.uint8
                )

                true_edge = (
                    true_edge_batch[i]
                    > 0.5
                ).astype(
                    np.uint8
                )

                pred_mask = (
                    refined_masks[i]
                    // 255
                ).astype(
                    np.uint8
                )

                pred_edge = (
                    edge_eval_bin[i]
                    .astype(
                        np.uint8
                    )
                )

                evaluator.update(
                    pred_mask,
                    true_mask,
                    pred_edge=pred_edge,
                    true_edge=true_edge,
                    image_name=(
                        image_names[i]
                    ),
                    sample_id=(
                        sample_ids[i]
                    )
                )

                save_test_visualization(
                    imgs[i],
                    true_mask,
                    pred_mask,
                    image_names[i],
                    TEST_VIS_DIR
                )

                stem = os.path.splitext(
                    image_names[i]
                )[0]

                cv2.imwrite(
                    os.path.join(
                        TEST_VIS_DIR,
                        stem
                        + '_edge_eval_only.png'
                    ),
                    pred_edge * 255
                )

    metrics = (
        evaluator.get_metrics()
    )

    mean_inference_ms = (
        np.mean(
            inference_times
        )
        * 1000
    )

    fps = (
        1000.0
        /
        (
            mean_inference_ms
            + EPS
        )
    )

    metrics[
        'Inference_ms_per_image'
    ] = float(
        mean_inference_ms
    )

    metrics[
        'FPS'
    ] = float(
        fps
    )

    metrics.update(
        model_info
    )

    per_image_df = pd.DataFrame(
        evaluator.per_image_rows
    )

    per_image_df.to_csv(
        TEST_PER_IMAGE_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    pd.DataFrame(
        [metrics]
    ).to_csv(
        TEST_METRICS_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    json_metrics = {

        k:
            v.item()
            if isinstance(
                v,
                (
                    np.floating,
                    np.integer
                )
            )
            else v

        for k, v
        in metrics.items()
    }

    with open(
        TEST_JSON_PATH,
        'w',
        encoding='utf-8'
    ) as f:

        json.dump(
            json_metrics,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(
        '\n'
        + '=' * 70
    )

    print(
        'FINAL INDEPENDENT TEST RESULTS'
    )

    print(
        '=' * 70
    )

    print_metric_block(
        'TEST',
        metrics
    )

    print(
        '\nOther metrics:'
    )

    excluded_metrics = [

        'Dice',
        'IoU',
        'mIoU',
        'Precision',
        'Recall',
        'Specificity',
        'Accuracy',
        'MCC',

        'Boundary_F1',
        'Boundary_IoU',
        'HD95',
        'ASSD',

        'Edge_Dice',
        'Edge_IoU',
        'Edge_Precision',
        'Edge_Recall',
        'Edge_F1'
    ]

    for (
        key,
        value
    ) in metrics.items():

        if key in excluded_metrics:

            continue

        if isinstance(
            value,
            (
                float,
                np.floating
            )
        ):

            print(
                f'{key:<32s}: '
                f'{value:.6f}'
            )

        else:

            print(
                f'{key:<32s}: '
                f'{value}'
            )

    print(
        '=' * 70
    )

    return (
        metrics,
        per_image_df
    )


# 20. Cross-validation statistics helpers
# ============================================================

def make_fold_paths(
    fold_idx,
    base_checkpoint_path
):

    fold_dir = os.path.join(
        CV_MODEL_DIR,
        f'fold_{fold_idx}'
    )

    vis_dir = os.path.join(
        fold_dir,
        'feature_vis'
    )

    test_vis_dir = os.path.join(
        fold_dir,
        'test_vis'
    )

    os.makedirs(
        fold_dir,
        exist_ok=True
    )

    os.makedirs(
        vis_dir,
        exist_ok=True
    )

    os.makedirs(
        test_vis_dir,
        exist_ok=True
    )

    checkpoint_name = os.path.basename(
        base_checkpoint_path
    )

    return {
        'fold_dir': fold_dir,
        'vis_dir': vis_dir,
        'test_vis_dir': test_vis_dir,
        'checkpoint': os.path.join(
            fold_dir,
            checkpoint_name
        ),
        'log': os.path.join(
            fold_dir,
            'training_log_nnunet.csv'
        ),
        'test_metrics': os.path.join(
            fold_dir,
            'test_metrics_summary_nnunet.csv'
        ),
        'test_per_image': os.path.join(
            fold_dir,
            'test_metrics_per_image_nnunet.csv'
        ),
        'test_json': os.path.join(
            fold_dir,
            'test_metrics_summary_nnunet.json'
        ),
        'all_splits_metrics': os.path.join(
            fold_dir,
            'final_metrics_train_val_test_nnunet.csv'
        ),
        'all_splits_json': os.path.join(
            fold_dir,
            'final_metrics_train_val_test_nnunet.json'
        )
    }


def aggregate_oof_per_specimen(
    oof_per_image_df
):

    if oof_per_image_df.empty:

        raise RuntimeError(
            'OOF per-image table is empty.'
        )

    numeric_columns = [
        c
        for c in oof_per_image_df.columns
        if (
            c not in [
                'Fold',
                'Model',
                'Image',
                'Sample_ID'
            ]
            and pd.api.types.is_numeric_dtype(
                oof_per_image_df[c]
            )
        )
    ]

    metric_df = (
        oof_per_image_df
        .groupby(
            'Sample_ID',
            as_index=False
        )[numeric_columns]
        .mean()
    )

    fold_map = (
        oof_per_image_df
        .groupby('Sample_ID')['Fold']
        .first()
        .to_dict()
    )

    image_count_map = (
        oof_per_image_df
        .groupby('Sample_ID')
        .size()
        .to_dict()
    )

    metric_df.insert(
        0,
        'Model',
        MODEL_NAME
    )

    metric_df.insert(
        1,
        'Fold',
        metric_df['Sample_ID']
        .map(fold_map)
        .astype(int)
    )

    metric_df.insert(
        3,
        'Image_Count',
        metric_df['Sample_ID']
        .map(image_count_map)
        .astype(int)
    )

    return metric_df


def bootstrap_mean_ci(
    values,
    alpha=0.05,
    n_bootstrap=5000,
    seed=42
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    values = values[
        np.isfinite(values)
    ]

    if values.size == 0:

        return (
            np.nan,
            np.nan,
            np.nan,
            np.nan
        )

    mean_value = float(
        np.mean(values)
    )

    sd_value = float(
        np.std(
            values,
            ddof=1
        )
    ) if values.size > 1 else 0.0

    rng = np.random.default_rng(
        seed
    )

    n = values.size

    bootstrap_means = np.empty(
        n_bootstrap,
        dtype=np.float64
    )

    for i in range(n_bootstrap):

        indices = rng.integers(
            0,
            n,
            size=n
        )

        bootstrap_means[i] = np.mean(
            values[indices]
        )

    low = float(
        np.percentile(
            bootstrap_means,
            100.0 * alpha / 2.0
        )
    )

    high = float(
        np.percentile(
            bootstrap_means,
            100.0 * (1.0 - alpha / 2.0)
        )
    )

    return (
        mean_value,
        sd_value,
        low,
        high
    )


def bootstrap_paired_difference_ci(
    differences,
    alpha=0.05,
    n_bootstrap=5000,
    seed=42
):

    differences = np.asarray(
        differences,
        dtype=np.float64
    )

    differences = differences[
        np.isfinite(differences)
    ]

    if differences.size == 0:

        return (
            np.nan,
            np.nan,
            np.nan
        )

    observed = float(
        np.mean(
            differences
        )
    )

    rng = np.random.default_rng(
        seed
    )

    n = differences.size

    bootstrap_means = np.empty(
        n_bootstrap,
        dtype=np.float64
    )

    for i in range(n_bootstrap):

        indices = rng.integers(
            0,
            n,
            size=n
        )

        bootstrap_means[i] = np.mean(
            differences[indices]
        )

    low = float(
        np.percentile(
            bootstrap_means,
            100.0 * alpha / 2.0
        )
    )

    high = float(
        np.percentile(
            bootstrap_means,
            100.0 * (1.0 - alpha / 2.0)
        )
    )

    return (
        observed,
        low,
        high
    )


def paired_signflip_permutation_pvalue(
    differences,
    n_permutations=50000,
    seed=42
):

    differences = np.asarray(
        differences,
        dtype=np.float64
    )

    differences = differences[
        np.isfinite(differences)
    ]

    if differences.size == 0:

        return np.nan

    if np.allclose(
        differences,
        0.0
    ):

        return 1.0

    observed = abs(
        np.mean(
            differences
        )
    )

    rng = np.random.default_rng(
        seed
    )

    exceed_count = 0
    chunk_size = 5000
    completed = 0

    while completed < n_permutations:

        current = min(
            chunk_size,
            n_permutations - completed
        )

        signs = rng.choice(
            np.array([-1.0, 1.0]),
            size=(current, differences.size)
        )

        permuted_means = np.mean(
            signs * differences,
            axis=1
        )

        exceed_count += int(
            np.sum(
                np.abs(permuted_means)
                >= observed
            )
        )

        completed += current

    return float(
        (
            exceed_count + 1
        )
        /
        (
            n_permutations + 1
        )
    )


def paired_statistical_test(
    current_values,
    reference_values,
    seed=42
):

    current_values = np.asarray(
        current_values,
        dtype=np.float64
    )

    reference_values = np.asarray(
        reference_values,
        dtype=np.float64
    )

    valid = (
        np.isfinite(current_values)
        & np.isfinite(reference_values)
    )

    current_values = current_values[valid]
    reference_values = reference_values[valid]

    differences = np.round(
        current_values
        - reference_values,
        decimals=12
    )

    if differences.size == 0:

        return {
            'n_pairs': 0,
            'test_method': 'Not available',
            'statistic': np.nan,
            'p_value': np.nan,
            'mean_difference': np.nan,
            'ci95_low': np.nan,
            'ci95_high': np.nan
        }

    (
        mean_difference,
        ci95_low,
        ci95_high
    ) = bootstrap_paired_difference_ci(
        differences,
        alpha=CV_ALPHA,
        n_bootstrap=CV_BOOTSTRAP_REPEATS,
        seed=seed
    )

    if np.allclose(
        differences,
        0.0
    ):

        return {
            'n_pairs': int(differences.size),
            'test_method': 'Wilcoxon signed-rank',
            'statistic': 0.0,
            'p_value': 1.0,
            'mean_difference': mean_difference,
            'ci95_low': ci95_low,
            'ci95_high': ci95_high
        }

    if wilcoxon is not None:

        try:

            result = wilcoxon(
                differences,
                zero_method='wilcox',
                alternative='two-sided',
                method='auto'
            )

            statistic = float(
                result.statistic
            )

            p_value = float(
                result.pvalue
            )

            method_name = (
                'Wilcoxon signed-rank'
            )

        except Exception:

            statistic = np.nan
            p_value = (
                paired_signflip_permutation_pvalue(
                    differences,
                    n_permutations=(
                        CV_PERMUTATION_REPEATS
                    ),
                    seed=seed
                )
            )

            method_name = (
                'Paired sign-flip permutation'
            )

    else:

        statistic = np.nan
        p_value = (
            paired_signflip_permutation_pvalue(
                differences,
                n_permutations=(
                    CV_PERMUTATION_REPEATS
                ),
                seed=seed
            )
        )

        method_name = (
            'Paired sign-flip permutation'
        )

    return {
        'n_pairs': int(differences.size),
        'test_method': method_name,
        'statistic': statistic,
        'p_value': p_value,
        'mean_difference': mean_difference,
        'ci95_low': ci95_low,
        'ci95_high': ci95_high
    }


def holm_adjust_pvalues(
    p_values
):

    p_values = np.asarray(
        p_values,
        dtype=np.float64
    )

    adjusted = np.full_like(
        p_values,
        np.nan,
        dtype=np.float64
    )

    valid_indices = np.where(
        np.isfinite(p_values)
    )[0]

    if valid_indices.size == 0:

        return adjusted

    valid_p = p_values[
        valid_indices
    ]

    order = np.argsort(
        valid_p
    )

    m = len(valid_p)
    running_max = 0.0

    for rank, ordered_pos in enumerate(
        order
    ):

        raw = valid_p[
            ordered_pos
        ]

        corrected = min(
            1.0,
            (
                m - rank
            )
            * raw
        )

        corrected = max(
            corrected,
            running_max
        )

        running_max = corrected

        adjusted[
            valid_indices[
                ordered_pos
            ]
        ] = corrected

    return adjusted


def build_cv_confidence_interval_tables(
    specimen_df
):

    rows = []

    for metric in PRIMARY_STAT_METRICS:

        if metric not in specimen_df.columns:

            continue

        values = specimen_df[
            metric
        ].to_numpy(
            dtype=np.float64
        )

        (
            mean_value,
            sd_value,
            ci_low,
            ci_high
        ) = bootstrap_mean_ci(
            values,
            alpha=CV_ALPHA,
            n_bootstrap=(
                CV_BOOTSTRAP_REPEATS
            ),
            seed=(
                SEED
                + sum(
                    ord(ch)
                    for ch in metric
                )
            )
        )

        rows.append({
            'Model': MODEL_NAME,
            'Metric': metric,
            'N_specimens': int(
                np.isfinite(values).sum()
            ),
            'Mean': mean_value,
            'SD': sd_value,
            'CI95_Low': ci_low,
            'CI95_High': ci_high,
            'Mean_SD': (
                f'{mean_value:.4f} ± '
                f'{sd_value:.4f}'
            ),
            'CI95': (
                f'[{ci_low:.4f}, '
                f'{ci_high:.4f}]'
            )
        })

    ci_df = pd.DataFrame(
        rows
    )

    ci_df.to_csv(
        CV_CI_RESULTS_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    paper_row = {
        'Model': MODEL_NAME
    }

    for _, row in ci_df.iterrows():

        metric = row['Metric']

        paper_row[
            metric
        ] = (
            f"{row['Mean']:.4f} ± "
            f"{row['SD']:.4f}"
        )

        paper_row[
            metric + '_95CI'
        ] = (
            f"[{row['CI95_Low']:.4f}, "
            f"{row['CI95_High']:.4f}]"
        )

    paper_df = pd.DataFrame(
        [paper_row]
    )

    paper_df.to_csv(
        CV_PAPER_TABLE_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    print(
        '\n'
        + '=' * 100
    )

    print(
        'SPECIMEN-LEVEL 5-FOLD CV: MEAN ± SD AND 95% CI'
    )

    print(
        '=' * 100
    )

    print(
        ci_df.to_string(
            index=False
        )
    )

    print(
        '=' * 100
    )

    return (
        ci_df,
        paper_df
    )


def discover_reference_oof_files():

    pattern = os.path.join(
        CV_ROOT_DIR,
        '*',
        '*_cv_oof_per_specimen.csv'
    )

    files = sorted(
        glob.glob(
            pattern
        )
    )

    own_path = os.path.abspath(
        CV_OOF_PER_SPECIMEN_PATH
    )

    return [
        path
        for path in files
        if os.path.abspath(path) != own_path
    ]


def run_paired_significance_comparisons():

    if not os.path.exists(
        CV_OOF_PER_SPECIMEN_PATH
    ):

        print(
            '[STAT] Current-model specimen OOF file not found: '
            f'{CV_OOF_PER_SPECIMEN_PATH}'
        )

        return pd.DataFrame()

    current_df = pd.read_csv(
        CV_OOF_PER_SPECIMEN_PATH
    )

    reference_files = (
        discover_reference_oof_files()
    )

    rows = []

    for reference_path in reference_files:

        reference_df = pd.read_csv(
            reference_path
        )

        if 'Sample_ID' not in reference_df.columns:

            continue

        reference_model = (
            str(reference_df['Model'].iloc[0])
            if (
                'Model' in reference_df.columns
                and len(reference_df) > 0
            )
            else os.path.basename(
                reference_path
            )
        )

        merge_columns_current = [
            'Sample_ID',
            'Fold'
        ] + [
            metric
            for metric in PRIMARY_STAT_METRICS
            if metric in current_df.columns
        ]

        merge_columns_reference = [
            'Sample_ID',
            'Fold'
        ] + [
            metric
            for metric in PRIMARY_STAT_METRICS
            if metric in reference_df.columns
        ]

        merged = current_df[
            merge_columns_current
        ].merge(
            reference_df[
                merge_columns_reference
            ],
            on='Sample_ID',
            how='inner',
            suffixes=(
                '_Current',
                '_Reference'
            )
        )

        if merged.empty:

            continue

        if (
            'Fold_Current' in merged.columns
            and 'Fold_Reference' in merged.columns
            and not np.array_equal(
                merged['Fold_Current'].to_numpy(),
                merged['Fold_Reference'].to_numpy()
            )
        ):

            print(
                '[STAT WARNING] Skip '
                f'{reference_model}: OOF fold assignments '
                'do not match the shared split plan.'
            )

            continue

        for metric in PRIMARY_STAT_METRICS:

            current_col = (
                metric + '_Current'
            )

            reference_col = (
                metric + '_Reference'
            )

            if (
                current_col not in merged.columns
                or reference_col not in merged.columns
            ):

                continue

            stat = paired_statistical_test(
                merged[current_col].to_numpy(),
                merged[reference_col].to_numpy(),
                seed=(
                    SEED
                    + len(rows)
                    + 5000
                )
            )

            rows.append({
                'Current_Model': MODEL_NAME,
                'Reference_Model': reference_model,
                'Metric': metric,
                'N_Paired_Specimens': stat['n_pairs'],
                'Mean_Current': float(
                    np.nanmean(
                        merged[current_col]
                    )
                ),
                'Mean_Reference': float(
                    np.nanmean(
                        merged[reference_col]
                    )
                ),
                'Mean_Difference_Current_minus_Reference': (
                    stat['mean_difference']
                ),
                'Difference_95CI_Low': stat['ci95_low'],
                'Difference_95CI_High': stat['ci95_high'],
                'Test_Method': stat['test_method'],
                'Test_Statistic': stat['statistic'],
                'P_Value_Raw': stat['p_value']
            })

    significance_df = pd.DataFrame(
        rows
    )

    if significance_df.empty:

        empty_columns = [
            'Current_Model',
            'Reference_Model',
            'Metric',
            'N_Paired_Specimens',
            'Mean_Current',
            'Mean_Reference',
            'Mean_Difference_Current_minus_Reference',
            'Difference_95CI_Low',
            'Difference_95CI_High',
            'Test_Method',
            'Test_Statistic',
            'P_Value_Raw',
            'P_Value_Holm',
            'Significant_Holm_0.05'
        ]

        significance_df = pd.DataFrame(
            columns=empty_columns
        )

        significance_df.to_csv(
            CV_SIGNIFICANCE_PATH,
            index=False,
            encoding='utf-8-sig'
        )

        with open(
            CV_SIGNIFICANCE_JSON_PATH,
            'w',
            encoding='utf-8'
        ) as f:

            json.dump(
                [],
                f,
                indent=4,
                ensure_ascii=False
            )

        print(
            '\n[STAT] No other model specimen-level OOF files '
            'were found yet.'
        )

        print(
            '[STAT] After the baseline models are run with the '
            'same shared 5-fold plan, execute this script with '
            '--stats-only to generate paired significance results.'
        )

        return significance_df

    significance_df[
        'P_Value_Holm'
    ] = holm_adjust_pvalues(
        significance_df[
            'P_Value_Raw'
        ].to_numpy(
            dtype=np.float64
        )
    )

    significance_df[
        'Significant_Holm_0.05'
    ] = (
        significance_df[
            'P_Value_Holm'
        ] < CV_ALPHA
    )

    significance_df.to_csv(
        CV_SIGNIFICANCE_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    json_rows = []

    for row in significance_df.to_dict(
        orient='records'
    ):

        clean_row = {}

        for key, value in row.items():

            if isinstance(
                value,
                (
                    np.floating,
                    np.integer
                )
            ):

                value = value.item()

            clean_row[key] = value

        json_rows.append(
            clean_row
        )

    with open(
        CV_SIGNIFICANCE_JSON_PATH,
        'w',
        encoding='utf-8'
    ) as f:

        json.dump(
            json_rows,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(
        '\n'
        + '=' * 120
    )

    print(
        'PAIRED SPECIMEN-LEVEL STATISTICAL SIGNIFICANCE'
    )

    print(
        '=' * 120
    )

    print(
        significance_df.to_string(
            index=False
        )
    )

    print(
        '=' * 120
    )

    return significance_df


# ============================================================


# ============================================================
# 21. One-fold training
# ============================================================

def train_one_fold(
    train_records,
    val_records,
    test_records,
    fold_idx,
    fold_paths,
    epochs=40,
    lr=3e-4,
    batch_size=4
):

    global VIS_DIR
    global TEST_VIS_DIR
    global LOG_PATH
    global SPLIT_MANIFEST_PATH
    global TEST_METRICS_PATH
    global TEST_PER_IMAGE_PATH
    global TEST_JSON_PATH
    global ALL_SPLITS_METRICS_PATH
    global ALL_SPLITS_JSON_PATH

    set_seed(
        SEED + fold_idx
    )

    VIS_DIR = fold_paths['vis_dir']
    TEST_VIS_DIR = fold_paths['test_vis_dir']
    LOG_PATH = fold_paths['log']
    SPLIT_MANIFEST_PATH = CV_SPLIT_MANIFEST_PATH
    TEST_METRICS_PATH = fold_paths['test_metrics']
    TEST_PER_IMAGE_PATH = fold_paths['test_per_image']
    TEST_JSON_PATH = fold_paths['test_json']
    ALL_SPLITS_METRICS_PATH = fold_paths['all_splits_metrics']
    ALL_SPLITS_JSON_PATH = fold_paths['all_splits_json']
    save_path = fold_paths['checkpoint']

    print(
        '\n'
        + '#' * 110
    )

    print(
        f'5-FOLD CV - FOLD {fold_idx}/{CV_FOLDS}'
    )

    print(
        '#' * 110
    )

    print(
        '[INIT] '
        'nnU-Net-style 2D PlainConvUNet Training'
    )

    print(
        'Architecture = '
        'nnU-Net-style 2D PlainConvUNet '
        '(32-64-128-256-512-1024)'
    )

    print(
        'Attention = NONE'
    )

    print(
        'Edge Training Branch = NONE'
    )

    print(
        'Training Loss = '
        '0.6×Mask BCE + 1.2×Mask Dice'
    )

    print(
        f'Gradient Clipping = '
        f'{GRAD_CLIP_MAX_NORM:.2f}'
    )

    print(
        'Edge metrics = '
        'MASK-DERIVED, EVALUATION ONLY'
    )


    train_virtual_size = max(
        TRAIN_SAMPLES_PER_EPOCH,
        len(train_records)
    )

    train_ds = SegmentationDataset(
        train_records,
        is_train=True,
        virtual_size=(
            train_virtual_size
        ),
        return_meta=False,
        return_edge_gt=False
    )

    train_eval_ds = (
        SegmentationDataset(
            train_records,
            is_train=False,
            virtual_size=None,
            return_meta=False,
            return_edge_gt=True
        )
    )

    val_ds = SegmentationDataset(
        val_records,
        is_train=False,
        virtual_size=None,
        return_meta=False,
        return_edge_gt=True
    )

    test_ds = SegmentationDataset(
        test_records,
        is_train=False,
        virtual_size=None,
        return_meta=True,
        return_edge_gt=True
    )

    pin_memory = (
        DEVICE.type
        == 'cuda'
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory
    )

    train_eval_loader = DataLoader(
        train_eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory
    )

    augmentation_factor = (
        train_virtual_size
        /
        len(train_records)
    )

    print(
        '\n'
        + '=' * 70
    )

    print(
        'ONLINE AUGMENTATION'
    )

    print(
        '=' * 70
    )

    print(
        f'Original training images          : '
        f'{len(train_records)}'
    )

    print(
        f'Training samples per epoch        : '
        f'{len(train_ds)}'
    )

    print(
        f'Equivalent augmentation factor    : '
        f'{augmentation_factor:.2f} x'
    )

    print(
        f'Validation images                 : '
        f'{len(val_ds)}'
    )

    print(
        f'Independent test images           : '
        f'{len(test_ds)}'
    )

    print(
        f'Training batches per epoch        : '
        f'{len(train_loader)}'
    )

    print(
        f'Total training instances over '
        f'{epochs} epochs : '
        f'{len(train_ds) * epochs}'
    )

    print(
        '=' * 70
    )

    model = NNUNet2D(
        in_channels=3,
        base_c=BASE_CHANNELS
    ).to(
        DEVICE
    )

    model_info = (
        print_model_information(
            model
        )
    )

    criterion = MaskLoss().to(
        DEVICE
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.0001
    )

    scheduler = (
        optim.lr_scheduler
        .ReduceLROnPlateau(
            optimizer,
            mode='max',
            patience=8,
            factor=0.5
        )
    )

    best_selection_score = -1.0

    best_iou_fg = -1.0

    best_boundary_iou = -1.0

    best_epoch = -1

    history = []

    training_start_time = (
        time.time()
    )

    for epoch in range(
        epochs
    ):

        epoch_start_time = (
            time.time()
        )

        print(
            f'\\n[EPOCH START] '
            f'{epoch + 1:03d}/{epochs:03d} | '
            f'Batches: {len(train_loader)} | '
            f'Device: {DEVICE}',
            flush=True
        )

        # ====================================================
        # TRAIN
        # ====================================================

        model.train()

        train_loss_total = 0.0

        for batch_idx, (
            imgs,
            masks
        ) in enumerate(train_loader, start=1):

            imgs = imgs.to(
                DEVICE,
                non_blocking=True
            )

            masks = masks.to(
                DEVICE,
                non_blocking=True
            )

            preds = model(
                imgs
            )

            loss = criterion(
                preds,
                masks
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            # =================================================
            # Gradient clipping
            # Same setting as the main model
            # =================================================

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP_MAX_NORM
            )

            optimizer.step()

            train_loss_total += (
                loss.item()
            )

            # Logging only: report progress every 10 batches and at epoch end.
            if (
                batch_idx % 10 == 0
                or batch_idx == len(train_loader)
            ):

                running_avg_loss = (
                    train_loss_total
                    / batch_idx
                )

                if DEVICE.type == 'cuda':
                    gpu_mem_gb = (
                        torch.cuda.memory_allocated(DEVICE)
                        / 1024 ** 3
                    )
                    gpu_mem_text = (
                        f' | GPU memory: {gpu_mem_gb:.2f} GB'
                    )
                else:
                    gpu_mem_text = ''

                print(
                    f'[TRAIN] Epoch {epoch + 1:03d}/{epochs:03d} '
                    f'Batch {batch_idx:03d}/{len(train_loader):03d} '
                    f'({batch_idx / len(train_loader) * 100:5.1f}%) '
                    f'| Loss: {loss.item():.4f} '
                    f'| Avg Loss: {running_avg_loss:.4f}'
                    f'{gpu_mem_text}',
                    flush=True
                )

        avg_train_loss = (
            train_loss_total
            /
            len(train_loader)
        )

        print(
            f'[TRAIN COMPLETE] Epoch {epoch + 1:03d}/{epochs:03d} '
            f'| Train Loss: {avg_train_loss:.4f} '
            f'| Starting train-set metrics evaluation...',
            flush=True
        )

        train_metrics = (
            evaluate_metrics_only(
                model,
                train_eval_loader
            )
        )

        print(
            f'[TRAIN EVALUATION COMPLETE] '
            f'Epoch {epoch + 1:03d}/{epochs:03d} '
            f'| Starting validation...',
            flush=True
        )

        # ====================================================
        # VALIDATION
        # ====================================================

        model.eval()

        val_loss_total = 0.0

        evaluator = (
            SegmentationEvaluator()
        )

        with torch.no_grad():

            for val_batch_idx, (
                imgs,
                labels
            ) in enumerate(val_loader, start=1):

                imgs = imgs.to(
                    DEVICE
                )

                labels = labels.to(
                    DEVICE
                )

                preds_loss = model(
                    imgs
                )

                loss = criterion(
                    preds_loss,
                    labels
                )

                val_loss_total += (
                    loss.item()
                )

                preds_eval = (
                    predict_with_tta(
                        model,
                        imgs
                    )
                )

                (
                    _,
                    refined_masks,
                    _,
                    edge_eval_bin
                ) = logits_to_final_masks(
                    preds_eval
                )

                true_mask_batch = (
                    labels[:, 0]
                    .cpu()
                    .numpy()
                )

                true_edge_batch = (
                    labels[:, 1]
                    .cpu()
                    .numpy()
                )

                for i in range(
                    imgs.shape[0]
                ):

                    pred_mask = (
                        refined_masks[i]
                        // 255
                    ).astype(
                        np.uint8
                    )

                    true_mask = (
                        true_mask_batch[i]
                        > 0.5
                    ).astype(
                        np.uint8
                    )

                    pred_edge = (
                        edge_eval_bin[i]
                        .astype(
                            np.uint8
                        )
                    )

                    true_edge = (
                        true_edge_batch[i]
                        > 0.5
                    ).astype(
                        np.uint8
                    )

                    evaluator.update(
                        pred_mask,
                        true_mask,
                        pred_edge=pred_edge,
                        true_edge=true_edge
                    )

                print(
                    f'[VAL] Epoch {epoch + 1:03d}/{epochs:03d} '
                    f'Batch {val_batch_idx:02d}/{len(val_loader):02d} '
                    f'| Loss: {loss.item():.4f} '
                    f'| TTA completed',
                    flush=True
                )

        print(
            f'[VALIDATION COMPLETE] Epoch {epoch + 1:03d}/{epochs:03d} '
            f'| Calculating validation metrics...',
            flush=True
        )

        avg_val_loss = (
            val_loss_total
            /
            len(val_loader)
        )

        val_metrics = (
            evaluator.get_metrics()
        )

        selection_score = (
            0.70
            * val_metrics[
                'IoU_FG'
            ]
            +
            0.30
            * val_metrics[
                'Boundary_IoU'
            ]
        )

        scheduler.step(
            selection_score
        )

        current_lr = (
            optimizer
            .param_groups[0]['lr']
        )

        epoch_time = (
            time.time()
            - epoch_start_time
        )

        print(
            '\n'
            + '=' * 100
        )

        print(
            f'[Epoch '
            f'{epoch + 1:03d}/'
            f'{epochs}]'
        )

        print(
            f'LR:{current_lr:.6f} | '
            f'Time:{epoch_time:.1f}s'
        )

        print(
            f'Train Mask Loss: '
            f'{avg_train_loss:.4f}'
        )

        print(
            f'Val Mask Loss  : '
            f'{avg_val_loss:.4f}'
        )

        print(
            'Model Selection Score = '
            '0.7×IoU_FG '
            '+ 0.3×Boundary_IoU'
        )

        print(
            f'Current Selection Score: '
            f'{selection_score:.6f}'
        )

        print_metric_block(
            'TRAIN',
            train_metrics
        )

        print_metric_block(
            'VAL',
            val_metrics
        )

        print(
            '=' * 100,
            flush=True
        )

        row = {

            'Epoch':
                epoch + 1,

            'Train_Loss':
                avg_train_loss,

            'Val_Loss':
                avg_val_loss,

            'LR':
                current_lr,

            'Selection_Score':
                selection_score,

            'Epoch_Time_sec':
                epoch_time
        }

        for (
            k,
            v
        ) in train_metrics.items():

            row[
                'Train_' + k
            ] = v

        for (
            k,
            v
        ) in val_metrics.items():

            row[
                'Val_' + k
            ] = v

        history.append(
            row
        )

        # ====================================================
        # Save best model
        # ====================================================

        if (
            selection_score
            >
            best_selection_score
        ):

            best_selection_score = (
                selection_score
            )

            best_iou_fg = (
                val_metrics[
                    'IoU_FG'
                ]
            )

            best_boundary_iou = (
                val_metrics[
                    'Boundary_IoU'
                ]
            )

            best_epoch = (
                epoch + 1
            )

            torch.save(
                model.state_dict(),
                save_path
            )

            print(
                '\n'
                '  >>> Best Model Updated'
            )

            print(
                f'      Best Epoch      : '
                f'{best_epoch}'
            )

            print(
                f'      Selection Score : '
                f'{best_selection_score:.6f}'
            )

            print(
                f'      Val IoU_FG       : '
                f'{best_iou_fg:.6f}'
            )

            print(
                f'      Val Boundary IoU : '
                f'{best_boundary_iou:.6f}'
            )

        # ====================================================
        # Visualization every 5 epochs
        # ====================================================

        if (
            epoch + 1
        ) % 5 == 0:

            try:

                with torch.no_grad():

                    (
                        vis_imgs,
                        vis_labels
                    ) = next(
                        iter(
                            val_loader
                        )
                    )

                    vis_imgs = vis_imgs.to(
                        DEVICE
                    )

                    vis_preds = (
                        predict_with_tta(
                            model,
                            vis_imgs
                        )
                    )

                    (
                        v_pred_bin,
                        v_refined,
                        v_mask_prob,
                        v_edge_eval
                    ) = logits_to_final_masks(
                        vis_preds
                    )

                    v_img = (
                        vis_imgs[0]
                        .cpu()
                        .permute(
                            1,
                            2,
                            0
                        )
                        .numpy()
                    )

                    v_img = np.clip(
                        v_img * 255,
                        0,
                        255
                    ).astype(
                        np.uint8
                    )

                    v_img_bgr = (
                        cv2.cvtColor(
                            v_img,
                            cv2.COLOR_RGB2BGR
                        )
                    )

                    cv2.imwrite(
                        os.path.join(
                            VIS_DIR,
                            f'ep'
                            f'{epoch + 1:03d}'
                            f'_input.jpg'
                        ),
                        v_img_bgr
                    )

                    cv2.imwrite(
                        os.path.join(
                            VIS_DIR,
                            f'ep'
                            f'{epoch + 1:03d}'
                            f'_pred_raw.png'
                        ),
                        v_pred_bin[0]
                    )

                    cv2.imwrite(
                        os.path.join(
                            VIS_DIR,
                            f'ep'
                            f'{epoch + 1:03d}'
                            f'_pred_refined.png'
                        ),
                        v_refined[0]
                    )

                    cv2.imwrite(
                        os.path.join(
                            VIS_DIR,
                            f'ep'
                            f'{epoch + 1:03d}'
                            f'_edge_eval_only.png'
                        ),
                        (
                            v_edge_eval[0]
                            * 255
                        )
                    )

            except StopIteration:

                pass

    # ========================================================
    # Training finished
    # ========================================================

    training_time = (
        time.time()
        - training_start_time
    )

    history_df = pd.DataFrame(
        history
    )

    history_df.insert(
        0,
        'Fold',
        int(fold_idx)
    )

    history_df[
        'Best_Epoch'
    ] = int(
        best_epoch
    )

    history_df[
        'Is_Best_Epoch'
    ] = (
        history_df[
            'Epoch'
        ]
        == best_epoch
    ).astype(
        int
    )

    history_df[
        'Best_Selection_Score'
    ] = float(
        best_selection_score
    )

    history_df.to_csv(
        LOG_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    print(
        '\n'
        + '=' * 70
    )

    print(
        'Training finished.'
    )

    print(
        f'Total training time : '
        f'{training_time / 60:.2f} min'
    )

    print(
        f'Best epoch           : '
        f'{best_epoch}'
    )

    print(
        f'Best selection score: '
        f'{best_selection_score:.6f}'
    )

    print(
        f'Best Val IoU_FG     : '
        f'{best_iou_fg:.6f}'
    )

    print(
        f'Best Val BoundaryIoU: '
        f'{best_boundary_iou:.6f}'
    )

    print(
        f'Best model saved to : '
        f'{save_path}'
    )

    print(
        f'Training log saved  : '
        f'{LOG_PATH}'
    )

    print(
        '=' * 70
    )

    # ========================================================
    # Load best model
    # ========================================================

    print(
        '\nLoading best model for '
        'final Train / Val / Test evaluation...'
    )

    best_model = NNUNet2D(
        in_channels=3,
        base_c=BASE_CHANNELS
    ).to(
        DEVICE
    )

    best_model.load_state_dict(
        torch.load(
            save_path,
            map_location=DEVICE
        )
    )

    # ========================================================
    # Final Train
    # ========================================================

    final_train_metrics = (
        evaluate_metrics_only(
            best_model,
            train_eval_loader
        )
    )

    final_train_metrics.update(
        model_info
    )

    print(
        '\n'
        + '=' * 70
    )

    print(
        'FINAL BEST-MODEL TRAIN RESULTS'
    )

    print(
        '=' * 70
    )

    print_metric_block(
        'TRAIN',
        final_train_metrics
    )

    # ========================================================
    # Final Validation
    # ========================================================

    final_val_metrics = (
        evaluate_metrics_only(
            best_model,
            val_loader
        )
    )

    final_val_metrics.update(
        model_info
    )

    print(
        '\n'
        + '=' * 70
    )

    print(
        'FINAL BEST-MODEL VALIDATION RESULTS'
    )

    print(
        '=' * 70
    )

    print_metric_block(
        'VAL',
        final_val_metrics
    )

    # ========================================================
    # Final Test
    # ========================================================

    (
        final_test_metrics,
        per_image
    ) = evaluate_test_set(
        best_model,
        test_loader,
        model_info
    )

    # ========================================================
    # Save Train / Val / Test summary
    # ========================================================

    all_split_rows = []

    train_row = {
        'Split':
            'Train'
    }

    train_row.update(
        final_train_metrics
    )

    all_split_rows.append(
        train_row
    )

    val_row = {
        'Split':
            'Validation'
    }

    val_row.update(
        final_val_metrics
    )

    all_split_rows.append(
        val_row
    )

    test_row = {
        'Split':
            'Test'
    }

    test_row.update(
        final_test_metrics
    )

    all_split_rows.append(
        test_row
    )

    pd.DataFrame(
        all_split_rows
    ).to_csv(
        ALL_SPLITS_METRICS_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    json_all = {}

    for row in all_split_rows:

        split_name = row[
            'Split'
        ]

        json_all[
            split_name
        ] = {}

        for (
            key,
            value
        ) in row.items():

            if key == 'Split':

                continue

            if isinstance(
                value,
                (
                    np.floating,
                    np.integer
                )
            ):

                value = value.item()

            json_all[
                split_name
            ][key] = value

    with open(
        ALL_SPLITS_JSON_PATH,
        'w',
        encoding='utf-8'
    ) as f:

        json.dump(
            json_all,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(
        '\n'
        + '=' * 70
    )

    print(
        'All outputs have been saved.'
    )

    print(
        '=' * 70
    )

    print(
        f'Best epoch           : '
        f'{best_epoch}'
    )

    print(
        f'Dataset manifest     : '
        f'{DATASET_MANIFEST_PATH}'
    )

    print(
        f'Split manifest       : '
        f'{SPLIT_MANIFEST_PATH}'
    )

    print(
        f'Training history     : '
        f'{LOG_PATH}'
    )

    print(
        f'Test summary         : '
        f'{TEST_METRICS_PATH}'
    )

    print(
        f'Per-image test       : '
        f'{TEST_PER_IMAGE_PATH}'
    )

    print(
        f'All-split summary    : '
        f'{ALL_SPLITS_METRICS_PATH}'
    )

    print(
        f'All-split JSON       : '
        f'{ALL_SPLITS_JSON_PATH}'
    )

    print(
        f'Test visuals         : '
        f'{TEST_VIS_DIR}'
    )

    print(
        f'Best model           : '
        f'{save_path}'
    )

    print(
        '=' * 70
    )

    per_image = per_image.copy()

    per_image.insert(
        0,
        'Model',
        MODEL_NAME
    )

    per_image.insert(
        1,
        'Fold',
        int(fold_idx)
    )

    per_image.to_csv(
        TEST_PER_IMAGE_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    return (
        final_test_metrics,
        per_image
    )


# 22. 5-fold specimen-level cross-validation driver
# ============================================================

def train_nnunet_cv(
    img_folder,
    save_path,
    epochs=40,
    lr=3e-4,
    batch_size=4
):

    print(
        '[INIT] '
        '5-Fold Specimen-Level Cross-Validation'
    )

    print(
        f'Model = {MODEL_NAME}'
    )

    print(
        f'CV folds = {CV_FOLDS}'
    )

    print(
        'Split unit = physical specimen/sample_id '
        '(NEVER individual image)'
    )

    records = scan_dataset(
        img_folder
    )

    plan = build_or_load_cv_split_plan(
        records,
        n_folds=CV_FOLDS,
        seed=SEED
    )

    balance_df = export_cv_split_manifests(
        records,
        plan
    )

    fold_metric_rows = []
    all_oof_image_frames = []

    for fold in plan['folds']:

        fold_idx = int(
            fold['fold']
        )

        train_records = records_from_ids(
            records,
            fold['train_ids']
        )

        val_records = records_from_ids(
            records,
            fold['val_ids']
        )

        test_records = records_from_ids(
            records,
            fold['test_ids']
        )

        train_ids = set(
            fold['train_ids']
        )

        val_ids = set(
            fold['val_ids']
        )

        test_ids = set(
            fold['test_ids']
        )

        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

        # Strong leakage check at image level after specimen split.
        train_image_names = {
            r['image_name']
            for r in train_records
        }

        val_image_names = {
            r['image_name']
            for r in val_records
        }

        test_image_names = {
            r['image_name']
            for r in test_records
        }

        assert train_image_names.isdisjoint(
            val_image_names
        )

        assert train_image_names.isdisjoint(
            test_image_names
        )

        assert val_image_names.isdisjoint(
            test_image_names
        )

        print(
            '\n'
            + '=' * 100
        )

        print(
            f'FOLD {fold_idx}/{CV_FOLDS} DATA SPLIT'
        )

        print(
            '=' * 100
        )

        print(
            f'Train: {len(train_ids)} specimens | '
            f'{len(train_records)} images'
        )

        print(
            f'Val  : {len(val_ids)} specimens | '
            f'{len(val_records)} images'
        )

        print(
            f'Test : {len(test_ids)} specimens | '
            f'{len(test_records)} images'
        )

        print(
            f'Train specimen IDs: {sorted(train_ids)}'
        )

        print(
            f'Val specimen IDs  : {sorted(val_ids)}'
        )

        print(
            f'Test specimen IDs : {sorted(test_ids)}'
        )

        print(
            '=' * 100
        )

        fold_paths = make_fold_paths(
            fold_idx,
            save_path
        )

        (
            fold_metrics,
            fold_per_image
        ) = train_one_fold(
            train_records,
            val_records,
            test_records,
            fold_idx,
            fold_paths,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size
        )

        fold_row = {
            'Model': MODEL_NAME,
            'Fold': fold_idx,
            'Train_Specimens': len(train_ids),
            'Val_Specimens': len(val_ids),
            'Test_Specimens': len(test_ids),
            'Train_Images': len(train_records),
            'Val_Images': len(val_records),
            'Test_Images': len(test_records)
        }

        for key, value in fold_metrics.items():

            if isinstance(
                value,
                (
                    int,
                    float,
                    np.integer,
                    np.floating
                )
            ):

                fold_row[key] = (
                    value.item()
                    if isinstance(
                        value,
                        (
                            np.integer,
                            np.floating
                        )
                    )
                    else value
                )

        fold_metric_rows.append(
            fold_row
        )

        all_oof_image_frames.append(
            fold_per_image
        )

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    fold_results_df = pd.DataFrame(
        fold_metric_rows
    )

    fold_results_df.to_csv(
        CV_FOLD_RESULTS_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    fold_summary_rows = []

    for metric in PRIMARY_STAT_METRICS:

        if metric not in fold_results_df.columns:

            continue

        values = fold_results_df[
            metric
        ].to_numpy(
            dtype=np.float64
        )

        fold_summary_rows.append({
            'Model': MODEL_NAME,
            'Metric': metric,
            'Fold_Mean': float(
                np.mean(values)
            ),
            'Fold_SD': float(
                np.std(
                    values,
                    ddof=1
                )
            ),
            'N_Folds': int(
                len(values)
            )
        })

    fold_summary_df = pd.DataFrame(
        fold_summary_rows
    )

    fold_summary_df.to_csv(
        CV_FOLD_SUMMARY_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    oof_per_image_df = pd.concat(
        all_oof_image_frames,
        ignore_index=True
    )

    # Each original image must occur in exactly one outer test fold.
    if oof_per_image_df['Image'].duplicated().any():

        duplicates = (
            oof_per_image_df.loc[
                oof_per_image_df['Image'].duplicated(),
                'Image'
            ]
            .tolist()
        )

        raise RuntimeError(
            'OOF leakage/error: test image appears in multiple folds: '
            + str(duplicates[:10])
        )

    expected_images = {
        r['image_name']
        for r in records
    }

    observed_images = set(
        oof_per_image_df['Image'].tolist()
    )

    if observed_images != expected_images:

        missing = sorted(
            expected_images
            - observed_images
        )

        extra = sorted(
            observed_images
            - expected_images
        )

        raise RuntimeError(
            'OOF test coverage mismatch. '
            f'Missing={missing[:10]}, Extra={extra[:10]}'
        )

    oof_per_image_df.to_csv(
        CV_OOF_PER_IMAGE_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    specimen_df = aggregate_oof_per_specimen(
        oof_per_image_df
    )

    expected_specimens = {
        r['sample_id']
        for r in records
    }

    observed_specimens = set(
        specimen_df['Sample_ID'].tolist()
    )

    if observed_specimens != expected_specimens:

        raise RuntimeError(
            'Specimen-level OOF coverage mismatch.'
        )

    specimen_df.to_csv(
        CV_OOF_PER_SPECIMEN_PATH,
        index=False,
        encoding='utf-8-sig'
    )

    (
        ci_df,
        paper_df
    ) = build_cv_confidence_interval_tables(
        specimen_df
    )

    significance_df = (
        run_paired_significance_comparisons()
    )

    print(
        '\n'
        + '=' * 110
    )

    print(
        '5-FOLD SPECIMEN-LEVEL CROSS-VALIDATION COMPLETED'
    )

    print(
        '=' * 110
    )

    print(
        f'Shared split plan      : '
        f'{CV_SHARED_SPLIT_PLAN_PATH}'
    )

    print(
        f'Split manifest         : '
        f'{CV_SPLIT_MANIFEST_PATH}'
    )

    print(
        f'Split balance table    : '
        f'{CV_SPLIT_BALANCE_PATH}'
    )

    print(
        f'Fold test results      : '
        f'{CV_FOLD_RESULTS_PATH}'
    )

    print(
        f'Fold mean ± SD         : '
        f'{CV_FOLD_SUMMARY_PATH}'
    )

    print(
        f'OOF per-image metrics  : '
        f'{CV_OOF_PER_IMAGE_PATH}'
    )

    print(
        f'OOF per-specimen       : '
        f'{CV_OOF_PER_SPECIMEN_PATH}'
    )

    print(
        f'Mean/SD/95% CI         : '
        f'{CV_CI_RESULTS_PATH}'
    )

    print(
        f'Paper-ready table      : '
        f'{CV_PAPER_TABLE_PATH}'
    )

    print(
        f'Statistical significance: '
        f'{CV_SIGNIFICANCE_PATH}'
    )

    print(
        '=' * 110
    )

    return {
        'fold_results': fold_results_df,
        'fold_summary': fold_summary_df,
        'oof_per_image': oof_per_image_df,
        'oof_per_specimen': specimen_df,
        'confidence_intervals': ci_df,
        'paper_table': paper_df,
        'significance': significance_df,
        'split_balance': balance_df
    }


# ============================================================


# ============================================================
# 23. Main
# ============================================================

if __name__ == '__main__':

    if '--stats-only' in sys.argv:

        run_paired_significance_comparisons()

    else:

        train_nnunet_cv(
            IMG_FOLDER,
            CHECKPOINT_PATH,
            epochs=NUM_EPOCHS,
            lr=LEARNING_RATE,
            batch_size=BATCH_SIZE
        )
