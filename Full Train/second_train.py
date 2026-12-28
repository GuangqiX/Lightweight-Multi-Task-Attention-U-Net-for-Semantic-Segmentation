import os
import re
import json
import time
import random
import numpy as np
import pandas as pd
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
from typing import List, Dict


# ============================================================
# NEW: FLOPs calculation
# ============================================================

try:
    from fvcore.nn import FlopCountAnalysis
except ImportError:
    FlopCountAnalysis = None


# ============================================================
# 1. Config
# ============================================================

IMG_FOLDER = 'train_sample'
VIS_DIR = 'feature_vis_multitask'
TEST_VIS_DIR = 'test_vis_multitask'
SAVE_DIR = 'features_output'

CHECKPOINT_PATH = os.path.join(
    SAVE_DIR,
    'unet_multitask_edge_best.pth'
)

LOG_PATH = os.path.join(
    SAVE_DIR,
    'training_log_multitask.csv'
)

DATASET_MANIFEST_PATH = os.path.join(
    SAVE_DIR,
    'dataset_manifest.csv'
)

SPLIT_MANIFEST_PATH = os.path.join(
    SAVE_DIR,
    'dataset_split_manifest.csv'
)

TEST_METRICS_PATH = os.path.join(
    SAVE_DIR,
    'test_metrics_summary.csv'
)

TEST_PER_IMAGE_PATH = os.path.join(
    SAVE_DIR,
    'test_metrics_per_image.csv'
)

TEST_JSON_PATH = os.path.join(
    SAVE_DIR,
    'test_metrics_summary.json'
)

ALL_SPLITS_METRICS_PATH = os.path.join(
    SAVE_DIR,
    'final_metrics_train_val_test.csv'
)

ALL_SPLITS_JSON_PATH = os.path.join(
    SAVE_DIR,
    'final_metrics_train_val_test.json'
)

AREA_FRACTION_PER_IMAGE_PATH = os.path.join(
    SAVE_DIR,
    'area_fraction_per_image.csv'
)

AREA_FRACTION_SUMMARY_PATH = os.path.join(
    SAVE_DIR,
    'area_fraction_summary.csv'
)

DEVICE = torch.device(
    'cuda'
    if torch.cuda.is_available()
    else 'cpu'
)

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
EDGE_THRESHOLD = 0.65

BOUNDARY_TOLERANCE = 2

EDGE_LOSS_WEIGHT = 0.3
BOUNDARY_LOSS_WEIGHT = 0.15

# Gradient clipping
GRAD_CLIP_MAX_NORM = 5.0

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
    mask,
    edge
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

        edge = TF.resized_crop(
            edge,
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

        edge = TF.rotate(
            edge,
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

        edge = TF.rotate(
            edge,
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

        edge = TF.hflip(
            edge
        )

    elif geometric_choice == 'vflip':

        img = TF.vflip(
            img
        )

        mask = TF.vflip(
            mask
        )

        edge = TF.vflip(
            edge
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

        edge = TF.rotate(
            edge,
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

        edge = TF.hflip(
            edge
        )

    if random.random() < 0.35:

        img = TF.vflip(
            img
        )

        mask = TF.vflip(
            mask
        )

        edge = TF.vflip(
            edge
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
        mask,
        edge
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
# 8. Attention U-Net
# ============================================================

class ConvBlock(nn.Module):

    def __init__(
        self,
        in_c,
        out_c
    ):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_c,
                out_c,
                3,
                padding=1
            ),

            nn.BatchNorm2d(
                out_c
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                out_c,
                out_c,
                3,
                padding=1
            ),

            nn.BatchNorm2d(
                out_c
            ),

            nn.ReLU(
                inplace=True
            )
        )

    def forward(
        self,
        x
    ):

        return self.conv(
            x
        )


class AttentionBlock(nn.Module):

    def __init__(
        self,
        F_g,
        F_l,
        F_int
    ):

        super().__init__()

        self.W_g = nn.Sequential(

            nn.Conv2d(
                F_g,
                F_int,
                1
            ),

            nn.BatchNorm2d(
                F_int
            )
        )

        self.W_x = nn.Sequential(

            nn.Conv2d(
                F_l,
                F_int,
                1
            ),

            nn.BatchNorm2d(
                F_int
            )
        )

        self.psi = nn.Sequential(

            nn.Conv2d(
                F_int,
                1,
                1
            ),

            nn.Sigmoid()
        )

        self.relu = nn.ReLU(
            inplace=True
        )

    def forward(
        self,
        g,
        x
    ):

        g1 = self.W_g(
            g
        )

        x1 = self.W_x(
            x
        )

        psi = self.psi(
            self.relu(
                g1 + x1
            )
        )

        return (
            x * psi
        )


class MultiTaskAttentionUNet(nn.Module):

    def __init__(
        self,
        in_channels=3,
        base_c=28
    ):

        super().__init__()

        self.enc1 = ConvBlock(
            in_channels,
            base_c
        )

        self.pool1 = nn.MaxPool2d(
            2
        )

        self.enc2 = ConvBlock(
            base_c,
            base_c * 2
        )

        self.pool2 = nn.MaxPool2d(
            2
        )

        self.enc3 = ConvBlock(
            base_c * 2,
            base_c * 4
        )

        self.pool3 = nn.MaxPool2d(
            2
        )

        self.enc4 = ConvBlock(
            base_c * 4,
            base_c * 8
        )

        self.pool4 = nn.MaxPool2d(
            2
        )

        self.bottleneck = ConvBlock(
            base_c * 8,
            base_c * 16
        )

        self.dropout = nn.Dropout(
            p=0.5
        )

        self.up4 = nn.ConvTranspose2d(
            base_c * 16,
            base_c * 16,
            kernel_size=2,
            stride=2
        )

        self.att4 = AttentionBlock(
            base_c * 16,
            base_c * 8,
            base_c * 4
        )

        self.dec4 = ConvBlock(
            base_c * 16
            + base_c * 8,
            base_c * 8
        )

        self.up3 = nn.ConvTranspose2d(
            base_c * 8,
            base_c * 8,
            kernel_size=2,
            stride=2
        )

        self.att3 = AttentionBlock(
            base_c * 8,
            base_c * 4,
            base_c * 2
        )

        self.dec3 = ConvBlock(
            base_c * 8
            + base_c * 4,
            base_c * 4
        )

        self.up2 = nn.ConvTranspose2d(
            base_c * 4,
            base_c * 4,
            kernel_size=2,
            stride=2
        )

        self.att2 = AttentionBlock(
            base_c * 4,
            base_c * 2,
            base_c
        )

        self.dec2 = ConvBlock(
            base_c * 4
            + base_c * 2,
            base_c * 2
        )

        self.up1 = nn.ConvTranspose2d(
            base_c * 2,
            base_c * 2,
            kernel_size=2,
            stride=2
        )

        self.att1 = AttentionBlock(
            base_c * 2,
            base_c,
            base_c // 2
        )

        self.dec1 = ConvBlock(
            base_c * 2
            + base_c,
            base_c
        )

        self.mask_initial_head = nn.Conv2d(
            base_c,
            1,
            kernel_size=1
        )

        self.edge_feature = ConvBlock(
            base_c,
            base_c
        )

        self.edge_out = nn.Conv2d(
            base_c,
            1,
            kernel_size=1
        )

        self.mask_refine = nn.Sequential(

            nn.Conv2d(
                base_c * 2 + 2,
                base_c,
                3,
                padding=1
            ),

            nn.BatchNorm2d(
                base_c
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                base_c,
                base_c,
                3,
                padding=1
            ),

            nn.BatchNorm2d(
                base_c
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                base_c,
                1,
                1
            )
        )

    def forward(
        self,
        x
    ):

        e1 = self.enc1(
            x
        )

        e2 = self.enc2(
            self.pool1(
                e1
            )
        )

        e3 = self.enc3(
            self.pool2(
                e2
            )
        )

        e4 = self.enc4(
            self.pool3(
                e3
            )
        )

        b = self.dropout(
            self.bottleneck(
                self.pool4(
                    e4
                )
            )
        )

        d4 = self.up4(
            b
        )

        d4 = self.dec4(
            torch.cat(
                (
                    self.att4(
                        d4,
                        e4
                    ),
                    d4
                ),
                dim=1
            )
        )

        d4 = self.dropout(
            d4
        )

        d3 = self.up3(
            d4
        )

        d3 = self.dec3(
            torch.cat(
                (
                    self.att3(
                        d3,
                        e3
                    ),
                    d3
                ),
                dim=1
            )
        )

        d2 = self.up2(
            d3
        )

        d2 = self.dec2(
            torch.cat(
                (
                    self.att2(
                        d2,
                        e2
                    ),
                    d2
                ),
                dim=1
            )
        )

        d1 = self.up1(
            d2
        )

        d1 = self.dec1(
            torch.cat(
                (
                    self.att1(
                        d1,
                        e1
                    ),
                    d1
                ),
                dim=1
            )
        )

        initial_mask_logit = (
            self.mask_initial_head(
                d1
            )
        )

        edge_feat = self.edge_feature(
            d1
        )

        edge_logit = self.edge_out(
            edge_feat
        )

        edge_prob = torch.sigmoid(
            edge_logit
        )

        refine_input = torch.cat(
            [
                d1,
                edge_feat,
                initial_mask_logit,
                edge_prob
            ],
            dim=1
        )

        mask_delta = self.mask_refine(
            refine_input
        )

        final_mask_logit = (
            initial_mask_logit
            + mask_delta
        )

        return torch.cat(
            [
                final_mask_logit,
                edge_logit
            ],
            dim=1
        )


# ============================================================
# 9. Dataset
# ============================================================

class MultiTaskDataset(Dataset):

    def __init__(
        self,
        records: List[Dict],
        is_train=True,
        virtual_size=None,
        return_meta=False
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

            return (
                self.virtual_size
            )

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

        img = apply_clahe_rgb(
            img
        )

        mask = Image.fromarray(
            mask_orig.astype(
                np.uint8
            ),
            mode='L'
        )

        edge = Image.fromarray(
            edge_orig.astype(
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
                mask,
                edge
            ) = mild_augmentation(
                img,
                mask,
                edge
            )

        mask_bin = (
            np.array(
                mask
            )
            > 127
        ).astype(
            np.uint8
        )

        edge_bin = (
            np.array(
                edge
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

        if self.return_meta:

            original_height, original_width = mask_orig.shape
            gt_area_fraction_original = float(mask_orig.mean() / 255.0)

            return (
                img_tensor,
                label_tensor,
                record['image_name'],
                record['sample_id'],
                original_height,
                original_width,
                gt_area_fraction_original
            )

        return (
            img_tensor,
            label_tensor
        )


# ============================================================
# 10. Multi-task Loss
# ============================================================

class MultiTaskLoss(nn.Module):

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

    def focal_loss(
        self,
        pred,
        target,
        alpha=0.75,
        gamma=2.0
    ):

        bce = (
            F.binary_cross_entropy_with_logits(
                pred,
                target,
                reduction='none'
            )
        )

        prob = torch.sigmoid(
            pred
        )

        pt = (
            target
            * prob
            +
            (
                1.0
                - target
            )
            * (
                1.0
                - prob
            )
        )

        alpha_t = (
            target
            * alpha
            +
            (
                1.0
                - target
            )
            * (
                1.0
                - alpha
            )
        )

        focal_weight = (
            alpha_t
            * (
                1.0
                - pt
            ) ** gamma
        )

        focal_loss = (
            focal_weight
            * bce
        )

        return (
            focal_loss.mean()
        )

    def dice_loss_prob(
        self,
        pred_prob,
        target_prob,
        smooth=0.001
    ):

        intersection = (
            pred_prob
            * target_prob
        ).sum(
            dim=(2, 3)
        )

        union = (
            pred_prob.sum(
                dim=(2, 3)
            )
            +
            target_prob.sum(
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

    def soft_boundary(
        self,
        prob
    ):

        dilation = F.max_pool2d(
            prob,
            kernel_size=3,
            stride=1,
            padding=1
        )

        erosion = -F.max_pool2d(
            -prob,
            kernel_size=3,
            stride=1,
            padding=1
        )

        return torch.clamp(
            dilation
            - erosion,
            min=0.0,
            max=1.0
        )

    def forward(
        self,
        preds,
        targets
    ):

        pred_mask = (
            preds[:, 0:1]
        )

        pred_edge = (
            preds[:, 1:2]
        )

        target_mask = (
            targets[:, 0:1]
        )

        target_edge = (
            targets[:, 1:2]
        )

        # ====================================================
        # Mask Loss
        #
        # L_mask =
        # 0.6 * BCE
        # +
        # 1.2 * Dice
        # ====================================================

        l_mask_bce = (
            self.bce_mask(
                pred_mask,
                target_mask
            )
        )

        l_mask_dice = (
            self.dice_loss(
                pred_mask,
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

        # ====================================================
        # Edge Loss
        #
        # L_edge =
        # 0.5 * Focal
        # +
        # 0.6 * Dice
        # ====================================================

        l_edge_focal = (
            self.focal_loss(
                pred_edge,
                target_edge,
                alpha=0.75,
                gamma=2.0
            )
        )

        l_edge_dice = (
            self.dice_loss(
                pred_edge,
                target_edge
            )
        )

        loss_edge = (
            0.5
            * l_edge_focal
            +
            0.6
            * l_edge_dice
        )

        # ====================================================
        # Boundary Loss
        # ====================================================

        mask_prob = torch.sigmoid(
            pred_mask
        )

        pred_mask_boundary = (
            self.soft_boundary(
                mask_prob
            )
        )

        target_mask_boundary = (
            self.soft_boundary(
                target_mask
            )
        )

        loss_boundary = (
            self.dice_loss_prob(
                pred_mask_boundary,
                target_mask_boundary
            )
        )

        # ====================================================
        # Total Loss
        #
        # L_total =
        # L_mask
        # + 0.3 * L_edge
        # + 0.15 * L_boundary
        # ====================================================

        total_loss = (
            loss_mask
            +
            EDGE_LOSS_WEIGHT
            * loss_edge
            +
            BOUNDARY_LOSS_WEIGHT
            * loss_boundary
        )

        return (
            total_loss,
            loss_mask.item(),
            loss_edge.item(),
            loss_boundary.item()
        )


# ============================================================
# 11. Metrics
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
        sample_id=None,
        area_true_fraction=None,
        area_pred_fraction=None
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

        # Area-fraction characterization is calculated in the original
        # image coordinate system when original-resolution metadata is supplied.
        # Segmentation metrics above remain calculated on the 400x400 model grid.
        true_fraction = (
            float(area_true_fraction)
            if area_true_fraction is not None
            else float(true.mean())
        )

        pred_fraction = (
            float(area_pred_fraction)
            if area_pred_fraction is not None
            else float(pred.mean())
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
# 12. TTA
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
# 13. Prediction post-processing
# ============================================================

def logits_to_final_masks(
    preds
):

    mask_prob = torch.sigmoid(
        preds[:, 0]
    )

    edge_prob = torch.sigmoid(
        preds[:, 1]
    )

    pred_bin = (
        mask_prob
        > PRED_THRESHOLD
    ).cpu().numpy().astype(
        np.uint8
    ) * 255

    edge_bin = (
        edge_prob
        > EDGE_THRESHOLD
    ).cpu().numpy().astype(
        np.uint8
    )

    refined_list = [
        MorphologyProcessor.process(
            pred_bin[i]
        )
        for i in range(
            pred_bin.shape[0]
        )
    ]

    return (
        pred_bin,
        refined_list,
        mask_prob,
        edge_prob,
        edge_bin
    )


def build_area_fraction_summary(per_image_df):
    """Summarize direct per-image GT-vs-predicted area-fraction errors.

    Values are in percent (e.g. 52.3), and errors are in percentage points.
    R2 is computed from the paired per-image values, not from normalized values
    or from a fitted regression line.
    """
    rows = []
    for split_name, group in per_image_df.groupby('Split', sort=False):
        gt = group['GT_AreaFraction_percent'].to_numpy(dtype=float)
        pred = group['Pred_AreaFraction_percent'].to_numpy(dtype=float)
        error = pred - gt
        ss_tot = float(np.sum((gt - np.mean(gt)) ** 2))
        r2 = float(1.0 - np.sum(error ** 2) / ss_tot) if len(gt) > 1 and ss_tot > EPS else np.nan
        valid = np.abs(gt) > 1e-12
        mape = float(np.mean(np.abs(error[valid] / gt[valid])) * 100.0) if np.any(valid) else np.nan
        rows.append({
            'Split': split_name,
            'N_images': int(len(group)),
            'R2': r2,
            'RMSE_pp': float(np.sqrt(np.mean(error ** 2))),
            'MAE_pp': float(np.mean(np.abs(error))),
            'Bias_pp': float(np.mean(error)),
            'MAPE_percent': mape,
            'Mean_GT_Area_percent': float(np.mean(gt)),
            'Mean_Pred_Area_percent': float(np.mean(pred))
        })
    return pd.DataFrame(rows)


# ============================================================
# 14. FLOPs calculation
# ============================================================

def calculate_model_flops(
    model,
    input_size=(400, 400),
    in_channels=3
):

    """
    Calculate FLOPs for one forward pass.

    Input:
        1 x 3 x 400 x 400

    Notes:
        1. TTA is NOT included.
        2. OpenCV morphology is NOT included.
        3. Only neural-network forward computation
           is included.
    """

    if FlopCountAnalysis is None:

        raise ImportError(
            '\nfvcore is not installed.\n'
            'Please install it first:\n'
            'pip install fvcore\n'
        )

    was_training = model.training

    model.eval()

    dummy_input = torch.randn(
        1,
        in_channels,
        input_size[0],
        input_size[1],
        device=DEVICE
    )

    with torch.no_grad():

        flop_analyzer = FlopCountAnalysis(
            model,
            dummy_input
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
            'Unsupported operations are not '
            'included in the reported FLOPs.'
        )

    gflops = (
        total_flops
        / 1e9
    )

    if was_training:

        model.train()

    return (
        total_flops,
        gflops
    )


# ============================================================
# 15. Model information
# ============================================================

def print_model_information(
    model
):

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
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

    print(
        f'Total FLOPs          : '
        f'{total_flops:,.0f}'
    )

    print(
        f'GFLOPs               : '
        f'{gflops:.4f} G'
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
        'TTA included         : '
        'NO'
    )

    print(
        'Morphology included  : '
        'NO'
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
            float(total_flops),

        'GFLOPs':
            float(gflops)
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
        'EDGE METRICS'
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
    loader,
    return_rows=False
):

    model.eval()
    evaluator = SegmentationEvaluator()

    with torch.no_grad():
        for batch in loader:
            imgs = batch[0].to(DEVICE)
            labels = batch[1].to(DEVICE)
            has_meta = len(batch) >= 7

            if has_meta:
                image_names, sample_ids = batch[2], batch[3]
                original_heights = batch[4].cpu().numpy().astype(int)
                original_widths = batch[5].cpu().numpy().astype(int)
                gt_area_fractions = batch[6].cpu().numpy().astype(float)
            else:
                image_names = [None] * imgs.shape[0]
                sample_ids = [None] * imgs.shape[0]
                original_heights = original_widths = gt_area_fractions = None

            preds = predict_with_tta(model, imgs)
            _, refined_masks, _, _, edge_bin = logits_to_final_masks(preds)
            true_mask_batch = labels[:, 0].cpu().numpy()
            true_edge_batch = labels[:, 1].cpu().numpy()

            for i in range(imgs.shape[0]):
                pred_mask = (refined_masks[i] // 255).astype(np.uint8)
                true_mask = (true_mask_batch[i] > 0.5).astype(np.uint8)
                pred_edge = edge_bin[i].astype(np.uint8)
                true_edge = (true_edge_batch[i] > 0.5).astype(np.uint8)

                pred_area_fraction = None
                gt_area_fraction = None
                if has_meta:
                    h = int(original_heights[i])
                    w = int(original_widths[i])
                    pred_original = cv2.resize(
                        pred_mask, (w, h), interpolation=cv2.INTER_NEAREST
                    )
                    pred_area_fraction = float((pred_original > 0).mean())
                    gt_area_fraction = float(gt_area_fractions[i])

                evaluator.update(
                    pred_mask, true_mask,
                    pred_edge=pred_edge, true_edge=true_edge,
                    image_name=image_names[i], sample_id=sample_ids[i],
                    area_true_fraction=gt_area_fraction,
                    area_pred_fraction=pred_area_fraction
                )

    metrics = evaluator.get_metrics()
    if return_rows:
        return metrics, evaluator.per_image_rows
    return metrics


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
            sample_ids,
            original_heights,
            original_widths,
            gt_area_fractions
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
                edge_prob,
                edge_bin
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

                original_h = int(original_heights[i])
                original_w = int(original_widths[i])
                pred_mask_original = cv2.resize(
                    pred_mask,
                    (original_w, original_h),
                    interpolation=cv2.INTER_NEAREST
                )
                pred_area_fraction_original = float(
                    (pred_mask_original > 0).mean()
                )
                gt_area_fraction_original = float(
                    gt_area_fractions[i]
                )

                pred_edge = (
                    edge_bin[i]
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
                    ),
                    area_true_fraction=gt_area_fraction_original,
                    area_pred_fraction=pred_area_fraction_original
                )

                save_test_visualization(
                    imgs[i],
                    true_mask,
                    pred_mask,
                    image_names[i],
                    TEST_VIS_DIR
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

    if 'Best_Epoch' in metrics:

        print(
            f"Best Epoch           : "
            f"{int(metrics['Best_Epoch'])}"
        )

        print(
            f"Best Selection Score : "
            f"{metrics['Best_Selection_Score']:.6f}"
        )

        print(
            f"Best Val IoU_FG      : "
            f"{metrics['Best_Val_IoU_FG']:.6f}"
        )

        print(
            f"Best Val BoundaryIoU : "
            f"{metrics['Best_Val_Boundary_IoU']:.6f}"
        )

        print(
            '-' * 70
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


# ============================================================
# 20. Training
# ============================================================

def train_multitask(
    img_folder,
    save_path,
    epochs=60,
    lr=0.0005,
    batch_size=4
):

    print(
        '[INIT] '
        'Attention U-Net Multi-Task Training'
    )

    print(
        'Loss = '
        f'Mask + '
        f'{EDGE_LOSS_WEIGHT:.2f}×Edge '
        f'+ {BOUNDARY_LOSS_WEIGHT:.2f}×Boundary'
    )

    print(
        f'Gradient Clipping = '
        f'{GRAD_CLIP_MAX_NORM:.2f}'
    )

    records = scan_dataset(
        img_folder
    )

    (
        train_records,
        val_records,
        test_records
    ) = grouped_split(
        records,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        seed=SEED
    )

    train_virtual_size = max(
        TRAIN_SAMPLES_PER_EPOCH,
        len(train_records)
    )

    train_ds = MultiTaskDataset(
        train_records,
        is_train=True,
        virtual_size=(
            train_virtual_size
        ),
        return_meta=False
    )

    train_eval_ds = (
        MultiTaskDataset(
            train_records,
            is_train=False,
            virtual_size=None,
            return_meta=True
        )
    )

    val_ds = MultiTaskDataset(
        val_records,
        is_train=False,
        virtual_size=None,
        return_meta=True
    )

    test_ds = MultiTaskDataset(
        test_records,
        is_train=False,
        virtual_size=None,
        return_meta=True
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

    model = MultiTaskAttentionUNet(
        in_channels=3,
        base_c=28
    ).to(
        DEVICE
    )

    model_info = (
        print_model_information(
            model
        )
    )

    criterion = MultiTaskLoss().to(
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

        model.train()

        train_loss_total = 0.0

        train_loss_m = 0.0

        train_loss_e = 0.0

        train_loss_b = 0.0

        for (
            imgs,
            labels
        ) in train_loader:

            imgs = imgs.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            preds = model(
                imgs
            )

            (
                loss,
                l_m,
                l_e,
                l_b
            ) = criterion(
                preds,
                labels
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            # =================================================
            # Gradient clipping
            # Prevent excessively large gradient updates
            # =================================================

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP_MAX_NORM
            )

            optimizer.step()

            train_loss_total += (
                loss.item()
            )

            train_loss_m += (
                l_m
            )

            train_loss_e += (
                l_e
            )

            train_loss_b += (
                l_b
            )

        avg_train_loss = (
            train_loss_total
            /
            len(train_loader)
        )

        avg_train_mask_loss = (
            train_loss_m
            /
            len(train_loader)
        )

        avg_train_edge_loss = (
            train_loss_e
            /
            len(train_loader)
        )

        avg_train_boundary_loss = (
            train_loss_b
            /
            len(train_loader)
        )

        train_metrics = (
            evaluate_metrics_only(
                model,
                train_eval_loader
            )
        )

        model.eval()

        val_loss_total = 0.0

        val_loss_m = 0.0

        val_loss_e = 0.0

        val_loss_b = 0.0

        evaluator = (
            SegmentationEvaluator()
        )

        with torch.no_grad():

            for batch in val_loader:

                imgs = batch[0].to(DEVICE)
                labels = batch[1].to(DEVICE)

                preds_loss = model(
                    imgs
                )

                (
                    loss,
                    l_m,
                    l_e,
                    l_b
                ) = criterion(
                    preds_loss,
                    labels
                )

                val_loss_total += (
                    loss.item()
                )

                val_loss_m += (
                    l_m
                )

                val_loss_e += (
                    l_e
                )

                val_loss_b += (
                    l_b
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
                    _,
                    edge_bin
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
                        edge_bin[i]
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

        avg_val_loss = (
            val_loss_total
            /
            len(val_loader)
        )

        avg_val_mask_loss = (
            val_loss_m
            /
            len(val_loader)
        )

        avg_val_edge_loss = (
            val_loss_e
            /
            len(val_loader)
        )

        avg_val_boundary_loss = (
            val_loss_b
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
            f'Train Loss: '
            f'{avg_train_loss:.4f} | '
            f'Mask:{avg_train_mask_loss:.4f} | '
            f'Edge:{avg_train_edge_loss:.4f} | '
            f'Boundary:{avg_train_boundary_loss:.4f}'
        )

        print(
            f'Val Loss  : '
            f'{avg_val_loss:.4f} | '
            f'Mask:{avg_val_mask_loss:.4f} | '
            f'Edge:{avg_val_edge_loss:.4f} | '
            f'Boundary:{avg_val_boundary_loss:.4f}'
        )

        print(
            'Best Selection Score = '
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
            '=' * 100
        )

        row = {

            'Epoch':
                epoch + 1,

            'Train_Loss':
                avg_train_loss,

            'Train_Loss_Mask':
                avg_train_mask_loss,

            'Train_Loss_Edge':
                avg_train_edge_loss,

            'Train_Loss_Boundary':
                avg_train_boundary_loss,

            'Val_Loss':
                avg_val_loss,

            'Val_Loss_Mask':
                avg_val_mask_loss,

            'Val_Loss_Edge':
                avg_val_edge_loss,

            'Val_Loss_Boundary':
                avg_val_boundary_loss,

            'LR':
                current_lr,

            'Edge_Weight':
                EDGE_LOSS_WEIGHT,

            'Boundary_Weight':
                BOUNDARY_LOSS_WEIGHT,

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

        if (
            selection_score
            >
            best_selection_score
        ):

            best_selection_score = (
                selection_score
            )

            best_epoch = (
                epoch + 1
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
                        v_edge_prob,
                        v_edge_bin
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

                    edge_vis = (
                        v_edge_prob[0]
                        .cpu()
                        .numpy()
                        * 255
                    ).astype(
                        np.uint8
                    )

                    edge_vis = (
                        cv2.applyColorMap(
                            edge_vis,
                            cv2.COLORMAP_JET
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
                            f'_edge.jpg'
                        ),
                        edge_vis
                    )

            except StopIteration:

                pass

    training_time = (
        time.time()
        - training_start_time
    )

    history_df = pd.DataFrame(
        history
    )

    history_df[
        'Is_Best_Epoch'
    ] = (
        history_df[
            'Epoch'
        ]
        == best_epoch
    )

    history_df[
        'Best_Epoch'
    ] = (
        best_epoch
    )

    history_df[
        'Best_Selection_Score'
    ] = (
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
        f'Best Epoch          : '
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

    model_info.update({

        'Best_Epoch':
            int(best_epoch),

        'Best_Selection_Score':
            float(
                best_selection_score
            ),

        'Best_Val_IoU_FG':
            float(
                best_iou_fg
            ),

        'Best_Val_Boundary_IoU':
            float(
                best_boundary_iou
            )
    })

    print(
        '\nLoading best model for '
        'final Train / Val / Test evaluation...'
    )

    best_model = MultiTaskAttentionUNet(
        in_channels=3,
        base_c=28
    ).to(
        DEVICE
    )

    best_model.load_state_dict(
        torch.load(
            save_path,
            map_location=DEVICE
        )
    )

    final_train_metrics, train_area_rows = evaluate_metrics_only(
        best_model, train_eval_loader, return_rows=True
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

    print(
        f'Best Epoch           : '
        f'{best_epoch}'
    )

    print(
        f'Best Selection Score : '
        f'{best_selection_score:.6f}'
    )

    print_metric_block(
        'TRAIN',
        final_train_metrics
    )

    final_val_metrics, val_area_rows = evaluate_metrics_only(
        best_model, val_loader, return_rows=True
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

    print(
        f'Best Epoch           : '
        f'{best_epoch}'
    )

    print(
        f'Best Selection Score : '
        f'{best_selection_score:.6f}'
    )

    print_metric_block(
        'VAL',
        final_val_metrics
    )

    (
        final_test_metrics,
        per_image
    ) = evaluate_test_set(
        best_model,
        test_loader,
        model_info
    )

    # Unified per-image area-fraction results for all three splits.
    train_area_df = pd.DataFrame(train_area_rows)
    val_area_df = pd.DataFrame(val_area_rows)
    test_area_df = pd.read_csv(TEST_PER_IMAGE_PATH)
    train_area_df['Split'] = 'Train'
    val_area_df['Split'] = 'Validation'
    test_area_df['Split'] = 'Test'
    area_columns = [
        'Image', 'Sample_ID', 'Split',
        'GT_AreaFraction_percent', 'Pred_AreaFraction_percent',
        'AreaFraction_Error_pp'
    ]
    all_area_df = pd.concat(
        [train_area_df[area_columns], val_area_df[area_columns], test_area_df[area_columns]],
        ignore_index=True
    )
    all_area_df['AreaFraction_AbsoluteError_pp'] = all_area_df['AreaFraction_Error_pp'].abs()
    all_area_df.to_csv(AREA_FRACTION_PER_IMAGE_PATH, index=False, encoding='utf-8-sig')
    area_summary_df = build_area_fraction_summary(all_area_df)
    area_summary_df.to_csv(AREA_FRACTION_SUMMARY_PATH, index=False, encoding='utf-8-sig')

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
        f'Best Epoch           : '
        f'{best_epoch}'
    )

    print(
        f'Best Selection Score : '
        f'{best_selection_score:.6f}'
    )

    print(
        f'Parameters           : '
        f'{model_info["Parameters"]:,}'
    )

    print(
        f'GFLOPs               : '
        f'{model_info["GFLOPs"]:.4f}'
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
        f'Area fraction per image: '
        f'{AREA_FRACTION_PER_IMAGE_PATH}'
    )

    print(
        f'Area fraction summary : '
        f'{AREA_FRACTION_SUMMARY_PATH}'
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

    return (
        final_test_metrics
    )


# ============================================================
# 21. Main
# ============================================================

if __name__ == '__main__':

    train_multitask(
        IMG_FOLDER,
        CHECKPOINT_PATH,
        epochs=NUM_EPOCHS,
        lr=LEARNING_RATE,
        batch_size=BATCH_SIZE
    )
