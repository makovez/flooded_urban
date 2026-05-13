#!/usr/bin/env python3
from __future__ import annotations

import albumentations as A


def train_transforms_256() -> A.Compose:
    """Augmentations for 256x256 water segmentation patches."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                translate_percent=(-0.06, 0.06),
                scale=(0.88, 1.12),
                rotate=(-20, 20),
                border_mode=0,
                interpolation=1,
                p=0.6,
            ),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(
                        brightness_limit=0.18,
                        contrast_limit=0.18,
                        p=1.0,
                    ),
                    A.RandomGamma(gamma_limit=(85, 120), p=1.0),
                    A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
                ],
                p=0.5,
            ),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.GaussNoise(std_range=(0.02, 0.08), mean_range=(0.0, 0.0), p=1.0),
                    A.MotionBlur(blur_limit=(3, 5), p=1.0),
                ],
                p=0.25,
            ),
        ]
    )


def val_test_transforms_256() -> A.Compose:
    """Deterministic transform for validation and test."""
    return A.Compose([])
