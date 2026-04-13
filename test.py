import argparse
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def read_idx_images(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected image magic number in {path}: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(count, rows, cols)


def read_idx_labels(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected label magic number in {path}: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    if len(data) != count:
        raise ValueError("Label count mismatch.")
    return data


def pick_existing_files(dataset_dir: Path, candidates: list[str]) -> list[Path]:
    found = []
    for name in candidates:
        p = dataset_dir / name
        if p.exists() and p.is_file():
            found.append(p)
    if not found:
        raise FileNotFoundError(f"None of these files exist in {dataset_dir}: {candidates}")
    return found


def load_idx_images_with_fallback(paths: list[Path]) -> tuple[np.ndarray, Path]:
    last_exc = None
    for p in paths:
        try:
            return read_idx_images(p), p
        except PermissionError as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise PermissionError(
            "Unable to read image file due to Windows permission restrictions. "
            "Try moving the dataset folder to Desktop and pass --dataset_dir again."
        ) from last_exc
    raise RuntimeError("Could not load images from candidate files.")


def load_idx_labels_with_fallback(paths: list[Path]) -> tuple[np.ndarray, Path]:
    last_exc = None
    for p in paths:
        try:
            return read_idx_labels(p), p
        except PermissionError as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise PermissionError(
            "Unable to read label file due to Windows permission restrictions. "
            "Try moving the dataset folder to Desktop and pass --dataset_dir again."
        ) from last_exc
    raise RuntimeError("Could not load labels from candidate files.")


def translate(img: Image.Image, tx: float, ty: float) -> Image.Image:
    return img.transform(
        img.size,
        Image.AFFINE,
        data=(1, 0, -tx, 0, 1, -ty),
        resample=Image.BILINEAR,
        fillcolor=0,
    )


def scale_centered(img: Image.Image, scale: float) -> Image.Image:
    w, h = img.size
    cx, cy = w / 2.0, h / 2.0
    inv = 1.0 / scale
    c = cx - inv * cx
    f = cy - inv * cy
    return img.transform(
        img.size,
        Image.AFFINE,
        data=(inv, 0, c, 0, inv, f),
        resample=Image.BILINEAR,
        fillcolor=0,
    )


def shear_x_centered(img: Image.Image, shear_degrees: float) -> Image.Image:
    w, h = img.size
    cy = h / 2.0
    sh = np.tan(np.deg2rad(shear_degrees))
    return img.transform(
        img.size,
        Image.AFFINE,
        data=(1, -sh, sh * cy, 0, 1, 0),
        resample=Image.BILINEAR,
        fillcolor=0,
    )


def scale_x_centered(img: Image.Image, scale_x: float) -> Image.Image:
    w, _ = img.size
    cx = w / 2.0
    inv_x = 1.0 / scale_x
    c = cx - inv_x * cx
    return img.transform(
        img.size,
        Image.AFFINE,
        data=(inv_x, 0, c, 0, 1, 0),
        resample=Image.BILINEAR,
        fillcolor=0,
    )


def build_augmentations() -> list[dict]:
    # Exactly five carefully chosen label-preserving geometric transforms.
    return [
        {
            "type": "Rotation",
            "description": "Rotate by +12 degrees around center.",
            "fn": lambda img: img.rotate(12, resample=Image.BILINEAR, fillcolor=0),
        },
        {
            "type": "Translation",
            "description": "Shift right by 2 px and up by 1 px.",
            "fn": lambda img: translate(img, tx=2, ty=-1),
        },
        {
            "type": "Uniform scaling",
            "description": "Zoom in slightly (scale = 1.10), centered.",
            "fn": lambda img: scale_centered(img, scale=1.10),
        },
        {
            "type": "Shear",
            "description": "Apply mild horizontal shear of +8 degrees.",
            "fn": lambda img: shear_x_centered(img, shear_degrees=8),
        },
        {
            "type": "Aspect stretch",
            "description": "Horizontal stretch (x-scale = 1.12), centered.",
            "fn": lambda img: scale_x_centered(img, scale_x=1.12),
        },
    ]


def select_case_indices(
    labels: np.ndarray, preferred_digit: int, num_cases: int, seed: int, mixed_digits: bool
) -> list[int]:
    rng = np.random.default_rng(seed)
    all_indices = np.arange(len(labels))

    if mixed_digits:
        # Prefer unique digits for clearer visual diversity in each row.
        available_digits = np.unique(labels)
        if len(available_digits) >= num_cases:
            chosen_digits = rng.choice(available_digits, size=num_cases, replace=False)
            picked = []
            for digit in chosen_digits:
                digit_indices = all_indices[labels == digit]
                picked.append(int(rng.choice(digit_indices)))
            rng.shuffle(picked)
            return picked
        picked = rng.choice(all_indices, size=num_cases, replace=False)
        return [int(i) for i in picked]

    preferred_indices = all_indices[labels == preferred_digit]

    if len(preferred_indices) >= num_cases:
        picked = rng.choice(preferred_indices, size=num_cases, replace=False)
        return [int(i) for i in picked]

    # If not enough preferred-digit samples, fill remaining slots with random other digits.
    picked = [int(i) for i in preferred_indices.tolist()]
    remaining_pool = np.setdiff1d(all_indices, np.array(picked, dtype=int), assume_unique=False)
    needed = num_cases - len(picked)
    extra = rng.choice(remaining_pool, size=needed, replace=False)
    picked.extend(int(i) for i in extra)
    rng.shuffle(picked)
    return picked


def create_comparison_table(
    originals: list[np.ndarray],
    labels: list[int],
    augmentations: list[dict],
    output_path: Path,
    show_ui: bool = False,
) -> None:
    rows = len(augmentations) + 1
    fig, axes = plt.subplots(rows, 4, figsize=(14, 2.2 * rows))
    plt.subplots_adjust(wspace=0.25, hspace=0.7)

    headers = ["Augmentation Type", "Transformation Description", "Original Image", "Augmented Image"]
    for col, header in enumerate(headers):
        axes[0, col].axis("off")
        axes[0, col].text(0.5, 0.5, header, ha="center", va="center", fontsize=11, fontweight="bold")

    for i, aug in enumerate(augmentations, start=1):
        original = originals[i - 1]
        label = labels[i - 1]
        original_img = Image.fromarray(original)
        augmented = aug["fn"](original_img)

        axes[i, 0].axis("off")
        axes[i, 0].text(0.5, 0.5, aug["type"], ha="center", va="center", fontsize=10)

        axes[i, 1].axis("off")
        axes[i, 1].text(0.5, 0.5, aug["description"], ha="center", va="center", fontsize=9, wrap=True)

        axes[i, 2].imshow(original, cmap="gray", vmin=0, vmax=255)
        axes[i, 2].set_title(f"Digit = {label}", fontsize=9)
        axes[i, 2].axis("off")

        axes[i, 3].imshow(np.array(augmented), cmap="gray", vmin=0, vmax=255)
        axes[i, 3].axis("off")

    fig.suptitle(
        "MNIST Label-Preserving Data Augmentation (Exactly 5 Geometric Transforms)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    if show_ui:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply five label-preserving augmentations on MNIST and create a comparison table."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=r"C:\Users\aneeq\Downloads\archive (6)",
        help="Folder containing MNIST idx files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="mnist_augmentation_comparison.png",
        help="Output image path for the comparison table.",
    )
    parser.add_argument(
        "--preferred_digit",
        type=int,
        default=3,
        help="Digit to visualize (script uses first matching sample).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed in case preferred digit is not found.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show result UI window (matplotlib figure) after generating output image.",
    )
    parser.add_argument(
        "--mixed_digits",
        action="store_true",
        help="Use different digits across rows for more visual variety.",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    dataset_dir = Path(args.dataset_dir)
    train_image_candidates = pick_existing_files(
        dataset_dir, ["train-images-idx3-ubyte", "train-images.idx3-ubyte"]
    )
    train_label_candidates = pick_existing_files(
        dataset_dir, ["train-labels-idx1-ubyte", "train-labels.idx1-ubyte"]
    )

    images, used_image_path = load_idx_images_with_fallback(train_image_candidates)
    labels, used_label_path = load_idx_labels_with_fallback(train_label_candidates)
    if len(images) != len(labels):
        raise ValueError("Images and labels have different lengths.")

    augmentations = build_augmentations()
    case_indices = select_case_indices(
        labels,
        args.preferred_digit,
        len(augmentations),
        args.seed,
        mixed_digits=args.mixed_digits,
    )
    case_originals = [images[i] for i in case_indices]
    case_labels = [int(labels[i]) for i in case_indices]
    output_path = Path(args.output)

    create_comparison_table(case_originals, case_labels, augmentations, output_path, show_ui=args.show)
    print(f"Saved comparison table to: {output_path.resolve()}")
    print(f"Sample indices used: {case_indices}")
    print(f"Sample labels used:  {case_labels}")
    print(f"Used image file: {used_image_path}")
    print(f"Used label file: {used_label_path}")


if __name__ == "__main__":
    main()
