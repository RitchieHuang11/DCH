"""Build MIRFLICKR-25K MAT files while retaining images without class labels.

The original make_mirflickr25k.py starts from annotation IDs and therefore
omits images absent from all category files. This version starts from image
files and assigns an all-zero label vector to those images.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from scipy.io import savemat


IMAGE_NAME = re.compile(r"im(\d+)\.jpg", re.IGNORECASE)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("/home/hrc/datasets/cross_modal/mirflickr25k"),
        help="Directory containing mirflickr/ and mirflickr25k_annotations_v080/.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Output directory; defaults to <root-dir>/mat_all.",
    )
    parser.add_argument(
        "--expected-images",
        type=int,
        default=25000,
        help="Expected image count; use 0 to skip this check (default: 25000).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root_dir = args.root_dir.expanduser().resolve()
    image_dir = root_dir / "mirflickr"
    annotation_dir = root_dir / "mirflickr25k_annotations_v080"
    tags_dir = image_dir / "meta" / "tags"
    save_dir = args.save_dir.expanduser().resolve() if args.save_dir else root_dir / "mat_all"

    for path in (image_dir, annotation_dir, tags_dir):
        if not path.is_dir():
            raise FileNotFoundError(f"Required directory is missing: {path}")

    image_paths = {}
    for path in image_dir.iterdir():
        match = IMAGE_NAME.fullmatch(path.name)
        if path.is_file() and match:
            image_id = int(match.group(1))
            if image_id in image_paths:
                raise ValueError(f"Duplicate image ID {image_id}: {path}")
            image_paths[image_id] = path

    if not image_paths:
        raise ValueError(f"No im<ID>.jpg files found in {image_dir}")
    if args.expected_images and len(image_paths) != args.expected_images:
        raise ValueError(
            f"Found {len(image_paths)} images, expected {args.expected_images}; "
            "the image directory may already be filtered or incomplete"
        )

    class_files = sorted(
        path for path in annotation_dir.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and "_r1" not in path.name.lower()
        and not path.name.lower().startswith("readme")
    )
    if not class_files:
        raise ValueError(f"No class annotation files found in {annotation_dir}")

    # Sort by image ID so all three MAT files have the same deterministic row order.
    image_ids = sorted(image_paths)
    row_for_id = {image_id: row for row, image_id in enumerate(image_ids)}
    labels = np.zeros((len(image_ids), len(class_files)), dtype=np.uint8)

    for class_index, class_file in enumerate(class_files):
        with class_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                image_id_text = line.strip()
                if not image_id_text:
                    continue
                image_id = int(image_id_text)
                if image_id not in row_for_id:
                    raise ValueError(
                        f"Annotation {class_file} references missing image ID {image_id}"
                    )
                labels[row_for_id[image_id], class_index] = 1

    paths = np.empty((len(image_ids), 1), dtype=object)
    captions = np.empty((len(image_ids), 1), dtype=object)
    for row, image_id in enumerate(image_ids):
        tag_file = tags_dir / f"tags{image_id}.txt"
        if not tag_file.is_file():
            raise FileNotFoundError(f"Missing tags for image ID {image_id}: {tag_file}")
        paths[row, 0] = str(image_paths[image_id])
        with tag_file.open("r", encoding="utf-8") as handle:
            captions[row, 0] = " ".join(line.strip() for line in handle).strip()

    save_dir.mkdir(parents=True, exist_ok=True)
    savemat(save_dir / "index.mat", {"index": paths})
    savemat(save_dir / "caption.mat", {"caption": captions})
    savemat(save_dir / "label.mat", {"category": labels})

    unlabeled_count = int(np.count_nonzero(labels.sum(axis=1) == 0))
    print(f"Images: {len(image_ids)}")
    print(f"Classes: {len(class_files)}")
    print(f"Images with no class label: {unlabeled_count}")
    print(f"Saved index.mat, caption.mat, label.mat to {save_dir}")


if __name__ == "__main__":
    main()
