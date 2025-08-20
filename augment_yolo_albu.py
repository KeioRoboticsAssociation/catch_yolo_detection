"""
回転や色彩を変えたりする
Albumentations
"""

import os, glob, random
from pathlib import Path
import cv2
import albumentations as A
from tqdm import tqdm

# ====== 設定 ======
DATASET_DIR = Path("dataset")  # data.yaml が指す root
SPLIT = "train"                # 'train' のみ増やす
N_AUG_PER_IMAGE = 3            # 1枚から何枚増やすか
SEED = 42

IMG_DIR = DATASET_DIR / "images" / SPLIT
LBL_DIR = DATASET_DIR / "labels" / SPLIT
IMG_EXTS = {".jpg", ".jpeg", ".png"}

random.seed(SEED)

# ====== Albumentations 変換レシピ（まずは無難な構成） ======
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1),
    A.RandomRotate90(p=0.5),
    A.RandomResizedCrop(height=640, width=640, scale=(0.8, 1.0), p=0.5),
    A.RandomBrightnessContrast(p=0.6),
    A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=12, val_shift_limit=12, p=0.6),
    A.GaussianBlur(blur_limit=(3,5), p=0.2),
    A.MotionBlur(blur_limit=3, p=0.2),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=10,
                       border_mode=cv2.BORDER_CONSTANT, value=(0,0,0), p=0.6),
    A.CLAHE(clip_limit=2.0, tile_grid_size=(8,8), p=0.15),
],
    bbox_params=A.BboxParams(
        format="yolo",                # (cx, cy, w, h) 0-1 の正規化
        label_fields=["class_labels"],
        min_visibility=0.3            # 30%以上見えてないと捨てる
    )
)

def read_yolo_labels(label_path):
    boxes, classes = [], []
    if not label_path.exists():
        return boxes, classes
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:5])
            boxes.append([cx, cy, w, h])
            classes.append(cls)
    return boxes, classes

def save_yolo_labels(label_path, boxes, classes):
    with open(label_path, "w") as f:
        for (cx, cy, w, h), cls in zip(boxes, classes):
            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

def main():
    imgs = sorted([p for p in IMG_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS])
    if not imgs:
        print(f"画像が見つかりません: {IMG_DIR}")
        return

    for img_path in tqdm(imgs, desc="Augmenting"):
        rel = img_path.relative_to(IMG_DIR)
        stem = img_path.stem
        lbl_path = LBL_DIR / rel.with_suffix(".txt")

        image = cv2.imread(str(img_path))
        if image is None:
            continue

        bboxes, classes = read_yolo_labels(lbl_path)

        # ラベル無しはスキップ（負例も増やしたいならここを外してOK）
        if not bboxes:
            continue

        for i in range(N_AUG_PER_IMAGE):
            transformed = transform(image=image, bboxes=bboxes, class_labels=classes)
            aug_img = transformed["image"]
            aug_boxes = transformed["bboxes"]
            aug_classes = transformed["class_labels"]

            if not aug_boxes:
                # 変換で全部見えなくなったケースは捨てる
                continue

            # 保存先（同じ train 内に追加）
            out_img_name = f"{stem}_a{i:02d}.jpg"
            out_lbl_name = f"{stem}_a{i:02d}.txt"
            out_img_path = IMG_DIR / rel.parent / out_img_name
            out_lbl_path = LBL_DIR / rel.parent / out_lbl_name
            out_img_path.parent.mkdir(parents=True, exist_ok=True)
            out_lbl_path.parent.mkdir(parents=True, exist_ok=True)

            cv2.imwrite(str(out_img_path), aug_img)
            save_yolo_labels(out_lbl_path, aug_boxes, aug_classes)

    print("✅ 追加データの作成が完了しました。学習を回してください。")

if __name__ == "__main__":
    main()
