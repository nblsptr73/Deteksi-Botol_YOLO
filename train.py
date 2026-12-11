\
import random
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


def augment_image(image, variant, randomizer, noise_generator):
    if variant == 1:
        return cv2.convertScaleAbs(
            image,
            alpha=randomizer.uniform(0.8, 1.2),
            beta=randomizer.randint(-25, 25),
        )

    if variant == 2:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + randomizer.uniform(-8, 8)) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * randomizer.uniform(0.75, 1.25), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * randomizer.uniform(0.75, 1.25), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if randomizer.random() < 0.5:
        return cv2.GaussianBlur(image, (3, 3), 0)

    noise = noise_generator.normal(0, 7, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def prepare_augmented_dataset(project_root, seed):
    dataset_root = project_root / "dataset"
    source_images = sorted((dataset_root / "images/train").glob("*"))
    if not source_images:
        raise FileNotFoundError("Tidak ada gambar training di dataset/images/train.")

    output_root = (
        project_root
        / "runs/augmentation"
        / f"botol_4x_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )
    output_images = output_root / "images/train"
    output_labels = output_root / "labels/train"
    output_images.mkdir(parents=True)
    output_labels.mkdir(parents=True)

    randomizer = random.Random(seed)
    noise_generator = np.random.default_rng(seed)
    for image_path in source_images:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Gambar tidak dapat dibaca: {image_path}")

        label_path = dataset_root / "labels/train" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Label tidak ditemukan untuk {image_path.name}: {label_path}")

        shutil.copy2(image_path, output_images / image_path.name)
        shutil.copy2(label_path, output_labels / label_path.name)
        for variant in range(1, 4):
            augmented = augment_image(image, variant, randomizer, noise_generator)
            augmented_name = f"{image_path.stem}_aug{variant}{image_path.suffix.lower()}"
            augmented_path = output_images / augmented_name
            if not cv2.imwrite(str(augmented_path), augmented):
                raise OSError(f"Gambar augmentasi gagal disimpan: {augmented_path}")
            shutil.copy2(label_path, output_labels / f"{Path(augmented_name).stem}.txt")

    data_config = yaml.safe_load((project_root / "data.yaml").read_text(encoding="utf-8"))
    data_config["path"] = str(output_root.resolve())
    data_config["train"] = "images/train"
    data_config["val"] = str((dataset_root / "images/valid").resolve())
    data_config["test"] = str((dataset_root / "images/test").resolve())
    augmented_data = output_root / "data.yaml"
    augmented_data.write_text(
        yaml.safe_dump(data_config, sort_keys=False),
        encoding="utf-8",
    )
    print(f"Dataset training 4x siap: {len(source_images)} menjadi {len(source_images) * 4} gambar.")
    return augmented_data

def main():
    project_root = Path(__file__).resolve().parent
    augmented_data = prepare_augmented_dataset(project_root, seed=42)
    model = YOLO(str(project_root / "yolo11n.pt"))
    model.train(
        data=str(augmented_data),
        epochs=150,
        imgsz=640,
        batch=16,
        project=str(project_root / "runs/detect"),
        name="botol",
        patience=30,
        degrees=8.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        hsv_s=0.5,
        hsv_v=0.4,
        mosaic=0.8,
        mixup=0.05,
        close_mosaic=15,
        seed=42,
        plots=True,
    )

if __name__ == "__main__":
    main()
