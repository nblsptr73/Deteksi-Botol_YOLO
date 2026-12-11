\
from ultralytics import YOLO
import argparse
import cv2
from datetime import datetime
from pathlib import Path
import time


DAMAGE_CLASSES = {"Damaged_Cap", "Damaged_Label", "Dented"}
DISPLAY_NAMES = {
    "Damaged_Cap": "Tutup rusak",
    "Damaged_Label": "Label rusak",
    "Dented": "Penyok",
    "Normal": "Normal",
}


def find_latest_trained_model():
    candidates = sorted(
        Path("runs/detect").glob("**/weights/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            "Bobot best.pt tidak ditemukan di runs/detect. Jalankan train.py terlebih dahulu."
        )
    return candidates[0]


def classify_severity(detected_classes):
    damage_types = set(detected_classes) & DAMAGE_CLASSES
    if len(damage_types) >= 2:
        return "ESTIMASI: SANGAT RUSAK", (40, 40, 230)
    if damage_types:
        return "ESTIMASI: RUSAK RINGAN", (0, 150, 255)
    if "Normal" in detected_classes:
        return "NORMAL", (50, 180, 50)
    return "BOTOL TIDAK TERDETEKSI", (180, 180, 180)


def run_camera(model, camera_index, confidence):
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Kamera indeks {camera_index} tidak dapat dibuka. Pastikan Iriun aktif "
            "dan coba indeks lain dengan --camera-index."
        )

    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    fps = 0.0
    try:
        while True:
            frame_start = time.perf_counter()
            success, frame = camera.read()
            if not success:
                print("Frame kamera tidak terbaca; kamera dihentikan.")
                break

            result = model.predict(
                source=frame,
                conf=confidence,
                imgsz=640,
                verbose=False,
            )[0]
            detections = []
            detected_classes = []
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                score = float(box.conf[0])
                coordinates = box.xyxy[0].cpu().numpy().astype(int)
                detections.append((class_name, score, coordinates))
                detected_classes.append(class_name)

            severity, severity_color = classify_severity(detected_classes)
            for class_name, score, coordinates in detections:
                x1, y1, x2, y2 = coordinates
                color = (0, 150, 255) if class_name in DAMAGE_CLASSES else (50, 180, 50)
                label = f"{DISPLAY_NAMES.get(class_name, class_name)} {score:.0%}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            best_confidence = max((item[1] for item in detections), default=None)
            confidence_text = (
                f"Confidence deteksi tertinggi: {best_confidence:.0%}"
                if best_confidence is not None
                else "Confidence deteksi: -"
            )
            elapsed = time.perf_counter() - frame_start
            current_fps = 1 / elapsed if elapsed > 0 else 0
            fps = current_fps if fps == 0 else 0.8 * fps + 0.2 * current_fps

            cv2.putText(frame, severity, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, severity_color, 2)
            cv2.putText(frame, confidence_text, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Deteksi Botol - tekan q untuk keluar", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def run_camera_photo(model, camera_index, confidence):
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Kamera indeks {camera_index} tidak dapat dibuka. Pastikan Iriun aktif "
            "dan coba indeks lain dengan --camera-index."
        )

    output_dir = Path("runs/detect/foto")
    output_dir.mkdir(parents=True, exist_ok=True)
    captured_result = None
    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Frame kamera tidak terbaca; kamera dihentikan.")
                break

            if captured_result is None:
                display_frame = frame.copy()
                cv2.putText(
                    display_frame,
                    "SPASI: ambil foto | q: keluar",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
            else:
                display_frame = captured_result.copy()
                cv2.putText(
                    display_frame,
                    "SPASI: foto lagi | q: keluar",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("Deteksi Botol - Mode Foto", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                if captured_result is not None:
                    captured_result = None
                    continue

                result = model.predict(
                    source=frame,
                    conf=confidence,
                    imgsz=640,
                    verbose=False,
                )[0]
                detected_classes = [
                    result.names[int(box.cls[0])] for box in result.boxes
                ]
                severity, severity_color = classify_severity(detected_classes)
                captured_result = result.plot()
                cv2.putText(
                    captured_result,
                    severity,
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    severity_color,
                    2,
                )
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = output_dir / f"botol_{timestamp}.jpg"
                cv2.imwrite(str(output_path), captured_result)
                print(f"{severity}; foto hasil disimpan: {output_path}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Deteksi kerusakan kemasan botol")
    parser.add_argument(
        "--source",
        required=True,
        help="Path gambar/video, indeks webcam (misalnya 0), atau 'iriun'",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=1,
        help="Indeks webcam untuk --source iriun (default: 1)",
    )
    parser.add_argument(
        "--mode",
        choices=("realtime", "foto"),
        default="realtime",
        help="Mode deteksi webcam: terus-menerus atau ambil foto",
    )
    parser.add_argument("--model", help="Path bobot model (default: best.pt hasil training terbaru)")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    if args.source.lower() == "iriun":
        source = args.camera_index
    elif args.source.isdecimal():
        source = int(args.source)
    else:
        source = args.source

    try:
        model_path = Path(args.model) if args.model else find_latest_trained_model()
    except FileNotFoundError as error:
        parser.error(str(error))
    if not model_path.is_file():
        parser.error(f"File model tidak ditemukan: {model_path}")

    model = YOLO(str(model_path))
    if isinstance(source, int):
        try:
            if args.mode == "foto":
                run_camera_photo(model, source, args.conf)
            else:
                run_camera(model, source, args.conf)
        except RuntimeError as error:
            parser.error(str(error))
        return

    if args.mode == "foto":
        parser.error("Mode foto hanya dapat digunakan dengan webcam atau --source iriun.")

    model.predict(
        source=source,
        conf=args.conf,
        imgsz=640,
        save=True,
    )

if __name__ == "__main__":
    main()
