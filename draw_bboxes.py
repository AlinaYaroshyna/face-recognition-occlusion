import os
import cv2
from deepface import DeepFace
from ultralytics import YOLO

# --- 1. ЦВЕТОВАЯ ПАЛИТРА ДЛЯ ДЕТЕКТОРОВ (Формат BGR для OpenCV) ---
COLORS = {
    "YOLOv8": (0, 255, 0),  # Зеленый
    "RetinaFace": (255, 0, 0),  # Синий
    "MTCNN": (0, 165, 255),  # Оранжевый
}


def draw_bounding_boxes(image_path, output_path="detector_boxes_comparison.jpg"):
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Не удалось открыть изображение: {image_path}")
        return

    # Делаем копию для рисования
    annotated_img = img.copy()
    h, w, _ = img.shape

    legend_info = []

    # --- A. ДЕТЕКЦИЯ YOLOV8 ---
    try:
        yolo_model = YOLO("yolov8n-face.pt")
        yolo_results = yolo_model(img, verbose=False)[0]

        if len(yolo_results.boxes) > 0:
            best_idx = int(yolo_results.boxes.conf.argmax())
            box = yolo_results.boxes.xyxy[best_idx].cpu().numpy().astype(int)
            conf = float(yolo_results.boxes.conf[best_idx])

            x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), COLORS["YOLOv8"], 2)

            legend_info.append(f"YOLOv8: {conf * 100:.1f}%")
            print(f"[OK] YOLOv8 bbox: [{x1}, {y1}, {x2}, {y2}] ({conf * 100:.1f}%)")
    except Exception as e:
        print(f"[WARNING] YOLOv8 error: {e}")

    # --- B. ДЕТЕКЦИЯ RETINAFACE ---
    try:
        rf_faces = DeepFace.extract_faces(
            img_path=image_path,
            detector_backend="retinaface",
            enforce_detection=False,
        )
        if len(rf_faces) > 0 and rf_faces[0].get("confidence", 0) > 0:
            area = rf_faces[0]["facial_area"]
            conf = rf_faces[0].get("confidence", 1.0)
            x, y, w_box, h_box = area["x"], area["y"], area["w"], area["h"]

            cv2.rectangle(
                annotated_img,
                (x, y),
                (x + w_box, y + h_box),
                COLORS["RetinaFace"],
                2,
            )
            legend_info.append(f"RetinaFace: {conf * 100:.1f}%")
            print(f"[OK] RetinaFace bbox: [{x}, {y}, {x + w_box}, {y + h_box}] ({conf * 100:.1f}%)")
    except Exception as e:
        print(f"[WARNING] RetinaFace error: {e}")

    # --- C. ДЕТЕКЦИЯ MTCNN ---
    try:
        mt_faces = DeepFace.extract_faces(
            img_path=image_path, detector_backend="mtcnn", enforce_detection=False
        )
        if len(mt_faces) > 0 and mt_faces[0].get("confidence", 0) > 0:
            area = mt_faces[0]["facial_area"]
            conf = mt_faces[0].get("confidence", 1.0)
            x, y, w_box, h_box = area["x"], area["y"], area["w"], area["h"]

            cv2.rectangle(
                annotated_img, (x, y), (x + w_box, y + h_box), COLORS["MTCNN"], 2
            )
            legend_info.append(f"MTCNN: {conf * 100:.1f}%")
            print(f"[OK] MTCNN bbox: [{x}, {y}, {x + w_box}, {y + h_box}] ({conf * 100:.1f}%)")
    except Exception as e:
        print(f"[WARNING] MTCNN error: {e}")

    # --- 2. ОТРИСОВКА ЛЕГЕНДЫ В ВЕРХНЕМ УГЛУ ---
    # Создаем полупрозрачную подложку под текст
    overlay = annotated_img.copy()
    start_y = 20
    rect_height = len(legend_info) * 30 + 15
    cv2.rectangle(overlay, (10, 10), (260, rect_height), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(overlay, 0.6, annotated_img, 0.4, 0, annotated_img)

    # Пишем текст легенды
    y_offset = 35
    for text in legend_info:
        det_name = text.split(":")[0]
        color = COLORS.get(det_name, (255, 255, 255))

        # Цветной маркер
        cv2.rectangle(
            annotated_img,
            (20, y_offset - 12),
            (35, y_offset + 3),
            color,
            cv2.FILLED,
        )
        # Текст
        cv2.putText(
            annotated_img,
            text,
            (45, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y_offset += 28

    # --- 3. СОХРАНЕНИЕ ---
    cv2.imwrite(output_path, annotated_img)
    print(f"\n[INFO] Итоговое фото с рамками сохранено в: {output_path}")


if __name__ == "__main__":
    TEST_IMAGE = "test.jpg"  # Укажите имя вашего файла с фото в очках
    draw_bounding_boxes(TEST_IMAGE)