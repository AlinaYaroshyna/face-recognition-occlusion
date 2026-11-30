import logging
import os
import time
import warnings

# --- 1. WYCISZENIE LOGÓW SYSTEMOWYCH ---
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("deepface").setLevel(logging.ERROR)

import cv2
from deepface import DeepFace
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# =============================================================================
# 2. KONFIGURACJA
# =============================================================================

# Zdjęcia bazowe tej samej osoby, BEZ maskowania.
REFERENCE_IMAGES = ["base_front.jpg", "base_side.jpg"]

# Zdjęcia testowe: {nazwa warunku: plik}.
# Dodaj zdjęcie tej samej osoby bez okularów (inne niż bazowe!) - dopiero różnica
# między "bez_okularow" a "okulary" pokazuje wpływ maskowania.
TEST_IMAGES = {
    "okulary": "test.jpg",
    # "bez_okularow": "test_clean.jpg",
}

# Zdjęcia INNYCH osób (pary "impostor"). Im więcej, tym lepiej (min. kilkanaście).
IMPOSTOR_IMAGES = [
    # "other_01.jpg", "other_02.jpg",
]

# Detektor używany ZAWSZE dla zdjęć bazowych i zdjęć innych osób.
# Dzięki temu w teście zmienia się tylko detektor na zdjęciu testowym.
REF_DETECTOR = "retinaface"

# Detektory porównywane na zdjęciu testowym.
# Nazwy YOLO zależą od wersji DeepFace ("yolov8"/"yolov8n", "yolov11n", "yolov12n").
# Zła nazwa nie przerwie skryptu - pojawi się w tabeli jako ERROR z pełnym komunikatem.
# "scrfd" działa przez InsightFace (poza DeepFace), twarz NIE jest wtedy wyrównywana.
# "mediapipe" i "dlib" wymagają doinstalowania dodatkowych pakietów.
DETECTORS = [
    "retinaface",
    "mtcnn",
    "yolov8n",
    "yolov11n",
    "yunet",
    "centerface",
    "ssd",
    "opencv",
    "scrfd",
]

# Modele rozpoznawania. "Buffalo_L" wymaga pakietu insightface.
MODELS = ["ArcFace", "Facenet512", "VGG-Face", "SFace", "GhostFaceNet", "Buffalo_L"]

# Opcjonalnie: ręcznie oznaczona ramka twarzy (x1, y1, x2, y2) -> liczone jest IoU.
GT_BOXES = {
    # "test.jpg": (120, 80, 360, 400),
}

OUTPUT_DIR = "wyniki"


# =============================================================================
# 3. FUNKCJE POMOCNICZE
# =============================================================================
def is_no_face_error(exc):
    """DeepFace zgłasza ValueError zarówno dla braku twarzy, jak i np. złej nazwy
    detektora. Rozróżniamy je po treści komunikatu."""
    return "could not be detected" in str(exc).lower()


def largest_face(objs):
    return max(objs, key=lambda o: o["facial_area"]["w"] * o["facial_area"]["h"])


def cosine_distance(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


_scrfd_app = None


def scrfd_detect(img):
    """Detekcja SCRFD (InsightFace) na CPU. Zwraca ((x1,y1,x2,y2), pewność) lub None."""
    global _scrfd_app
    if _scrfd_app is None:
        from insightface.app import FaceAnalysis

        _scrfd_app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection"],
            providers=["CPUExecutionProvider"],
        )
        _scrfd_app.prepare(ctx_id=-1, det_size=(640, 640))

    faces = _scrfd_app.get(img)
    if not faces:
        return None
    face = max(
        faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    )
    h, w = img.shape[:2]
    x1, y1, x2, y2 = face.bbox.astype(int)
    box = (max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2)))
    return box, float(face.det_score)


def detect_face(img_path, detector):
    """Jedna detekcja -> ((x1,y1,x2,y2), pewność). Brak twarzy = ValueError."""
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Nie można otworzyć pliku: {img_path}")
    h, w = img.shape[:2]

    if detector == "scrfd":
        out = scrfd_detect(img)
        if out is None:
            raise ValueError("Face could not be detected (SCRFD)")
        return out

    objs = DeepFace.extract_faces(
        img_path=img_path,
        detector_backend=detector,
        enforce_detection=True,
        align=False,
    )
    obj = largest_face(objs)
    a = obj["facial_area"]
    box = (
        max(0, a["x"]),
        max(0, a["y"]),
        min(w, a["x"] + a["w"]),
        min(h, a["y"] + a["h"]),
    )
    return box, float(obj.get("confidence") or 0.0)


def buffalo_embedding(face_bgr):
    """Buffalo_L z pominięciem błędu DeepFace 0.0.101: biblioteka podaje temu modelowi
    obraz w skali 0-1, a InsightFace oczekuje 0-255, przez co wszystkie wektory cech
    wychodzą niemal identyczne (każda osoba 'pasuje' do każdej)."""
    from deepface.modules import modeling, preprocessing

    client = modeling.build_model(task="facial_recognition", model_name="Buffalo_L")
    x = preprocessing.resize_image(np.asarray(face_bgr), (112, 112))[0] * 255
    x = x[:, :, ::-1].astype(np.uint8)
    return np.asarray(client.model.get_feat(x)).flatten().tolist()


def embed(img_path, model, detector):
    """Wektor cech największej twarzy. Brak twarzy = ValueError."""
    if detector == "scrfd":
        (x1, y1, x2, y2), _ = detect_face(img_path, "scrfd")
        crop = cv2.imread(img_path)[y1:y2, x1:x2]
        if model == "Buffalo_L":
            return buffalo_embedding(crop)
        objs = DeepFace.represent(
            img_path=crop,
            model_name=model,
            detector_backend="skip",
            enforce_detection=False,
        )
        return objs[0]["embedding"]

    if model == "Buffalo_L":
        objs = DeepFace.extract_faces(
            img_path=img_path,
            detector_backend=detector,
            enforce_detection=True,
            align=True,
            color_face="bgr",
            normalize_face=False,
        )
        return buffalo_embedding(largest_face(objs)["face"])

    objs = DeepFace.represent(
        img_path=img_path,
        model_name=model,
        detector_backend=detector,
        enforce_detection=True,
        align=True,
    )
    return largest_face(objs)["embedding"]


def get_threshold(model, any_embedding):
    """Próg decyzyjny DeepFace dla danego modelu i odległości kosinusowej."""
    try:
        res = DeepFace.verify(
            img1_path=any_embedding,
            img2_path=any_embedding,
            model_name=model,
            distance_metric="cosine",
            silent=True,
        )
        return float(res["threshold"])
    except Exception:
        from deepface.modules import verification

        return float(verification.find_threshold(model, "cosine"))


# =============================================================================
# 4. ETAP 1: DETEKTORY
# =============================================================================
def benchmark_detectors():
    print("=" * 100)
    print("ETAP 1: PORÓWNANIE DETEKTORÓW TWARZY")
    print("=" * 100)

    rows = []
    for condition, path in TEST_IMAGES.items():
        for det in DETECTORS:
            row = {
                "Condition": condition,
                "Detector": det,
                "Status": "DETECTED",
                "Confidence": np.nan,
                "BBox": None,
                "IoU": np.nan,
                "Time_ms": np.nan,
                "Error": "",
            }
            try:
                detect_face(path, det)  # rozgrzewka: ładowanie modelu nie liczy się do czasu
                t0 = time.perf_counter()
                box, conf = detect_face(path, det)
                row["Time_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                row["Confidence"] = round(conf, 4)
                row["BBox"] = list(box)
                if path in GT_BOXES:
                    row["IoU"] = round(iou(box, GT_BOXES[path]), 3)
            except ValueError as e:
                if is_no_face_error(e):
                    row["Status"] = "NO_FACE"
                else:
                    row["Status"], row["Error"] = "ERROR", str(e)
            except Exception as e:
                row["Status"], row["Error"] = "ERROR", f"{type(e).__name__}: {e}"
            rows.append(row)

    df = pd.DataFrame(rows)
    print(df.drop(columns=["Error"]).to_string(index=False))
    for _, r in df[df["Status"] == "ERROR"].iterrows():
        print(f"[ERROR] {r['Detector']}: {r['Error']}")
    print(
        "\nUwaga: pewność (Confidence) różnych detektorów nie jest wprost porównywalna."
    )
    print("=" * 100 + "\n")
    return df


# =============================================================================
# 5. ETAP 2: ROZPOZNAWANIE
# =============================================================================
def benchmark_recognition():
    print("=" * 100)
    print("ETAP 2: PORÓWNANIE MODELI ROZPOZNAWANIA (detektor zmienia się tylko na zdjęciu testowym)")
    print("=" * 100)

    rows = []
    summary = []

    for model in MODELS:
        # --- wektory bazowe: zawsze ten sam detektor ---
        refs = []
        for ref_path in REFERENCE_IMAGES:
            try:
                refs.append(embed(ref_path, model, REF_DETECTOR))
            except Exception as e:
                print(f"[WARN] {model}: zdjęcie bazowe {ref_path} pominięte ({e})")
        if not refs:
            print(f"[ERROR] {model}: brak wektorów bazowych, model pominięty.")
            continue

        try:
            threshold = get_threshold(model, refs[0])
        except Exception as e:
            print(f"[ERROR] {model}: nie udało się pobrać progu ({e}), model pominięty.")
            continue

        # --- inne osoby (impostor) ---
        imp_dists = []
        for imp_path in IMPOSTOR_IMAGES:
            try:
                e_imp = embed(imp_path, model, REF_DETECTOR)
                imp_dists.append(min(cosine_distance(r, e_imp) for r in refs))
            except Exception as e:
                print(f"[WARN] {model}: zdjęcie innej osoby {imp_path} pominięte ({e})")

        summary.append(
            {
                "Model": model,
                "Threshold": round(threshold, 4),
                "Impostors": len(imp_dists),
                "False_Matches": sum(d <= threshold for d in imp_dists),
                "Min_Impostor_Dist": round(min(imp_dists), 4) if imp_dists else np.nan,
            }
        )

        # --- zdjęcia testowe ---
        for condition, path in TEST_IMAGES.items():
            for det in DETECTORS:
                row = {
                    "Condition": condition,
                    "Detector": det,
                    "Model": model,
                    "Status": "OK",
                    "Distance": np.nan,
                    "Threshold": round(threshold, 4),
                    "Dist/Thr": np.nan,
                    "Similarity": np.nan,
                    "Verdict": "-",
                    "Error": "",
                }
                try:
                    e_test = embed(path, model, det)
                    dist = min(cosine_distance(r, e_test) for r in refs)
                    row["Distance"] = round(dist, 4)
                    row["Dist/Thr"] = round(dist / threshold, 3)
                    row["Similarity"] = round(1.0 - dist, 4)
                    row["Verdict"] = "MATCH" if dist <= threshold else "NO MATCH"
                except ValueError as e:
                    if is_no_face_error(e):
                        row["Status"] = "NO_FACE"
                    else:
                        row["Status"], row["Error"] = "ERROR", str(e)
                except Exception as e:
                    row["Status"], row["Error"] = "ERROR", f"{type(e).__name__}: {e}"
                rows.append(row)

    df = pd.DataFrame(rows)
    df_summary = pd.DataFrame(summary)

    if not df.empty:
        print(df.drop(columns=["Error"]).to_string(index=False))
        for _, r in df[df["Status"] == "ERROR"].iterrows():
            print(f"[ERROR] {r['Detector']} + {r['Model']}: {r['Error']}")
    print("\nPROGI I PARY 'IMPOSTOR' (inne osoby vs zdjęcia bazowe):")
    print(df_summary.to_string(index=False))
    print("\nDist/Thr < 1 oznacza dopasowanie; wartość ta jest porównywalna między modelami.")
    print("=" * 100 + "\n")
    return df, df_summary


# =============================================================================
# 6. ETAP 3: WYKRES
# =============================================================================
def generate_plot(df, df_summary, condition, output_filename):
    data = df[df["Condition"] == condition]
    models = [m for m in MODELS if m in set(data["Model"])]
    if not models:
        print(f"[WARN] Brak danych do wykresu dla warunku: {condition}")
        return

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(max(12, 2.2 * len(models)), 6.5), dpi=300)

    n = len(DETECTORS)
    group_width = 0.84
    width = group_width / n
    x = np.arange(len(models))
    cmap = plt.get_cmap("tab10")

    for i, det in enumerate(DETECTORS):
        for j, model in enumerate(models):
            sel = data[(data["Detector"] == det) & (data["Model"] == model)]
            if sel.empty:
                continue
            r = sel.iloc[0]
            xpos = x[j] - group_width / 2 + (i + 0.5) * width
            if r["Status"] == "OK":
                val = max(0.0, r["Similarity"])
                ax.bar(
                    xpos,
                    val,
                    width,
                    color=cmap(i % 10),
                    edgecolor="black",
                    linewidth=0.6,
                    label=det if j == 0 else None,
                )
                ax.text(xpos, val + 0.01, f"{val:.2f}", ha="center", va="bottom",
                        fontsize=6, rotation=90)
            else:
                # brak detekcji / błąd: wyraźnie odróżnione od niskiego podobieństwa
                ax.bar(xpos, 0, width, color=cmap(i % 10), label=det if j == 0 else None)
                mark = "brak twarzy" if r["Status"] == "NO_FACE" else "błąd"
                ax.text(xpos, 0.01, mark, ha="center", va="bottom", fontsize=6,
                        rotation=90, color="red")

    # próg każdego modelu osobno + najbardziej podobna inna osoba
    for j, model in enumerate(models):
        s = df_summary[df_summary["Model"] == model].iloc[0]
        left, right = x[j] - group_width / 2, x[j] + group_width / 2
        ax.hlines(1.0 - s["Threshold"], left, right, colors="red", linestyles="--",
                  linewidth=1.5, label="Próg decyzyjny modelu" if j == 0 else None)
        if not np.isnan(s["Min_Impostor_Dist"]):
            ax.hlines(1.0 - s["Min_Impostor_Dist"], left, right, colors="black",
                      linestyles=":", linewidth=1.5,
                      label="Najbardziej podobna inna osoba" if j == 0 else None)

    ax.set_ylabel("Podobieństwo kosinusowe (1 − odległość)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Podobieństwo do zdjęć bazowych wg detektora i modelu (warunek: {condition})",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Wykres zapisany: {output_filename}")


# =============================================================================
# 7. URUCHOMIENIE
# =============================================================================
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df_det = benchmark_detectors()
    df_det.to_csv(os.path.join(OUTPUT_DIR, "detektory.csv"), index=False)

    df_rec, df_sum = benchmark_recognition()
    df_rec.to_csv(os.path.join(OUTPUT_DIR, "rozpoznawanie.csv"), index=False)
    df_sum.to_csv(os.path.join(OUTPUT_DIR, "progi_i_impostorzy.csv"), index=False)

    for cond in TEST_IMAGES:
        generate_plot(
            df_rec, df_sum, cond, os.path.join(OUTPUT_DIR, f"porownanie_{cond}.png")
        )