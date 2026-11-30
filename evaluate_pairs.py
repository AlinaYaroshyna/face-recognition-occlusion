"""Ocena par (detektor + model rozpoznawania) jako kompletnych systemów weryfikacji.

W odróżnieniu od main.py (jedno zdjęcie testowe) skrypt liczy wskaźniki błędów
na wielu parach zdjęć ze zbioru LFW:

  * FNMR przy ustalonym FMR - próg kalibrowany osobno dla każdej pary algorytmów
    (walidacja krzyżowa 2-krotna), brak detekcji liczony jako odrzucenie,
  * EER, AUC i d' (rozdzielność rozkładów "ta sama osoba" / "inna osoba"),
  * degradacja po nałożeniu syntetycznej okluzji (okulary / maska) na zdjęcie
    testowe - porównanie sparowane, test Wilcoxona,
  * koszt czasowy pary i front Pareto (błąd vs czas).

Oba zdjęcia w parze przechodzą przez TEN SAM detektor, więc wynik opisuje całą
parę algorytmów, a nie niedopasowanie między dwoma detektorami.

Uruchomienie:
    python evaluate_pairs.py --download     # pobiera LFW (~180 MB) do ./dane
    python evaluate_pairs.py                # liczy (wyniki pośrednie są cache'owane)
"""
import argparse
import json
import logging
import os
import pickle
import random
import time
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("deepface").setLevel(logging.ERROR)

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats
from tqdm import tqdm

# =============================================================================
# 1. KONFIGURACJA
# =============================================================================
DATA_DIR = "dane"
LFW_DIR = os.path.join(DATA_DIR, "lfw")
PAIRS_FILE = os.path.join(DATA_DIR, "pairsDevTest.txt")

# Liczba par każdego typu (None = wszystkie z pliku, czyli 500 + 500).
# Więcej par = węższe przedziały ufności, ale dłuższe obliczenia.
N_GENUINE = 300
N_IMPOSTOR = 300
SEED = 0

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
MODELS = ["ArcFace", "Facenet512", "VGG-Face", "SFace", "GhostFaceNet", "Buffalo_L"]

# Warunki: nazwa -> None (zdjęcie oryginalne) albo (typ okluzji, skala).
# Okluzja jest nakładana tylko na DRUGIE zdjęcie pary (zdjęcie testowe).
# Dodając kolejne skale dostajesz krzywą odporności, np.:
#   "okulary_duze": ("okulary", 1.4), "maska": ("maska", 1.0)
CONDITIONS = {
    "czyste": None,
    "okulary": ("okulary", 1.0),
}
BASELINE = "czyste"  # warunek, na którym kalibrowany jest próg

TARGET_FMR = 0.01  # docelowy odsetek fałszywych dopasowań
LANDMARK_DETECTOR = "retinaface"  # wyznacza punkty twarzy do rysowania okluzji
BATCH_SIZE = 32

OUTPUT_DIR = "wyniki_pary"
CACHE_DIR = os.path.join(OUTPUT_DIR, "cache")

LFW_URLS = {
    "lfw.tgz": "https://ndownloader.figshare.com/files/5976018",
    "pairsDevTest.txt": "https://ndownloader.figshare.com/files/5976009",
}


# =============================================================================
# 2. DANE
# =============================================================================
def download_lfw():
    import tarfile
    import urllib.request

    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(PAIRS_FILE):
        print("[..] Pobieranie pairsDevTest.txt")
        urllib.request.urlretrieve(LFW_URLS["pairsDevTest.txt"], PAIRS_FILE)
    if not os.path.isdir(LFW_DIR):
        archive = os.path.join(DATA_DIR, "lfw.tgz")
        if not os.path.exists(archive):
            print("[..] Pobieranie lfw.tgz (~180 MB)")
            with tqdm(unit="B", unit_scale=True) as bar:

                def hook(blocks, block_size, total):
                    bar.total = total if total > 0 else None
                    bar.update(blocks * block_size - bar.n)

                urllib.request.urlretrieve(LFW_URLS["lfw.tgz"], archive, hook)
        print("[..] Rozpakowywanie")
        with tarfile.open(archive) as tar:
            tar.extractall(DATA_DIR, filter="data")
    print(f"[OK] Zbiór LFW gotowy: {LFW_DIR}")


def lfw_path(name, number):
    return f"{name}/{name}_{int(number):04d}.jpg"


def load_pairs():
    """Zwraca (pary tej samej osoby, pary różnych osób) jako listy (ścieżka1, ścieżka2)."""
    genuine, impostor = [], []
    with open(PAIRS_FILE, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) == 3:
                genuine.append((lfw_path(p[0], p[1]), lfw_path(p[0], p[2])))
            elif len(p) == 4:
                impostor.append((lfw_path(p[0], p[1]), lfw_path(p[2], p[3])))
    rng = random.Random(SEED)
    if N_GENUINE is not None and N_GENUINE < len(genuine):
        genuine = rng.sample(genuine, N_GENUINE)
    if N_IMPOSTOR is not None and N_IMPOSTOR < len(impostor):
        impostor = rng.sample(impostor, N_IMPOSTOR)
    return genuine, impostor


def read_image(rel_path):
    img = cv2.imread(os.path.join(LFW_DIR, rel_path))
    if img is None:
        raise FileNotFoundError(f"Nie można otworzyć pliku: {rel_path}")
    return img


def item_key(rel_path, spec):
    return rel_path if spec is None else f"{rel_path}|{spec[0]}|{spec[1]}"


def load_pickle(path, default):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return default


def save_pickle(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


# =============================================================================
# 3. SYNTETYCZNA OKLUZJA
# =============================================================================
def find_landmarks(paths):
    """Punkty twarzy na oryginalnych zdjęciach (cache w JSON). None = nie znaleziono."""
    from deepface import DeepFace

    cache_file = os.path.join(CACHE_DIR, "landmarki.json")
    cache = {}
    if os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            cache = json.load(f)

    todo = [p for p in paths if p not in cache]
    for p in tqdm(todo, desc="Punkty twarzy do okluzji", disable=not todo):
        try:
            objs = DeepFace.extract_faces(
                img_path=read_image(p),
                detector_backend=LANDMARK_DETECTOR,
                enforce_detection=True,
                align=False,
            )
            a = max(objs, key=lambda o: o["facial_area"]["w"] * o["facial_area"]["h"])[
                "facial_area"
            ]
            if a.get("left_eye") is None or a.get("right_eye") is None:
                cache[p] = None
            else:
                cache[p] = {
                    "left_eye": list(a["left_eye"]),
                    "right_eye": list(a["right_eye"]),
                    "nose": list(a["nose"]) if a.get("nose") else None,
                    "box": [a["x"], a["y"], a["w"], a["h"]],
                }
        except Exception:
            cache[p] = None
    if todo:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    return {p: cache[p] for p in paths}


def draw_glasses(img, lm, scale):
    """Ciemne okulary: dwie nieprzezroczyste soczewki, mostek i zauszniki."""
    e1, e2 = sorted(
        [np.array(lm["left_eye"], float), np.array(lm["right_eye"], float)],
        key=lambda e: e[0],
    )
    d = float(np.linalg.norm(e2 - e1))
    if d < 2:
        return img
    u = (e2 - e1) / d
    angle = float(np.degrees(np.arctan2(u[1], u[0])))
    a, b = max(1, int(0.36 * d * scale)), max(1, int(0.27 * d * scale))
    thick = max(1, int(0.06 * d))
    dark = (20, 20, 20)

    def pt(v):
        return int(round(v[0])), int(round(v[1]))

    cv2.line(img, pt(e1), pt(e2), dark, thick, cv2.LINE_AA)
    cv2.line(img, pt(e1 - u * a), pt(e1 - u * (a + 0.45 * d)), dark, thick, cv2.LINE_AA)
    cv2.line(img, pt(e2 + u * a), pt(e2 + u * (a + 0.45 * d)), dark, thick, cv2.LINE_AA)
    for e in (e1, e2):
        cv2.ellipse(img, pt(e), (a, b), angle, 0, 360, dark, -1, cv2.LINE_AA)
    return img


def draw_mask(img, lm, scale):
    """Maseczka: wielokąt od nosa do podbródka na szerokość ramki twarzy."""
    x, y, w, h = lm["box"]
    nose_y = lm["nose"][1] if lm.get("nose") else y + 0.55 * h
    top = nose_y - (scale - 1.0) * 0.15 * h
    pts = np.array(
        [
            [x, top],
            [x + w, top],
            [x + w, y + 0.85 * h],
            [x + 0.5 * w, y + 1.02 * h],
            [x, y + 0.85 * h],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], (235, 215, 190), cv2.LINE_AA)
    return img


OCCLUSIONS = {"okulary": draw_glasses, "maska": draw_mask}


def load_item(rel_path, spec, landmarks):
    img = read_image(rel_path)
    if spec is None:
        return img
    return OCCLUSIONS[spec[0]](img, landmarks[rel_path], spec[1])


# =============================================================================
# 4. DETEKCJA (raz na detektor) I WEKTORY CECH (raz na parę detektor + model)
# =============================================================================
_scrfd_app = None


def scrfd_crop(img):
    """SCRFD (InsightFace) z tym samym wyrównaniem do linii oczu co w DeepFace."""
    global _scrfd_app
    from deepface.models.Detector import FacialAreaRegion
    from deepface.modules import detection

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
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    h, w = img.shape[:2]
    x1, y1 = max(0, int(f.bbox[0])), max(0, int(f.bbox[1]))
    x2, y2 = min(w, int(f.bbox[2])), min(h, int(f.bbox[3]))
    hb, wb = int(0.5 * h), int(0.5 * w)
    bordered = cv2.copyMakeBorder(
        img, hb, hb, wb, wb, cv2.BORDER_CONSTANT, value=[0, 0, 0]
    )
    # kps[0] = oko po lewej stronie obrazu = PRAWE oko osoby (konwencja DeepFace)
    region = FacialAreaRegion(
        x=x1 + wb,
        y=y1 + hb,
        w=x2 - x1,
        h=y2 - y1,
        left_eye=(int(f.kps[1][0]) + wb, int(f.kps[1][1]) + hb),
        right_eye=(int(f.kps[0][0]) + wb, int(f.kps[0][1]) + hb),
        confidence=float(f.det_score),
    )
    face = detection.extract_face(
        facial_area=region,
        img=bordered,
        align=True,
        expand_percentage=0,
        width_border=wb,
        height_border=hb,
        detector_backend="scrfd",
    )
    return face.img


def is_no_face_error(exc):
    return type(exc).__name__ in ("FaceNotDetected", "ImgNotFound") or (
        "could not be detected" in str(exc).lower()
    )


def detect_crop(img, detector):
    """Wyrównany wycinek największej twarzy (BGR, uint8) albo None, gdy brak twarzy."""
    from deepface import DeepFace

    if detector == "scrfd":
        crop = scrfd_crop(img)
    else:
        try:
            objs = DeepFace.extract_faces(
                img_path=img,
                detector_backend=detector,
                enforce_detection=True,
                align=True,
                color_face="bgr",
                normalize_face=False,
            )
        except Exception as e:
            if is_no_face_error(e):
                return None
            raise
        crop = max(
            objs, key=lambda o: o["facial_area"]["w"] * o["facial_area"]["h"]
        )["face"]
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < 2:
        return None
    return np.ascontiguousarray(crop).astype(np.uint8)


def run_detector(detector, items, landmarks):
    """Zwraca cache {"crops": {klucz: PNG lub None}, "ms": {klucz: czas}}."""
    cache_file = os.path.join(CACHE_DIR, f"wycinki_{detector}.pkl")
    cache = load_pickle(cache_file, {"crops": {}, "ms": {}})
    todo = [k for k in items if k not in cache["crops"]]
    if not todo:
        return cache

    # rozgrzewka: ładowanie modelu nie liczy się do czasu
    detect_crop(load_item(*items[todo[0]], landmarks), detector)

    # Błąd na pojedynczym obrazie (np. centerface w DeepFace wywraca się, gdy nic nie
    # wykryje) liczymy jako brak detekcji. Błąd już w rozgrzewce przerywa detektor.
    errors, first_error = 0, ""
    for n, k in enumerate(tqdm(todo, desc=f"Detekcja: {detector}")):
        img = load_item(*items[k], landmarks)
        t0 = time.perf_counter()
        try:
            crop = detect_crop(img, detector)
        except Exception as e:
            crop = None
            errors += 1
            first_error = first_error or f"{type(e).__name__}: {e}"
        cache["ms"][k] = (time.perf_counter() - t0) * 1000
        cache["crops"][k] = None if crop is None else cv2.imencode(".png", crop)[1].tobytes()
        if (n + 1) % 200 == 0:
            save_pickle(cache_file, cache)
    save_pickle(cache_file, cache)
    if errors:
        print(
            f"[WARN] {detector}: {errors} obrazów zakończonych błędem "
            f"(liczone jako brak detekcji). Pierwszy błąd: {first_error}"
        )
    return cache


def embed_crops_buffalo(crops):
    """Buffalo_L z pominięciem błędu DeepFace 0.0.101: biblioteka podaje temu modelowi
    obraz w skali 0-1, a InsightFace oczekuje 0-255, przez co wszystkie wektory cech
    wychodzą niemal identyczne. Reszta przetwarzania jest taka sama jak w DeepFace."""
    from deepface.modules import modeling, preprocessing

    client = modeling.build_model(task="facial_recognition", model_name="Buffalo_L")
    out = []
    for i in range(0, len(crops), BATCH_SIZE):
        batch = [
            (preprocessing.resize_image(c, (112, 112))[0] * 255)[:, :, ::-1].astype(np.uint8)
            for c in crops[i : i + BATCH_SIZE]
        ]
        feats = np.asarray(client.model.get_feat(batch)).reshape(len(batch), -1)
        out += [f.astype(np.float32) for f in feats]
    return out


def embed_crops(crops, model):
    from deepface import DeepFace

    if model == "Buffalo_L":
        return embed_crops_buffalo(crops)

    out = []
    for i in range(0, len(crops), BATCH_SIZE):
        chunk = crops[i : i + BATCH_SIZE]
        res = DeepFace.represent(
            img_path=chunk,
            model_name=model,
            detector_backend="skip",
            enforce_detection=False,
        )
        if len(chunk) == 1:
            res = [res]
        out += [np.asarray(r[0]["embedding"], dtype=np.float32) for r in res]
    return out


def run_model(detector, model, det_cache, keys):
    """Zwraca cache {"emb": {klucz: wektor}, "ms": średni czas na twarz}."""
    cache_file = os.path.join(CACHE_DIR, f"wektory_{detector}_{model}.pkl")
    cache = load_pickle(cache_file, {"emb": {}, "ms": np.nan})
    todo = [
        k for k in keys if det_cache["crops"].get(k) is not None and k not in cache["emb"]
    ]
    if not todo:
        return cache

    crops = [
        cv2.imdecode(np.frombuffer(det_cache["crops"][k], np.uint8), cv2.IMREAD_COLOR)
        for k in todo
    ]
    embed_crops(crops[:1], model)  # rozgrzewka
    t0 = time.perf_counter()
    embs = embed_crops(crops, model)
    cache["ms"] = (time.perf_counter() - t0) * 1000 / len(crops)
    cache["emb"].update(dict(zip(todo, embs)))
    save_pickle(cache_file, cache)
    return cache


# =============================================================================
# 5. METRYKI
# =============================================================================
def cosine_distance(a, b):
    return float(1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def pair_distances(pairs, spec, emb):
    """Odległości par; inf = w którymś zdjęciu nie wykryto twarzy."""
    out = np.full(len(pairs), np.inf)
    for i, (a, b) in enumerate(pairs):
        ea, eb = emb.get(a), emb.get(item_key(b, spec))
        if ea is not None and eb is not None:
            out[i] = cosine_distance(ea, eb)
    return out


def threshold_at_fmr(imp, fmr):
    """Największy próg, przy którym co najwyżej fmr * N par 'impostor' jest dopasowanych."""
    finite = np.sort(imp[np.isfinite(imp)])
    k = int(np.floor(fmr * len(imp)))
    if len(finite) == 0:
        return -np.inf
    if k == 0:
        return float(np.nextafter(finite[0], -np.inf))
    return float(finite[min(k, len(finite)) - 1])


def wilson_interval(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def equal_error_rate(gen, imp):
    thr = np.unique(np.concatenate([gen[np.isfinite(gen)], imp[np.isfinite(imp)]]))
    if len(thr) == 0:
        return np.nan
    fnmr = np.array([(gen > t).mean() for t in thr])
    fmr = np.array([(imp <= t).mean() for t in thr])
    i = int(np.argmin(np.abs(fnmr - fmr)))
    return float((fnmr[i] + fmr[i]) / 2)


def compute_metrics(gen, imp, default_thr):
    """gen / imp: {warunek: tablica odległości}. Zwraca listę wierszy (po jednym na warunek)."""
    fold_g = np.arange(len(gen[BASELINE])) % 2
    fold_i = np.arange(len(imp[BASELINE])) % 2
    rows = []
    for cond in CONDITIONS:
        g, i = gen[cond], imp[cond]
        # Próg z jednej połowy par (warunek bazowy), błędy liczone na drugiej połowie.
        fn = fm = 0
        for fold in (0, 1):
            thr = threshold_at_fmr(imp[BASELINE][fold_i != fold], TARGET_FMR)
            fn += int((g[fold_g == fold] > thr).sum())
            fm += int((i[fold_i == fold] <= thr).sum())
        lo, hi = wilson_interval(fn, len(g))

        gf, jf = g[np.isfinite(g)], i[np.isfinite(i)]
        auc = dprime = np.nan
        if len(gf) > 1 and len(jf) > 1:
            auc = stats.mannwhitneyu(jf, gf).statistic / (len(gf) * len(jf))
            pooled = np.sqrt((gf.var(ddof=1) + jf.var(ddof=1)) / 2)
            dprime = (jf.mean() - gf.mean()) / pooled if pooled > 0 else np.nan

        row = {
            "Condition": cond,
            "N_genuine": len(g),
            "N_impostor": len(i),
            "FTD_pairs_%": round(100 * float(np.mean(~np.isfinite(np.concatenate([g, i])))), 2),
            "FNMR_%": round(100 * fn / len(g), 2),
            "FNMR_lo_%": round(100 * lo, 2),
            "FNMR_hi_%": round(100 * hi, 2),
            "FMR_%": round(100 * fm / len(i), 2),
            "EER_%": round(100 * equal_error_rate(g, i), 2),
            "AUC": round(float(auc), 4),
            "d_prime": round(float(dprime), 3),
            "FNMR_default_thr_%": round(100 * float((g > default_thr).mean()), 2),
            "FMR_default_thr_%": round(100 * float((i <= default_thr).mean()), 2),
            "Median_delta_dist": np.nan,
            "Wilcoxon_p": np.nan,
        }
        if cond != BASELINE:
            both = np.isfinite(g) & np.isfinite(gen[BASELINE])
            delta = g[both] - gen[BASELINE][both]
            if len(delta) >= 10 and np.any(delta != 0):
                row["Median_delta_dist"] = round(float(np.median(delta)), 4)
                row["Wilcoxon_p"] = float(stats.wilcoxon(delta).pvalue)
        rows.append(row)
    return rows


def default_threshold(model):
    from deepface.modules import verification

    return float(verification.find_threshold(model, "cosine"))


# =============================================================================
# 6. WYKRESY
# =============================================================================
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#eef4fd", "#cde2fb", "#86b6ef", "#2a78d6", "#0d366b"]
)
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def pivot_with_means(df, value):
    """Macierz detektor x model z dodatkowym wierszem i kolumną średnich."""
    dets = [d for d in DETECTORS if d in set(df["Detector"])]
    mods = [m for m in MODELS if m in set(df["Model"])]
    t = df.pivot(index="Detector", columns="Model", values=value).reindex(index=dets, columns=mods)
    t["średnia"] = t.mean(axis=1)
    t.loc["średnia"] = t.mean(axis=0)
    return t


def draw_heatmap(ax, table, cmap, norm, title, fmt="{:.1f}"):
    data = table.to_numpy(dtype=float)
    ax.imshow(np.ma.masked_invalid(data), cmap=cmap, norm=norm, aspect="auto")
    ax.set_facecolor("#f0efec")
    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            v = data[r, c]
            if np.isnan(v):
                ax.text(c, r, "–", ha="center", va="center", color=MUTED, fontsize=9)
                continue
            rgb = cmap(norm(v))[:3]
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            is_mean = r == data.shape[0] - 1 or c == data.shape[1] - 1
            ax.text(c, r, fmt.format(v).replace(".", ",").replace("-", "−"), ha="center", va="center", fontsize=9,
                    color="white" if lum < 0.45 else INK,
                    fontweight="bold" if is_mean else "normal")
    ax.set_xticks(range(data.shape[1]), table.columns, rotation=30, ha="right", color=INK)
    ax.set_yticks(range(data.shape[0]), table.index, color=INK)
    ax.tick_params(length=0)
    # oddzielenie wiersza i kolumny średnich
    ax.axhline(data.shape[0] - 1.5, color="white", linewidth=4)
    ax.axvline(data.shape[1] - 1.5, color="white", linewidth=4)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=10)


def plot_fnmr_heatmaps(df, path):
    conds = list(CONDITIONS)
    tables = [pivot_with_means(df[df["Condition"] == c], "FNMR_%") for c in conds]
    vmax = max(1.0, float(np.nanmax([t.to_numpy(dtype=float) for t in tables])))
    norm = plt.Normalize(0, vmax)
    w = 1.0 * len(tables[0].columns) + 2.2
    fig, axes = plt.subplots(1, len(conds), figsize=(w * len(conds), 0.5 * len(tables[0]) + 2.2),
                             dpi=200, squeeze=False)
    for ax, cond, table in zip(axes[0], conds, tables):
        draw_heatmap(ax, table, SEQ, norm, f"Warunek: {cond}")
    fig.suptitle(
        f"FNMR [%] przy FMR = {100 * TARGET_FMR:g}% - odsetek odrzuconych par tej samej osoby "
        "(mniej = lepiej)",
        fontsize=12, color=INK, x=0.01, ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path}")


def plot_degradation(df, path):
    conds = [c for c in CONDITIONS if c != BASELINE]
    if not conds:
        return
    base = pivot_with_means(df[df["Condition"] == BASELINE], "FNMR_%")
    tables = [pivot_with_means(df[df["Condition"] == c], "FNMR_%") - base for c in conds]
    lim = max(1.0, float(np.nanmax(np.abs([t.to_numpy(dtype=float) for t in tables]))))
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    w = 1.0 * len(base.columns) + 2.2
    fig, axes = plt.subplots(1, len(conds), figsize=(w * len(conds), 0.5 * len(base) + 2.2),
                             dpi=200, squeeze=False)
    for ax, cond, table in zip(axes[0], conds, tables):
        draw_heatmap(ax, table, DIV, norm, f"{cond} − {BASELINE}", fmt="{:+.1f}")
    fig.suptitle(
        "Zmiana FNMR [punkty procentowe] po nałożeniu okluzji (wartości dodatnie = pogorszenie)",
        fontsize=12, color=INK, x=0.01, ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path}")


def plot_pareto(df, path):
    cond = list(CONDITIONS)[-1]
    d = df[df["Condition"] == cond].dropna(subset=["Time_ms", "FNMR_%"])
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    mods = [m for m in MODELS if m in set(d["Model"])]
    for n, m in enumerate(mods):
        s = d[d["Model"] == m]
        ax.scatter(s["Time_ms"], s["FNMR_%"], s=55, color=SERIES[n % len(SERIES)],
                   edgecolor="white", linewidth=1.2, label=m, zorder=3)
    # front Pareto: pary, dla których nie istnieje para jednocześnie szybsza i dokładniejsza
    front, best = [], np.inf
    for _, r in d.sort_values(["Time_ms", "FNMR_%"]).iterrows():
        if r["FNMR_%"] < best:
            front.append(r)
            best = r["FNMR_%"]
    ax.step([r["Time_ms"] for r in front], [r["FNMR_%"] for r in front], where="post",
            color=MUTED, linewidth=1.2, linestyle="--", zorder=2, label="Front Pareto")
    ax.set_xscale("log")

    # Etykiety frontu: domyślnie nad punktem, po prawej. Pary, których etykiety
    # nachodziły na inne etykiety lub punkty, mają ręcznie wybrane miejsce
    # w pustym obszarze wykresu (współrzędne danych: czas [ms], FNMR [%], wyrównanie).
    label_pos = {
        ("yolov11n", "Facenet512"): (84, 24.5, "left"),
        ("yolov8n", "Facenet512"): (172, 22.5, "left"),
        ("yolov11n", "Buffalo_L"): (360, 10.5, "right"),
        ("yolov8n", "Buffalo_L"): (360, 5.5, "right"),
    }
    for r in front:
        name = f"{r['Detector']} + {r['Model']}"
        xy = (r["Time_ms"], r["FNMR_%"])
        pos = label_pos.get((r["Detector"], r["Model"]))
        if pos is None:
            ax.annotate(name, xy, xytext=(6, 6), textcoords="offset points",
                        fontsize=8, color=INK)
        else:
            ax.annotate(name, xy, xytext=pos[:2], textcoords="data", ha=pos[2],
                        va="center", fontsize=8, color=INK,
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6,
                                        shrinkA=2, shrinkB=4))
    ax.set_xlabel("Czas jednej weryfikacji [ms] (2 × detekcja + 2 × wektor cech, skala log.)",
                  color=INK)
    ax.set_ylabel(f"FNMR [%] przy FMR = {100 * TARGET_FMR:g}%", color=INK)
    ax.set_title(f"Błąd a koszt obliczeniowy par algorytmów (warunek: {cond})",
                 fontsize=12, color=INK, loc="left", pad=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path}")


def save_occlusion_samples(pairs, landmarks, path, n=6):
    specs = [s for s in CONDITIONS.values()]
    rows = []
    for _, b in pairs[:n]:
        rows.append(np.hstack([cv2.resize(load_item(b, s, landmarks), (200, 200)) for s in specs]))
    if rows:
        cv2.imwrite(path, np.vstack(rows))
        print(f"[OK] {path}  (kolumny: {', '.join(CONDITIONS)})")


# =============================================================================
# 7. URUCHOMIENIE
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", action="store_true", help="pobierz zbiór LFW do ./dane")
    args = parser.parse_args()

    if args.download:
        download_lfw()
    if not (os.path.isdir(LFW_DIR) and os.path.exists(PAIRS_FILE)):
        raise SystemExit(
            f"Brak danych ({LFW_DIR}, {PAIRS_FILE}). Uruchom: python evaluate_pairs.py --download"
        )
    if BASELINE not in CONDITIONS or CONDITIONS[BASELINE] is not None:
        raise SystemExit("BASELINE musi być warunkiem bez okluzji (None) z CONDITIONS.")
    os.makedirs(CACHE_DIR, exist_ok=True)

    genuine, impostor = load_pairs()
    landmarks = {}
    if any(s is not None for s in CONDITIONS.values()):
        landmarks = find_landmarks(sorted({b for _, b in genuine + impostor}))
        before = len(genuine), len(impostor)
        genuine = [p for p in genuine if landmarks[p[1]] is not None]
        impostor = [p for p in impostor if landmarks[p[1]] is not None]
        dropped = before[0] - len(genuine) + before[1] - len(impostor)
        if dropped:
            print(f"[INFO] Pominięto {dropped} par: brak punktów twarzy do narysowania okluzji.")
    print(f"[INFO] Pary: {len(genuine)} tej samej osoby, {len(impostor)} różnych osób.")
    if len(impostor) * TARGET_FMR < 3:
        print("[UWAGA] Mało par 'impostor' względem TARGET_FMR - próg będzie niestabilny.")

    # wszystkie obrazy do przetworzenia: klucz -> (ścieżka, okluzja)
    items = {}
    for a, b in genuine + impostor:
        items[a] = (a, None)
        for spec in CONDITIONS.values():
            items[item_key(b, spec)] = (b, spec)

    save_occlusion_samples(genuine, landmarks, os.path.join(OUTPUT_DIR, "przyklady_okluzji.jpg"))

    metric_rows, dist_rows, det_rows = [], [], []
    for det in DETECTORS:
        try:
            det_cache = run_detector(det, items, landmarks)
        except Exception as e:
            print(f"[ERROR] Detektor {det} pominięty: {type(e).__name__}: {e}")
            continue
        det_ms = float(np.mean([det_cache["ms"][k] for k in items if k in det_cache["ms"]]))
        for cond, spec in CONDITIONS.items():
            keys = [item_key(b, spec) for _, b in genuine + impostor]
            det_rows.append({
                "Detector": det,
                "Condition": cond,
                "Images": len(keys),
                "Detected_%": round(100 * np.mean([det_cache["crops"][k] is not None for k in keys]), 2),
                "Time_ms": round(det_ms, 1),
            })

        for model in MODELS:
            try:
                emb_cache = run_model(det, model, det_cache, list(items))
                thr = default_threshold(model)
            except Exception as e:
                print(f"[ERROR] {det} + {model} pominięte: {type(e).__name__}: {e}")
                continue
            emb = emb_cache["emb"]
            gen = {c: pair_distances(genuine, s, emb) for c, s in CONDITIONS.items()}
            imp = {c: pair_distances(impostor, s, emb) for c, s in CONDITIONS.items()}
            for row in compute_metrics(gen, imp, thr):
                metric_rows.append({
                    "Detector": det,
                    "Model": model,
                    **row,
                    "Time_ms": round(2 * (det_ms + emb_cache["ms"]), 1),
                })
            for cond in CONDITIONS:
                for kind, pairs, d in (("genuine", genuine, gen[cond]), ("impostor", impostor, imp[cond])):
                    for (a, b), v in zip(pairs, d):
                        dist_rows.append((det, model, cond, kind, a, b, v))

    if not metric_rows:
        raise SystemExit("Brak wyników - żadna para algorytmów nie została policzona.")

    df = pd.DataFrame(metric_rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "metryki.csv"), index=False)
    pd.DataFrame(det_rows).to_csv(os.path.join(OUTPUT_DIR, "detekcja.csv"), index=False)
    pd.DataFrame(
        dist_rows, columns=["Detector", "Model", "Condition", "Kind", "Img1", "Img2", "Distance"]
    ).to_csv(os.path.join(OUTPUT_DIR, "odleglosci.csv"), index=False)

    print("\n" + "=" * 100)
    print(pd.DataFrame(det_rows).to_string(index=False))
    print("\n" + "=" * 100)
    cols = ["Detector", "Model", "Condition", "FTD_pairs_%", "FNMR_%", "FNMR_lo_%", "FNMR_hi_%",
            "FMR_%", "EER_%", "d_prime", "Median_delta_dist", "Wilcoxon_p", "Time_ms"]
    print(df[cols].sort_values(["Condition", "FNMR_%"]).to_string(index=False))
    print(
        "\nFNMR/FMR: próg kalibrowany na parach bez okluzji (2-krotna walidacja krzyżowa),"
        "\nbrak detekcji liczony jako odrzucenie pary. AUC i d' tylko dla par z udaną detekcją."
    )

    plot_fnmr_heatmaps(df, os.path.join(OUTPUT_DIR, "fnmr_heatmapa.png"))
    plot_degradation(df, os.path.join(OUTPUT_DIR, "degradacja_heatmapa.png"))
    plot_pareto(df, os.path.join(OUTPUT_DIR, "pareto.png"))


if __name__ == "__main__":
    main()
