"""Identyfikacja 1:N (YOLOv8n + Buffalo_L) - skuteczność metod ukrywania twarzy.

Układ zdjęć:  <dane>/<osoba>/<metoda>_<kąt>.heic,  metoda = nr z tabeli 2.1, kąt: 1 = front, 2 = bok (3/4)
  metoda 1  -> galeria wzorców (twarz odsłonięta),
  metody 2-15 -> zbiór testowy, raportowany osobno dla każdej metody.
Brakujące zdjęcia są dozwolone; liczność każdej metody (N, osoby) trafia do raportu.

Uruchomienie:
    python identyfikacja_1n.py [--dane data] [--prog 0.8433] [--wyniki wyniki_1n] [--galeria min|srednia] [--pomin 1 5/4_1 ...]
"""
import argparse
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

import evaluate_pairs as ep  # ten sam detektor, wyrównanie i poprawiony Buffalo_L co w ocenie par

DETECTOR = "yolov8n"
BASELINE = "baza"
NAME = re.compile(r"^(?P<metoda>\d+)_(?P<kat>[12])$")
ANGLES = {"1": "front", "2": "bok"}
PARTS = ["maseczka", "czapka", "okulary", "ksztalty"]
# Tab. 2.1: wiersz = numer metody, wartość = użyte elementy (indeksy w PARTS)
METHODS = {1: [], 2: [0], 3: [1], 4: [2], 5: [3], 6: [0, 1], 7: [0, 2], 8: [0, 3], 9: [1, 2],
           10: [1, 3], 11: [2, 3], 12: [0, 2, 3], 13: [1, 2, 3], 14: [0, 1, 2], 15: [0, 1, 3]}
STATUSES = ["brak_detekcji", "nieznana", "poprawna", "bledna"]
# 3. najmniejsza odległość z 300 par impostor LFW (yolov8n + Buffalo_L, bez okluzji) = 0.84327 -> FMR 1%.
# Zaokrąglenie w dół (0.843) przesunęłoby próg poniżej tej pary.
TAU = 0.8433
register_heif_opener()


def variant_name(number):
    return BASELINE if number == 1 else f"{number:02d} " + "+".join(PARTS[i] for i in METHODS[number])


def read_image(path):
    return cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB")), cv2.COLOR_RGB2BGR)


def scan(root, skip=()):
    """skip: nazwy katalogów osób ("1") albo zdjęć bez rozszerzenia ("5/4_1") wyłączonych z analizy."""
    rows = []
    for path in sorted(Path(root).glob("*/*")):
        m = NAME.match(path.stem)
        if path.parent.name in skip or f"{path.parent.name}/{path.stem}" in skip:
            continue
        if m and path.suffix.lower() in {".heic", ".jpg", ".jpeg", ".png"} and int(m["metoda"]) in METHODS:
            rows.append({"osoba": path.parent.name, "plik": str(path), "wariant": variant_name(int(m["metoda"])),
                         "kat": ANGLES[m["kat"]]})
    if not rows:
        raise SystemExit(f"Brak zdjęć pasujących do <metoda>_<1|2> w {root}")
    df = pd.DataFrame(rows)
    for person, g in df[df.wariant == BASELINE].groupby("osoba"):
        if set(g.kat) != {"front", "bok"}:
            raise SystemExit(f"{person}: galeria wymaga zdjęć 1_1 i 1_2")
    missing = set(df.osoba) - set(df[df.wariant == BASELINE].osoba)
    if missing:
        raise SystemExit(f"Brak zdjęć bazowych: {sorted(missing)}")
    df["md5"] = [hashlib.md5(Path(p).read_bytes()).hexdigest() for p in df.plik]
    # ten sam plik pod dwiema nazwami = zdjęcie przypisane do złego wariantu
    dup = df[df.md5.duplicated(keep=False)].groupby("md5").plik.apply(list).tolist()
    if dup:
        raise SystemExit(f"Identyczne pliki pod różnymi nazwami: {dup}")
    return df


def embed_all(df, cache_path):
    """Wektory cech {plik: wektor}; zdjęcia bez twarzy pomijane. Cache kluczowany zawartością pliku (MD5)."""
    cache = ep.load_pickle(cache_path, {})
    todo = {r.md5: r.plik for r in df.itertuples() if r.md5 not in cache}
    crops = {}
    for key, path in todo.items():
        crop = ep.detect_crop(read_image(path), DETECTOR)
        print(f"{'ok ' if crop is not None else 'BRAK'} {path}")
        if crop is None:
            cache[key] = None
        else:
            crops[key] = crop
    if crops:
        cache.update(zip(crops, ep.embed_crops_buffalo(list(crops.values()))))
    if todo:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        ep.save_pickle(cache_path, cache)
    return {r.plik: cache[r.md5] for r in df.itertuples() if cache[r.md5] is not None}


def build_gallery(df, emb, mode):
    """min: każde zdjęcie bazowe to osobny wzorzec; srednia: jeden wzorzec na osobę (średnia znormalizowanych wektorów)."""
    base = [(r.osoba, emb[r.plik]) for r in df[df.wariant == BASELINE].itertuples() if r.plik in emb]
    if {person for person, _ in base} != set(df.osoba):
        raise SystemExit("Na zdjęciach bazowych którejś osoby nie wykryto twarzy - galeria niekompletna.")
    if mode == "min":
        return base
    by_person = {}
    for person, vec in base:
        by_person.setdefault(person, []).append(vec / np.linalg.norm(vec))
    return [(person, np.mean(vecs, axis=0)) for person, vecs in by_person.items()]


def person_distances(vec, gallery):
    """Odległość do każdej osoby = minimum po jej wzorcach (galeria uśredniona ma jeden wzorzec na osobę)."""
    best = {}
    for person, ref in gallery:
        best[person] = min(best.get(person, np.inf), ep.cosine_distance(vec, ref))
    return best


def classify(row, emb, gallery, threshold):
    vec = emb.get(row.plik)
    if vec is None:
        return {"status": "brak_detekcji", "d_min": np.nan, "najblizsza": None, "d_wlasciwa": np.nan}
    dist = person_distances(vec, gallery)
    nearest = min(dist, key=dist.get)
    status = "nieznana" if dist[nearest] > threshold else ("poprawna" if nearest == row.osoba else "bledna")
    return {"status": status, "d_min": dist[nearest], "najblizsza": nearest, "d_wlasciwa": dist[row.osoba]}


def summarize(results):
    counts = pd.crosstab(results.wariant, results.status).reindex(columns=STATUSES, fill_value=0)
    n = counts.sum(axis=1)
    out = (100 * counts.div(n, axis=0)).round(1).add_suffix("_%")
    out.insert(0, "N", n)
    out.insert(1, "osoby", results.groupby("wariant").osoba.nunique())
    out["wykryte_%"] = (100 - out["brak_detekcji_%"]).round(1)
    out["sukces_%"] = (100 - out["poprawna_%"]).round(1)
    # podobieństwo do wzorców właściwej osoby; zdjęcia bez detekcji (NaN) pomija mean()
    out["s_srednie"] = (1 - results.d_wlasciwa).groupby(results.wariant).mean().round(3)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dane", default="data")
    p.add_argument("--prog", type=float, default=TAU, help="próg τ (odległość kosinusowa)")
    p.add_argument("--wyniki", default="wyniki_1n")
    p.add_argument("--galeria", choices=["min", "srednia"], default="min",
                   help="min: wzorzec z każdego kąta osobno; srednia: uśredniony wzorzec osoby")
    p.add_argument("--cache", default="wyniki_1n/wektory.pkl", help="plik z zapamiętanymi wektorami cech")
    p.add_argument("--pomin", nargs="*", default=[], help='wyłączone osoby ("1") lub zdjęcia ("5/4_1")')
    args = p.parse_args()

    df = scan(args.dane, set(args.pomin))
    emb = embed_all(df, args.cache)
    gallery = build_gallery(df, emb, args.galeria)

    test = df[df.wariant != BASELINE].reset_index(drop=True)
    results = pd.concat(
        [test, pd.DataFrame([classify(r, emb, gallery, args.prog) for r in test.itertuples()])], axis=1
    )
    summary = summarize(results)
    total = summarize(results.assign(wariant="WSZYSTKIE"))

    out = Path(args.wyniki)
    out.mkdir(exist_ok=True)
    results.to_csv(out / "wyniki_zdjec.csv", index=False)
    summary.to_csv(out / "podsumowanie.csv")
    print(f"\nOsoby: {df.osoba.nunique()}, wzorce: {len(gallery)} ({args.galeria}), "
          f"zdjęcia testowe: {len(test)}, τ = {args.prog}\n")
    print(pd.concat([summary, total]).to_string())


if __name__ == "__main__":
    main()
