"""Identyfikacja 1:N (YOLOv8n + Buffalo_L) - skuteczność metod ukrywania twarzy.

Układ zdjęć:  <dane>/<osoba>/<wariant>_<kąt>_<nr>.jpg,  kąt: front | bok (3/4)
  wariant "baza"  -> galeria wzorców (zdjęcia odsłoniętej twarzy),
  wariant "bez"   -> zdjęcia kontrolne bez ukrywania, odniesienie dla Δs,
  pozostałe       -> metody ukrywania, raportowane osobno dla każdego wariantu.

Uruchomienie:
    python identyfikacja_1n_poprawiona.py [--dane dane/wlasne] [--kontrola bez] [--prog 0.8433] [--wyniki wyniki_1n]
"""
import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import evaluate_pairs as ep  # ten sam detektor, wyrównanie i poprawiony Buffalo_L co w ocenie par

DETECTOR = "yolov8n"
BASELINE = "baza"
NAME = re.compile(r"^(?P<wariant>.+)_(?P<kat>front|bok)_(?P<nr>\d+)$")
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
PHOTO_KEY = ["osoba", "kat", "nr"]
STATUSES = ["brak_detekcji", "nieznana", "poprawna", "bledna"]


def scan(root):
    rows, skipped = [], []
    for path in sorted(p for p in Path(root).glob("*/*") if p.is_file()):
        m = NAME.match(path.stem)
        if m and path.suffix.lower() in IMAGE_EXT:
            rows.append({"osoba": path.parent.name, "plik": str(path), **m.groupdict()})
        else:
            skipped.append(f"{path.parent.name}/{path.name}")
    if skipped:
        print(f"[UWAGA] Pominięto {len(skipped)} plików o nazwie spoza wzorca: {skipped}")
    if not rows:
        raise SystemExit(f"Brak zdjęć pasujących do <wariant>_<front|bok>_<nr> w {root}")

    df = pd.DataFrame(rows)
    dup = df[df.duplicated(PHOTO_KEY + ["wariant"], keep=False)]
    if not dup.empty:
        raise SystemExit(f"Powtórzone zdjęcia (ta sama osoba, wariant, kąt, nr): {dup.plik.tolist()}")
    for person, g in df[df.wariant == BASELINE].groupby("osoba"):
        if set(g.kat) != {"front", "bok"}:
            raise SystemExit(f"{person}: galeria wymaga zdjęć baza_front i baza_bok")
    missing = set(df.osoba) - set(df[df.wariant == BASELINE].osoba)
    if missing:
        raise SystemExit(f"Brak zdjęć bazowych: {sorted(missing)}")
    return df


def embed_all(df):
    crops = {}
    for path in df.plik:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        crop = ep.detect_crop(img, DETECTOR)
        print(f"{'ok ' if crop is not None else 'BRAK'} {path}")
        if crop is not None:
            crops[path] = crop
    return dict(zip(crops, ep.embed_crops_buffalo(list(crops.values()))))


def build_gallery(df, emb):
    base = df[df.wariant == BASELINE]
    lost = base[~base.plik.isin(emb)].plik.tolist()
    if lost:
        print(f"[UWAGA] Brak twarzy na zdjęciach bazowych, osoba ma mniej wzorców: {lost}")
    gallery = [(r.osoba, emb[r.plik]) for r in base.itertuples() if r.plik in emb]
    if {person for person, _ in gallery} != set(df.osoba):
        raise SystemExit("Co najmniej jedna osoba nie ma żadnego wzorca - galeria niekompletna.")
    return gallery


def person_distances(vec, gallery):
    """Odległość do każdej osoby = minimum po jej wzorcach (wektorów nie uśredniamy)."""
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


def add_delta_s(results, control):
    """Δs parami: zdjęcie z metodą vs zdjęcie kontrolne tej samej osoby, kąta i numeru.

    NaN, gdy brak pary kontrolnej albo twarzy nie wykryto na którymś z dwóch zdjęć.
    """
    results = results.assign(s=1 - results.d_wlasciwa)
    ctrl = results[results.wariant == control].set_index(PHOTO_KEY).s
    keys = pd.MultiIndex.from_frame(results[PHOTO_KEY])
    unpaired = results[(results.wariant != control) & ~keys.isin(ctrl.index)]
    if not unpaired.empty:
        print(f"[UWAGA] {len(unpaired)} zdjęć bez zdjęcia kontrolnego (pominięte w Δs): {unpaired.plik.tolist()}")
    return results.assign(delta_s=results.s - ctrl.reindex(keys).to_numpy())


def summarize(results):
    counts = pd.crosstab(results.wariant, results.status).reindex(columns=STATUSES, fill_value=0)
    n = counts.sum(axis=1)
    hidden = n - counts.poprawna
    pct = lambda k: (100 * k.div(n, axis=0)).round(1)

    out = pct(counts).add_suffix("_%")
    out.insert(0, "N", n)
    out["wykryte_%"] = pct(n - counts.brak_detekcji)
    out["nie_rozpoznano_%"] = pct(counts.nieznana + counts.bledna)
    out["sukces_%"] = pct(hidden)
    ci = np.array([ep.wilson_interval(k, m) for k, m in zip(hidden, n)])
    out["sukces_lo_%"], out["sukces_hi_%"] = (100 * ci.T).round(1)
    delta = results.groupby("wariant").delta_s
    out["delta_s"] = delta.mean().round(3)
    out["n_delta"] = delta.count()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dane", default="dane/wlasne")
    p.add_argument("--kontrola", default="bez", help="wariant bez ukrywania twarzy (odniesienie dla Δs)")
    # 0.8433 = 3. najmniejsza odległość z 300 par LFW różnych osób (FMR 1%); 0.843 daje już FMR 0,67%
    p.add_argument("--prog", type=float, default=0.8433, help="próg τ (odległość kosinusowa)")
    p.add_argument("--wyniki", default="wyniki_1n")
    args = p.parse_args()

    df = scan(args.dane)
    if args.kontrola not in set(df.wariant):
        raise SystemExit(f"Brak wariantu kontrolnego '{args.kontrola}'. Warianty: {sorted(set(df.wariant))}")

    emb = embed_all(df)
    gallery = build_gallery(df, emb)
    test = df[df.wariant != BASELINE].reset_index(drop=True)
    results = pd.concat(
        [test, pd.DataFrame([classify(r, emb, gallery, args.prog) for r in test.itertuples()])], axis=1
    )
    results = add_delta_s(results, args.kontrola)
    methods = results[results.wariant != args.kontrola]
    summary = pd.concat([summarize(results), summarize(methods.assign(wariant="WSZYSTKIE_METODY"))])

    out = Path(args.wyniki)
    out.mkdir(exist_ok=True)
    results.to_csv(out / "wyniki_zdjec.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "podsumowanie.csv", encoding="utf-8-sig")
    print(f"\nOsoby: {df.osoba.nunique()}, wzorce: {len(gallery)}, zdjęcia testowe: {len(test)}, τ = {args.prog}\n")
    print(summary.to_string())


if __name__ == "__main__":
    main()
