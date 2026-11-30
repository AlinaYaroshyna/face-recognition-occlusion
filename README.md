# Robustness of Face Recognition to Occlusion and Face Concealment

Code for my bachelor's thesis (BSc in Cybersecurity, Wrocław University of Science and Technology).

The project asks two questions:

1. **Verification (1:1):** Which combination of face **detector** and face **recognition model** works best, and how much does it degrade when part of the face is covered?
2. **Identification (1:N):** Which everyday concealment methods (mask, cap, glasses, face shapes) actually stop a face recognition system from identifying a person?

## Highlights

- **54 complete pipelines** benchmarked: 9 detectors × 6 recognition models, evaluated as end-to-end systems (both images in a pair pass through the same detector).
- **600 LFW verification pairs** (299 genuine + 300 impostor), with and without landmark-based synthetic occlusion (dark glasses).
- **Biometric metrics, not just accuracy:** FNMR at a fixed false match rate (threshold calibrated with 2-fold cross-validation), confidence intervals, EER, AUC, d′, and a paired **Wilcoxon signed-rank test** for degradation under occlusion.
- **Accuracy vs. latency Pareto front** to choose a practical pipeline.
- **1:N identification** on a custom dataset with 14 concealment variants, photographed from the front and at a 3/4 angle.
- Reproducible: fixed seeds, cached intermediate results (detections, embeddings, landmarks), command-line interface.

## Methods

| Component | Options tested |
|---|---|
| Face detectors | RetinaFace, MTCNN, YOLOv8n, YOLOv11n, YuNet, CenterFace, SSD, OpenCV (Haar), SCRFD |
| Recognition models | ArcFace, FaceNet512, VGG-Face, SFace, GhostFaceNet, InsightFace Buffalo_L |
| Similarity | Cosine distance between embeddings |
| Occlusion | Synthetic glasses drawn from facial landmarks onto the test image only |

## Key results

### Verification on LFW (FNMR at the calibrated threshold, lower is better)

| Detector | Model | FNMR clean | FNMR with glasses | EER clean | AUC clean |
|---|---|---|---|---|---|
| YOLOv8n | Buffalo_L | 3.68% | **4.01%** | **1.67%** | 0.995 |
| MTCNN | Buffalo_L | 3.68% | 5.02% | 2.67% | 0.992 |
| CenterFace | Buffalo_L | 4.01% | 4.68% | 1.67% | 0.995 |
| YOLOv8n | FaceNet512 | 4.68% | 28.09% | 2.34% | 0.997 |
| YOLOv8n | ArcFace | 9.70% | 32.44% | 3.01% | 0.994 |

- **Buffalo_L is by far the most robust model to occlusion:** with glasses, its FNMR barely changes, while ArcFace, FaceNet512 and VGG-Face lose a large share of genuine matches.
- The increase in distance under occlusion is statistically significant for every pipeline (Wilcoxon p < 10⁻¹⁶).
- **YOLOv8n + Buffalo_L** gave the best trade-off between accuracy and speed and was used for the 1:N experiment.

Full results: `wyniki_pary/metryki.csv`, plots: `wyniki_pary/fnmr_heatmapa.png`, `wyniki_pary/degradacja_heatmapa.png`, `wyniki_pary/pareto.png`.

### Identification 1:N (YOLOv8n + Buffalo_L, 10 people, 278 test photos)

"Concealment success" = the system did **not** identify the correct person.

| Concealment | Success |
|---|---|
| Mask, cap, glasses or face shapes alone | 0% |
| Mask + cap / Mask + glasses | 30% |
| Mask + glasses + shapes | 65% |
| **Mask + cap + glasses** | **100%** |

- A single accessory **never** prevented identification.
- The mask had the largest individual effect, but only combinations covering most of the face were effective.

Full results: `wyniki_1n/`, analysis log: `analiza_log.txt`.

## Repository structure

| File | Purpose |
|---|---|
| `evaluate_pairs.py` | Main experiment: 54 detector–model pairs on LFW, metrics, statistical tests, plots |
| `identyfikacja_1n.py` | 1:N identification on the custom dataset |
| `analiza_1n.py` | Tables and plots for the 1:N results |
| `main.py` | Initial single-image benchmark of detectors and models |
| `plots.py`, `draw_bboxes.py` | Helper plots and bounding-box visualisations |

## How to run

```bash
pip install -r requirements.txt

# 1:1 verification on LFW
python evaluate_pairs.py --download   # downloads LFW (~180 MB) to ./dane
python evaluate_pairs.py              # runs the benchmark (results are cached)

# 1:N identification (requires your own dataset, see below)
python identyfikacja_1n.py --dane data
python analiza_1n.py
```

## Data and privacy

- **LFW** (Labeled Faces in the Wild) is a public benchmark and is downloaded by the script; it is not stored in this repository.
- The **custom 1:N dataset contains photos of real people** and is **not published**, nor are the face embeddings computed from it. These are biometric data. Only aggregated results are included.

## Tech stack

Python · DeepFace · InsightFace · Ultralytics YOLO · OpenCV · TensorFlow · PyTorch · ONNX Runtime · NumPy · pandas · SciPy · Matplotlib

## Author

Alina Yaroshyna · [LinkedIn](https://www.linkedin.com/in/yaroshyna-alina) · [GitHub](https://github.com/AlinaYaroshyna)
