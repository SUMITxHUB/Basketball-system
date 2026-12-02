# 🏀 Basketball Player Detection & Tracking System

A computer vision pipeline that detects and tracks basketball players in match footage, with a Streamlit web interface. A fine-tuned **RF-DETR-Small** detector finds players, referees, the ball and the rim; **ByteTrack** keeps the same ID on each player across frames.

![Players tracked with stable IDs, referee and rim detected](docs/demo.gif)

*Each player keeps the same ID and color across frames; referees are labeled REF, the rim is boxed in red.*

---

## Features

**In the app (working)**
- **Player detection**: fine-tuned RF-DETR-Small, 10 classes
- **Player tracking**: ByteTrack, one stable ID per player; action classes (jump shot, layup, block…) are merged into "player" so a player keeps their ID mid-action
- **Referees, ball and rim**: referees boxed in grey, ball marked, rim boxed
- **Made-shot counter**: counts `ball-in-basket` detections (not yet validated, see Limitations)
- **Streamlit app**: upload a clip (first 30 s are used), watch progress, view and download the tracked video

**Prototype notebook (not in the app yet)**: `notebooks/sam2_teams_jerseys.ipynb`
- SAM2 segmentation and tracking
- Team clustering (SigLIP embeddings + K-means, via Roboflow's `sports` library)
- Jersey-number reading

---

## Results

Detector trained on *basketball-player-detection-3* for 30 epochs on a Colab T4 GPU (45 min), evaluated on the 94-image test split:

| Metric | Score |
|---|---|
| **mAP@50** | **0.792** |
| mAP@50:95 | 0.532 |

AP@50 per class: player 0.980 · rim 0.979 · referee 0.975 · player-jump-shot 0.846 · number 0.740 · player-shot-block 0.731 · ball 0.715 · player-in-possession 0.599 · ball-in-basket 0.562. (`player-layup-dunk` has no examples in the test split.)

An earlier 10-epoch run (RF-DETR 1.2.1) scored mAP@50 0.591 on a 94-image test split. The two runs differ in library version and epochs, so this is not a controlled comparison.

**Speed** (CPU laptop, 1080p 60 fps clip, 285 frames):

| Detector runs on | Time | Player IDs |
|---|---|---|
| every frame | 135 s | 10 |
| every 3rd frame | 58 s | 7 |

---

## Getting Started

Requires Python 3.12 (tested on Windows, CPU only).

```bash
git clone https://github.com/SUMITxHUB/Basketball-system.git
cd Basketball-system
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Get the model
The trained model (`checkpoint_best_ema.pth`, ~120 MB) is not stored in this repo. Train it with `notebooks/train_basketball.ipynb` on Colab (steps are in the notebook), then put it at:

```
models/checkpoint_best_ema.pth
```

Without it, the app falls back to generic COCO person detection (which also boxes referees and fans).

### Run the app
```bash
streamlit run app.py --server.address localhost
```
Open `http://localhost:8501`, upload a clip and click **Analyze Video**.

### Or run from the command line
```bash
python core.py my_clip.mp4 --checkpoint models/checkpoint_best_ema.pth -o outputs/tracked.mp4
python core.py my_clip.mp4 --checkpoint models/checkpoint_best_ema.pth --every 3   # faster
```

---

## Project Structure

```
Basketball-system/
├── app.py                          # Streamlit app
├── core.py                         # detection + tracking + video output
├── notebooks/
│   ├── train_basketball.ipynb      # train the detector on Colab
│   └── sam2_teams_jerseys.ipynb    # SAM2, team clustering, jersey numbers (prototype)
├── scripts/check_model.py          # test which Roboflow models an API key can use
├── models/                         # trained .pth goes here (not in git)
└── requirements.txt
```

---

## Limitations

- Runs on CPU in the app: a 30-second clip takes several minutes.
- Skipping frames is faster but loses tracks (boxes are held still between detections).
- The made-shot counter has not been checked against hand counts.
- Tracking has not yet been evaluated with tracking metrics (HOTA, IDF1, ID switches).

## Future Work

- Tracking evaluation on labeled basketball video (e.g. SportsMOT)
- Predict player motion between skipped frames
- Bring team clustering and jersey-number reading into the app
- Play-by-play events (shots, dunks, blocks) and analytics exports

---

## Credits

- Dataset: *basketball-player-detection-3* by Roboflow, Roboflow Universe, CC BY 4.0
- [RF-DETR](https://github.com/roboflow/rf-detr) (Roboflow), [ByteTrack](https://github.com/ifzhang/ByteTrack) via [trackers](https://github.com/roboflow/trackers), [supervision](https://github.com/roboflow/supervision)
- Prototype notebook uses [roboflow/sports](https://github.com/roboflow/sports) and [SAM2 real-time](https://github.com/Gy920/segment-anything-2-real-time)

---

## Author

**Sumit Kumar**
- GitHub: [@SUMITxHUB](https://github.com/SUMITxHUB)
- LinkedIn: [in/sumit16](https://linkedin.com/in/sumit16)
- B.Tech CSE, KIIT University (2022–2026)

## License

This project uses models and components subject to their respective upstream licenses. See individual model repositories for details.
