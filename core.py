"""
core.py - basketball player tracking on CPU.

RF-DETR detects players, ByteTrack keeps the same ID on each player across frames,
and the result is written as a browser-playable MP4.

Usage:
    python core.py my_clip.mp4                                          # generic person detection
    python core.py my_clip.mp4 --checkpoint models/checkpoint_best_ema.pth   # your basketball model
    python core.py my_clip.mp4 --optimize --every 2                     # speed-ups to compare
"""
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker  # ByteTrack moved out of supervision in recent versions

COCO_PERSON_IDS = [1]  # "person" in rfdetr's COCO classes (checked on rfdetr 1.12.1)


def class_groups(class_names: list[str]) -> dict[str, list[int]]:
    """Find class ids by NAME, so a shifted class order can't silently break things."""
    ids = dict(enumerate(class_names))
    pick = lambda test: [i for i, n in ids.items() if test(n)]
    return {
        "player": pick(lambda n: n == "player" or n.startswith("player-")),  # all action classes = one player
        "referee": pick(lambda n: n == "referee"),
        "ball": pick(lambda n: n == "ball"),
        "made_shot": pick(lambda n: n == "ball-in-basket"),
        "rim": pick(lambda n: n == "rim"),
    }


def load_detector(checkpoint: str | None = None, optimize: bool = False):
    """Returns (predict_fn, class_groups, mode_label)."""
    from rfdetr import RFDETR, RFDETRSmall

    if checkpoint:
        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        # trust_checkpoint=True: only for .pth files you trained yourself
        model = RFDETR.from_checkpoint(checkpoint, trust_checkpoint=True)
        groups = class_groups(model.class_names)
        if not groups["player"]:
            raise ValueError(f"No player classes in this checkpoint. Its classes: {model.class_names}")
        label = f"Basketball detector ({Path(checkpoint).name})"
    else:
        model = RFDETRSmall()  # downloads the public COCO weights once
        groups = {"player": COCO_PERSON_IDS, "referee": [], "ball": [], "made_shot": [], "rim": []}
        label = "Generic person detection (also boxes referees and fans)"
    # rfdetr 1.12: optimize_for_inference() is gone; inference() returns a separate compiled predictor
    runner = model.inference() if optimize else model

    def predict(frame: np.ndarray, conf: float) -> sv.Detections:
        return runner.predict(frame[:, :, ::-1].copy(), threshold=conf)  # OpenCV BGR -> RGB

    return predict, groups, label


def check_video(path) -> sv.VideoInfo:
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if not ok:
        raise ValueError("Couldn't read this video. Try an MP4 (H.264) file.")
    return sv.VideoInfo.from_video_path(str(path))


def track_video(src, dst, detector, conf=0.5, max_seconds=30, every=1, progress=None) -> dict:
    """every=N runs the detector on every Nth frame; boxes are held in place in between."""
    try:
        return _track_video(src, dst, detector, conf, max_seconds, every, progress)
    except BaseException:  # error or stopped run: don't leave a half-written file in outputs/
        Path(dst).with_suffix(".raw.mp4").unlink(missing_ok=True)
        raise


def _track_video(src, dst, detector, conf, max_seconds, every, progress) -> dict:
    predict, groups, _ = detector
    info = check_video(src)
    total = min(info.total_frames, int(max_seconds * info.fps))

    tracker = ByteTrackTracker(frame_rate=info.fps / every)
    box = sv.BoxAnnotator(color_lookup=sv.ColorLookup.TRACK, thickness=2)
    text = sv.LabelAnnotator(color_lookup=sv.ColorLookup.TRACK, text_scale=0.6)
    ref_box = sv.BoxAnnotator(color=sv.Color.from_hex("#9e9e9e"), thickness=2)
    ref_text = sv.LabelAnnotator(color=sv.Color.from_hex("#9e9e9e"), text_scale=0.5)
    ball_mark = sv.TriangleAnnotator(color=sv.Color.from_hex("#ff8c00"), base=20, height=18)
    rim_box = sv.BoxAnnotator(color=sv.Color.from_hex("#e53935"), thickness=2)
    made_shots, last_made_frame = 0, -10**9
    last = {"players": sv.Detections.empty(), "refs": sv.Detections.empty(),
            "ball": sv.Detections.empty(), "rim": sv.Detections.empty()}

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = dst.with_suffix(".raw.mp4")
    timings, seen = {"detect": 0.0, "track_draw": 0.0}, set()
    out_info = sv.VideoInfo(width=info.width, height=info.height, fps=info.fps, total_frames=total)

    with sv.VideoSink(str(raw), out_info) as sink:
        for i, frame in enumerate(sv.get_video_frames_generator(str(src), end=total)):
            t0 = time.perf_counter()
            if i % every == 0:
                det = predict(frame, conf)
                pick = lambda name: det[np.isin(det.class_id, groups[name])] if groups[name] else sv.Detections.empty()
                players = pick("player")
                players.class_id = np.zeros(len(players), dtype=int)  # merge actions -> a jump shot keeps the same ID
                t1 = time.perf_counter()
                players = tracker.update(players)
                last["players"] = players[players.tracker_id >= 0]  # drop tracks not confirmed yet
                last["refs"], last["rim"] = pick("referee"), pick("rim")
                ball = pick("ball")
                last["ball"] = ball[[int(np.argmax(ball.confidence))]] if len(ball) else ball  # one ball at most
                if len(pick("made_shot")) and i - last_made_frame > info.fps * 2:  # count once per 2 s
                    made_shots += 1
                    last_made_frame = i
            else:
                t1 = time.perf_counter()
            players = last["players"]
            seen.update(players.tracker_id.tolist())

            img = frame.copy()
            if len(last["rim"]):
                img = rim_box.annotate(img, last["rim"])
            if len(last["refs"]):
                img = ref_box.annotate(img, last["refs"])
                img = ref_text.annotate(img, last["refs"], labels=["REF"] * len(last["refs"]))
            img = box.annotate(img, players)
            img = text.annotate(img, players, labels=[f"ID {t}" for t in players.tracker_id])
            if len(last["ball"]):
                img = ball_mark.annotate(img, last["ball"])
            if groups["made_shot"]:
                scale = info.width / 1400  # 1.4 at 1080p, smaller on small videos
                cv2.putText(img, f"Made shots: {made_shots}", (int(20 * scale) + 10, int(45 * scale) + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
            sink.write_frame(img)

            timings["detect"] += t1 - t0
            timings["track_draw"] += time.perf_counter() - t1
            if progress:
                progress((i + 1) / total)

    if not seen:
        raw.unlink(missing_ok=True)
        raise ValueError("No players were detected in this clip.")

    t2 = time.perf_counter()
    to_h264(raw, dst)
    timings["encode"] = time.perf_counter() - t2
    return {"frames": total, "fps": info.fps, "size": f"{info.width}x{info.height}",
            "clip_seconds": round(total / info.fps, 1), "track_ids": len(seen),
            "made_shots": made_shots if groups["made_shot"] else None, "detect_every": every,
            "timings_s": {k: round(v, 2) for k, v in timings.items()}}


def to_h264(src, dst):
    """Re-encode to H.264 so browsers can play it (ffmpeg comes with imageio-ffmpeg)."""
    import imageio_ffmpeg

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(dst)], check=True)
    Path(src).unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Track basketball players in a short clip.")
    p.add_argument("video")
    p.add_argument("-o", "--output", default="outputs/tracked.mp4")
    p.add_argument("--checkpoint", help="your trained .pth file (optional)")
    p.add_argument("--conf", type=float, default=0.5, help="detection confidence threshold")
    p.add_argument("--max-seconds", type=float, default=30)
    p.add_argument("--every", type=int, default=1, help="run the detector on every Nth frame (speed-up)")
    p.add_argument("--optimize", action="store_true", help="optimize the model for faster inference")
    a = p.parse_args()

    t = time.perf_counter()
    det = load_detector(a.checkpoint, a.optimize)
    print(f"mode: {det[2]}  (model load {time.perf_counter() - t:.1f}s)")

    t = time.perf_counter()
    stats = track_video(a.video, a.output, det, a.conf, a.max_seconds, a.every,
                        progress=lambda f: print(f"\rtracking {f:6.1%}", end="", flush=True))
    stats["total_s"] = round(time.perf_counter() - t, 1)
    print("\n" + json.dumps(stats, indent=2))
    print("saved:", a.output)
