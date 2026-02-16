import sys
import time
from pathlib import Path

import torch
import soundfile as sf
import sounddevice as sd

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


ID2CLASS = {
    0: "air_conditioner",
    1: "car_horn",
    2: "children_playing",
    3: "dog_bark",
    4: "drilling",
    5: "engine_idling",
    6: "gun_shot",
    7: "jackhammer",
    8: "siren",
    9: "street_music",
}

# ---- MUST match preprocessing ----
TARGET_SR = 16000
HOP_LENGTH = 320
TIME_PER_FRAME = HOP_LENGTH / TARGET_SR


def parse_from_pt_filename(pt_path: Path):
    """
    Expected .pt filename pattern:
        "{fold}_{sliceID}-{classID}-{takeID}-{...}.pt"
    Example:
        "1_7061-6-0-0.pt"

    Returns:
        fold (int|None),
        wav_stem (str)  -> "7061-6-0-0"
        class_id (int|None)
    """
    stem = pt_path.stem  # "1_7061-6-0-0"
    fold = None
    wav_stem = stem

    if "_" in stem:
        fold_str, wav_stem = stem.split("_", 1)
        if fold_str.isdigit():
            fold = int(fold_str)

    # UrbanSound8K wav stem: "<sliceID>-<classID>-<takeID>-<something>"
    class_id = None
    parts = wav_stem.split("-")
    if len(parts) >= 2 and parts[1].isdigit():
        class_id = int(parts[1])

    return fold, wav_stem, class_id


class MelViewer(QWidget):
    def __init__(self, pt_dir: Path, audio_root: Path):
        super().__init__()
        self.setWindowTitle("UrbanSound8K Mel Viewer")

        self.pt_dir = pt_dir
        self.audio_root = audio_root  # data/raw/UrbanSound8K/audio

        self.pt_paths = sorted(pt_dir.glob("*.pt"))
        if not self.pt_paths:
            raise RuntimeError(f"No .pt files found in: {pt_dir}")

        self.i = 0
        self.frames = None
        self.audio = None           # numpy float32 mono
        self.sr = None
        self.playing = False
        self.play_start_wall = 0.0  # wall clock when playback started
        self.play_offset = 0.0      # seconds offset if paused/resumed

        # ---- UI ----
        self.lbl = QLabel("")
        self.lbl.setStyleSheet("font-size: 18px; font-weight: bold;")
        self.lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.btn_prev = QPushButton("⬅ Prev")
        self.btn_next = QPushButton("Next ➡")
        self.btn_play = QPushButton("▶ Play")
        self.btn_pause = QPushButton("⏸ Pause")
        self.btn_stop = QPushButton("⏹ Stop")

        # ---- Matplotlib ----
        self.fig = Figure()
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        self.vline = None

        # ---- Timer to update bar ----
        self.timer = QTimer(self)
        self.timer.setInterval(33)  # ~30 fps
        self.timer.timeout.connect(self.on_tick)

        # ---- Layout ----
        top = QHBoxLayout()
        top.addWidget(self.btn_prev)
        top.addWidget(self.btn_next)
        top.addStretch(1)

        mid = QHBoxLayout()
        mid.addWidget(self.btn_play)
        mid.addWidget(self.btn_pause)
        mid.addWidget(self.btn_stop)
        mid.addStretch(1)

        root = QVBoxLayout()
        root.addLayout(top)
        root.addWidget(self.lbl)
        root.addLayout(mid)
        root.addWidget(self.canvas)
        self.setLayout(root)

        # ---- connections ----
        self.btn_prev.clicked.connect(self.prev)
        self.btn_next.clicked.connect(self.next)
        self.btn_play.clicked.connect(self.play)
        self.btn_pause.clicked.connect(self.pause)
        self.btn_stop.clicked.connect(self.stop)

        # init
        self.load_item()

    def set_audio_enabled(self, enabled: bool):
        self.btn_play.setEnabled(enabled)
        self.btn_pause.setEnabled(enabled)
        self.btn_stop.setEnabled(enabled)

    def load_item(self):
        self.stop()
        self.set_audio_enabled(False)

        pt_path = self.pt_paths[self.i]

        # Load your dict safely (no warning)
        item = torch.load(pt_path, map_location="cpu", weights_only=True)

        # mel might be [1, n_mels, frames] or [n_mels, frames]
        mel_t = item["mel"]
        if mel_t.ndim == 3:
            mel_t = mel_t[0]
        mel = mel_t.numpy()
        self.frames = mel.shape[1]

        # Parse fold/class/name from pt filename (source of truth)
        fold, wav_stem, class_id = parse_from_pt_filename(pt_path)
        class_name = ID2CLASS.get(class_id, "")

        # Label
        wav_name = f"{wav_stem}.wav"
        self.lbl.setText(
            f"{self.i+1}/{len(self.pt_paths)} | {wav_name} | class={class_name} (id={class_id}) | fold={fold} | pt={pt_path.name}"
        )

        # Plot spectrogram
        self.ax.clear()
        self.ax.imshow(mel, aspect="auto", origin="lower")
        self.ax.set_title(wav_name)
        self.ax.set_xlabel("time frames")
        self.ax.set_ylabel("mel bins")
        self.vline = self.ax.axvline(x=0, linewidth=2, color="r")
        self.canvas.draw()

        # Reconstruct wav path:
        # data/raw/UrbanSound8K/audio/fold{fold}/{wav_stem}.wav
        if fold is None:
            print(f"[WARN] Could not parse fold from {pt_path.name}. Audio disabled.")
            self.audio = None
            self.sr = None
            self.set_bar_time(0.0)
            return

        wav_path = self.audio_root / f"fold{fold}" / wav_name

        if not wav_path.exists():
            print(f"[WARN] Wav not found: {wav_path} -> audio disabled.")
            self.audio = None
            self.sr = None
            self.set_bar_time(0.0)
            return

        # Load audio
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)  # [T, C]
        audio = audio.mean(axis=1)  # mono

        self.audio = audio
        self.sr = sr
        self.set_audio_enabled(True)
        self.set_bar_time(0.0)

    def set_bar_time(self, t_sec: float):
        if self.frames is None or self.vline is None:
            return
        frame = int(round(t_sec / TIME_PER_FRAME))
        frame = max(0, min(self.frames - 1, frame))
        self.vline.set_xdata([frame, frame])
        self.canvas.draw_idle()

    def current_play_time(self) -> float:
        if not self.playing:
            return self.play_offset
        return self.play_offset + (time.time() - self.play_start_wall)

    def on_tick(self):
        t = self.current_play_time()
        self.set_bar_time(t)
        if self.audio is not None and self.sr is not None:
            if t >= (len(self.audio) / self.sr):
                self.stop()

    def play(self):
        if self.audio is None or self.sr is None:
            return
        if self.playing:
            return

        start_sample = int(self.play_offset * self.sr)
        start_sample = max(0, min(start_sample, len(self.audio)))

        sd.stop()
        sd.play(self.audio[start_sample:], samplerate=self.sr)

        self.playing = True
        self.play_start_wall = time.time()
        self.timer.start()

    def pause(self):
        if not self.playing:
            return
        sd.stop()
        self.play_offset = self.current_play_time()
        self.playing = False
        self.timer.stop()

    def stop(self):
        sd.stop()
        self.playing = False
        self.play_offset = 0.0
        self.timer.stop()
        self.set_bar_time(0.0)

    def prev(self):
        self.i = (self.i - 1) % len(self.pt_paths)
        self.load_item()

    def next(self):
        self.i = (self.i + 1) % len(self.pt_paths)
        self.load_item()


def main():
    pt_dir = Path("data/processed")
    audio_root = Path("data/raw/UrbanSound8K/audio")

    if not pt_dir.exists():
        raise FileNotFoundError(f"Missing {pt_dir}. Run preprocessing first.")
    if not audio_root.exists():
        raise FileNotFoundError(
            f"Missing {audio_root}. Expected UrbanSound8K audio at data/raw/UrbanSound8K/audio/foldX/*.wav"
        )

    app = QApplication(sys.argv)
    w = MelViewer(pt_dir=pt_dir, audio_root=audio_root)
    w.resize(1100, 750)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
