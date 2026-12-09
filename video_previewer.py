"""Lightweight video preview and set-range picker."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None


COLORS = {
    "background": "#0b1020",
    "panel": "#121a2b",
    "input": "#172137",
    "text": "#f3f6fb",
    "muted": "#94a3b8",
    "green": "#22c55e",
    "blue": "#38bdf8",
    "red": "#ef4444",
}

DEFAULT_AUDIO_VOLUME = 20


def parse_timestamp(value: str) -> float:
    parts = value.strip().split(":")
    if not parts or len(parts) > 3:
        raise ValueError("Use seconds, MM:SS, or HH:MM:SS.")
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError("Use seconds, MM:SS, or HH:MM:SS.") from exc
    if any(number < 0 for number in numbers):
        raise ValueError("The timestamp cannot be negative.")
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60 + number
    return seconds


def format_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


@dataclass(frozen=True)
class AudioSupport:
    available: bool
    message: str
    ffplay_path: str | None = None
    ffmpeg_path: str | None = None


def detect_audio_support(
    video_path: Path,
    *,
    which: Callable[[str], str | None] = shutil.which,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> AudioSupport:
    """Report whether an available backend can play audio from *video_path*."""
    ffplay_path = which("ffplay")
    ffmpeg_path = which("ffmpeg")
    ffprobe_path = which("ffprobe")
    has_pcm_output = sd is not None and ffmpeg_path is not None
    if not ffprobe_path or (not has_pcm_output and not ffplay_path):
        return AudioSupport(
            False,
            "Audio unavailable · install FFmpeg with ffplay, ffprobe, and ffmpeg",
        )

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        completed = run(
            [
                ffprobe_path,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError):
        return AudioSupport(False, "Audio unavailable · could not inspect this recording")

    if completed.returncode or not completed.stdout.strip():
        return AudioSupport(False, "No audio stream · visual preview remains available")
    return AudioSupport(
        True,
        "Audio ready · playback follows the video position",
        ffplay_path,
        ffmpeg_path,
    )


def clamp_audio_volume(volume: float) -> int:
    return max(0, min(100, round(float(volume))))


def build_ffplay_command(
    ffplay_path: str,
    video_path: Path,
    start_seconds: float,
    volume: float = DEFAULT_AUDIO_VOLUME,
) -> list[str]:
    """Build audio-only playback from the previewer's current media time."""
    return [
        ffplay_path,
        "-loglevel",
        "quiet",
        "-nostats",
        "-nodisp",
        "-autoexit",
        "-vn",
        "-volume",
        str(clamp_audio_volume(volume)),
        "-ss",
        f"{max(0.0, start_seconds):.3f}",
        str(video_path),
    ]


def build_ffmpeg_pcm_command(
    ffmpeg_path: str,
    video_path: Path,
    start_seconds: float,
    sample_rate: int,
    channels: int,
) -> list[str]:
    return [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, start_seconds):.3f}",
        "-i",
        str(video_path),
        "-vn",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "pipe:1",
    ]


@dataclass
class _PcmSession:
    process: subprocess.Popen[bytes]
    stream: Any
    stop_event: threading.Event
    thread: threading.Thread | None = None


class AudioPlayer:
    def __init__(self, video_path: Path, support: AudioSupport) -> None:
        self.video_path = video_path
        self.support = support
        self._ffplay_process: subprocess.Popen[bytes] | None = None
        self._pcm_session: _PcmSession | None = None
        self._volume = DEFAULT_AUDIO_VOLUME

    @property
    def supports_live_volume(self) -> bool:
        return sd is not None and self.support.ffmpeg_path is not None

    def set_volume(self, volume: float) -> None:
        self._volume = clamp_audio_volume(volume)

    def play(self, start_seconds: float, volume: float = DEFAULT_AUDIO_VOLUME) -> bool:
        self.stop()
        self.set_volume(volume)
        if not self.support.available:
            return False
        if self.supports_live_volume and self._play_pcm(start_seconds):
            return True
        if not self.support.ffplay_path:
            return False
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._ffplay_process = subprocess.Popen(
                build_ffplay_command(
                    self.support.ffplay_path,
                    self.video_path,
                    start_seconds,
                    volume,
                ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        except OSError:
            self._ffplay_process = None
            return False
        return True

    def _play_pcm(self, start_seconds: float) -> bool:
        assert sd is not None
        assert self.support.ffmpeg_path is not None
        process: subprocess.Popen[bytes] | None = None
        stream = None
        try:
            device = sd.query_devices(kind="output")
            channels = max(1, min(2, int(device["max_output_channels"])))
            sample_rate = int(float(device["default_samplerate"])) or 48_000
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            process = subprocess.Popen(
                build_ffmpeg_pcm_command(
                    self.support.ffmpeg_path,
                    self.video_path,
                    start_seconds,
                    sample_rate,
                    channels,
                ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                creationflags=creationflags,
            )
            stream = sd.RawOutputStream(
                samplerate=sample_rate,
                channels=channels,
                dtype="float32",
                latency="low",
            )
            stream.start()
            session = _PcmSession(process, stream, threading.Event())
            session.thread = threading.Thread(
                target=self._pump_pcm,
                args=(session, channels),
                daemon=True,
            )
            self._pcm_session = session
            session.thread.start()
            return True
        except Exception:
            # PortAudio exposes backend-specific exception types. Falling back
            # to ffplay keeps the preview usable when an output device fails.
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            if process is not None:
                self._terminate_process(process)
            return False

    def _pump_pcm(self, session: _PcmSession, channels: int) -> None:
        assert session.process.stdout is not None
        chunk_bytes = 2_048 * channels * np.dtype(np.float32).itemsize
        try:
            while not session.stop_event.is_set():
                data = session.process.stdout.read(chunk_bytes)
                if not data:
                    break
                sample_bytes = len(data) - (len(data) % np.dtype(np.float32).itemsize)
                if sample_bytes <= 0:
                    continue
                samples = np.frombuffer(data[:sample_bytes], dtype="<f4").copy()
                samples *= self._volume / 100.0
                np.clip(samples, -1.0, 1.0, out=samples)
                session.stream.write(samples.tobytes())
        except Exception:
            # Playback threads must never take down Tk's event loop.
            pass
        finally:
            try:
                session.stream.abort()
                session.stream.close()
            except Exception:
                pass
            try:
                session.process.stdout.close()
            except OSError:
                pass
            self._terminate_process(session.process)
            if self._pcm_session is session:
                self._pcm_session = None

    def stop(self) -> None:
        session = self._pcm_session
        self._pcm_session = None
        if session is not None:
            session.stop_event.set()
            try:
                session.stream.abort()
            except Exception:
                pass
            self._terminate_process(session.process)

        process = self._ffplay_process
        self._ffplay_process = None
        if process is not None:
            self._terminate_process(process)

    @classmethod
    def _terminate_process(cls, process: subprocess.Popen[bytes]) -> None:
        if process.poll() is not None:
            return
        try:
            process.terminate()
        except OSError:
            pass
        threading.Thread(target=cls._reap_process, args=(process,), daemon=True).start()

    @staticmethod
    def _reap_process(process: subprocess.Popen[bytes]) -> None:
        try:
            process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
                process.wait(timeout=0.25)
            except (OSError, subprocess.TimeoutExpired):
                pass


class VideoPreviewer(tk.Tk):
    def __init__(
        self,
        video_path: Path,
        output_path: Path,
        initial_ranges: list[list[float]],
        require_ranges: bool = False,
    ) -> None:
        super().__init__()
        self.video_path = video_path
        self.output_path = output_path
        self.require_ranges = require_ranges
        self.capture = cv2.VideoCapture(str(video_path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(self.fps) or self.fps <= 0:
            self.fps = 30.0
        frame_count = float(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = frame_count / self.fps if frame_count > 0 else 0.0
        if self.duration <= 0:
            raise RuntimeError("Could not determine the video duration.")

        self.current_time = 0.0
        self.pending_start: float | None = None
        self.ranges = [
            [max(0.0, float(start)), min(self.duration, float(end))]
            for start, end in initial_ranges
            if float(end) > float(start)
        ]
        self.playing = False
        self.play_anchor_wall = 0.0
        self.play_anchor_time = 0.0
        self.slider_job: str | None = None
        self.updating_slider = False
        self.photo: ImageTk.PhotoImage | None = None
        self.audio_support = detect_audio_support(video_path)
        self.audio_player = AudioPlayer(video_path, self.audio_support)

        self.title(f"Set Range Preview — {video_path.name}")
        self.geometry("1040x820")
        self.minsize(850, 690)
        self.configure(bg=COLORS["background"])
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._build_ui()
        self._seek(0.0)
        self.after(30, self._tick)

    def _button(self, parent: tk.Misc, text: str, command, accent: bool = False):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=COLORS["green"] if accent else COLORS["input"],
            fg="#07140b" if accent else COLORS["text"],
            activebackground=COLORS["blue"],
            activeforeground="#07111c",
            relief="flat",
            padx=12,
            pady=7,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )

    def _build_ui(self) -> None:
        header = tk.Frame(self, bg=COLORS["background"])
        header.pack(fill="x", padx=20, pady=(14, 8))
        tk.Label(
            header,
            text="SET RANGE PREVIEW",
            bg=COLORS["background"],
            fg=COLORS["green"],
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Find each set boundary, then mark its start and end",
            bg=COLORS["background"],
            fg=COLORS["text"],
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w")

        self.video_panel = tk.Frame(
            self,
            width=1000,
            height=360,
            bg="#05070d",
        )
        self.video_panel.pack(fill="both", expand=True, padx=20)
        self.video_panel.pack_propagate(False)
        self.video_label = tk.Label(
            self.video_panel,
            bg="#05070d",
            fg=COLORS["muted"],
            text="Loading video frame…",
        )
        self.video_label.pack(fill="both", expand=True)

        controls = tk.Frame(self, bg=COLORS["panel"], padx=14, pady=10)
        controls.pack(fill="x", padx=20, pady=(10, 8))

        self.time_var = tk.StringVar(value="00:00:00.000")
        self.time_label = tk.Label(
            controls,
            textvariable=self.time_var,
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Consolas", 13, "bold"),
        )
        self.time_label.pack(anchor="w")

        self.audio_var = tk.StringVar(value=self.audio_support.message)
        self.audio_label = tk.Label(
            controls,
            textvariable=self.audio_var,
            bg=COLORS["panel"],
            fg=COLORS["green"] if self.audio_support.available else COLORS["muted"],
            font=("Segoe UI", 9),
        )
        self.audio_label.pack(anchor="w", pady=(2, 0))

        self.slider_var = tk.DoubleVar(value=0.0)
        self.slider = ttk.Scale(
            controls,
            from_=0.0,
            to=self.duration,
            variable=self.slider_var,
            command=self._slider_changed,
        )
        self.slider.pack(fill="x", pady=(4, 8))

        volume_row = tk.Frame(controls, bg=COLORS["panel"])
        volume_row.pack(fill="x", pady=(0, 8))
        tk.Label(
            volume_row,
            text="Volume",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        self.volume_var = tk.DoubleVar(value=DEFAULT_AUDIO_VOLUME)
        self.volume_text_var = tk.StringVar(value=f"{DEFAULT_AUDIO_VOLUME}%")
        self.volume_slider = ttk.Scale(
            volume_row,
            from_=0,
            to=100,
            variable=self.volume_var,
            command=self._volume_changed,
            length=220,
        )
        self.volume_slider.pack(side="left", padx=(10, 8))
        self.volume_slider.bind("<ButtonRelease-1>", self._volume_released)
        self.volume_slider.bind("<KeyRelease>", self._volume_released)
        tk.Label(
            volume_row,
            textvariable=self.volume_text_var,
            width=5,
            anchor="e",
            bg=COLORS["panel"],
            fg=COLORS["blue"],
            font=("Consolas", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            volume_row,
            text=(
                "Safe default: 20% · changes apply live"
                if self.audio_player.supports_live_volume
                else "Safe default: 20% · release slider to apply"
            ),
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(10, 0))
        if not self.audio_support.available:
            self.volume_slider.state(["disabled"])

        row = tk.Frame(controls, bg=COLORS["panel"])
        row.pack(fill="x")
        self.play_button = self._button(row, self._play_button_text(), self.toggle_play)
        self.play_button.pack(side="left", padx=(0, 5))
        for label, delta in (("−10s", -10), ("−1s", -1), ("+1s", 1), ("+10s", 10)):
            self._button(row, label, lambda amount=delta: self.skip(amount)).pack(
                side="left", padx=3
            )

        self.goto_var = tk.StringVar(value="00:00:00")
        goto = tk.Entry(
            row,
            textvariable=self.goto_var,
            width=14,
            bg=COLORS["input"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            font=("Consolas", 10),
        )
        goto.pack(side="left", padx=(16, 4), ipady=7)
        goto.bind("<Return>", lambda _event: self.go_to_timestamp())
        self._button(row, "Go", self.go_to_timestamp).pack(side="left")
        tk.Label(
            row,
            text=f"of {format_timestamp(self.duration)}",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
        ).pack(side="right")

        ranges_panel = tk.Frame(self, bg=COLORS["panel"], padx=14, pady=10)
        ranges_panel.pack(fill="x", padx=20, pady=(0, 16))
        mark_row = tk.Frame(ranges_panel, bg=COLORS["panel"])
        mark_row.pack(fill="x", pady=(0, 8))
        self._button(mark_row, "Set start", self.set_start).pack(side="left")
        self._button(mark_row, "Set end", self.set_end).pack(side="left", padx=6)
        self.start_var = tk.StringVar(value="Start not marked")
        tk.Label(
            mark_row,
            textvariable=self.start_var,
            bg=COLORS["panel"],
            fg=COLORS["blue"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=8)

        self._button(mark_row, "Save & use", self.save, accent=True).pack(side="right")
        self._button(mark_row, "Clear", self.clear_ranges).pack(side="right", padx=6)
        self._button(mark_row, "Delete selected", self.delete_selected).pack(side="right")

        self.range_list = tk.Listbox(
            ranges_panel,
            height=4,
            bg=COLORS["input"],
            fg=COLORS["text"],
            selectbackground=COLORS["blue"],
            selectforeground="#07111c",
            relief="flat",
            font=("Consolas", 10),
        )
        self.range_list.pack(fill="x")
        self._refresh_ranges()

    def _display_frame(self, frame) -> None:
        if frame is None:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        width = self.video_panel.winfo_width()
        height = self.video_panel.winfo_height()
        if width <= 1 or height <= 1:
            width, height = 1000, 360
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self.photo, text="")

    def _set_current_time(self, seconds: float) -> None:
        self.current_time = max(0.0, min(float(seconds), self.duration))
        self.time_var.set(format_timestamp(self.current_time))
        self.updating_slider = True
        self.slider_var.set(self.current_time)
        self.updating_slider = False

    def _play_button_text(self) -> str:
        return "Play with audio" if self.audio_support.available else "Play (no audio)"

    def _seek(self, seconds: float, *, resume: bool | None = None) -> None:
        if resume is None:
            resume = self.playing
        self.pause()
        target = max(0.0, min(float(seconds), self.duration))
        self.capture.set(cv2.CAP_PROP_POS_MSEC, target * 1000.0)
        ok, frame = self.capture.read()
        if ok:
            self._display_frame(frame)
        self._set_current_time(target)
        if resume and target < self.duration - 0.05:
            self._start_playback()

    def _slider_changed(self, value: str) -> None:
        if self.updating_slider:
            return
        if self.slider_job is not None:
            self.after_cancel(self.slider_job)
        self.slider_job = self.after(80, lambda: self._seek(float(value)))

    def _volume_changed(self, value: str) -> None:
        volume = clamp_audio_volume(float(value))
        self.audio_player.set_volume(volume)
        self.volume_text_var.set(f"{volume}%")
        if volume == 0:
            self.audio_var.set("Audio muted · video playback remains available")
            if self.playing and not self.audio_player.supports_live_volume:
                self.audio_player.stop()
        elif self.audio_var.get().startswith("Audio muted"):
            self.audio_var.set(self.audio_support.message)

    def _volume_released(self, _event=None) -> None:
        if not self.playing or not self.audio_support.available:
            return
        if self.audio_player.supports_live_volume:
            return
        volume = clamp_audio_volume(self.volume_var.get())
        if volume == 0:
            self.audio_player.stop()
            return
        if not self.audio_player.play(self.current_time, volume):
            self.audio_var.set("Audio unavailable · playback could not start")
            self.audio_label.configure(fg=COLORS["muted"])

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
            return
        if self.current_time >= self.duration - 0.05:
            self._seek(0.0, resume=False)
        self._start_playback()

    def _start_playback(self) -> None:
        volume = clamp_audio_volume(self.volume_var.get())
        audio_failed = (
            self.audio_support.available
            and volume > 0
            and not self.audio_player.play(self.current_time, volume)
        )
        if audio_failed:
            self.audio_var.set("Audio unavailable · playback could not start")
            self.audio_label.configure(fg=COLORS["muted"])
        self.playing = True
        self.play_anchor_wall = time.monotonic()
        self.play_anchor_time = self.current_time
        self.play_button.configure(text="Pause")

    def pause(self) -> None:
        self.playing = False
        self.audio_player.stop()
        if hasattr(self, "play_button"):
            self.play_button.configure(text=self._play_button_text())

    def _tick(self) -> None:
        if self.playing:
            target = self.play_anchor_time + (time.monotonic() - self.play_anchor_wall)
            if target >= self.duration:
                self._seek(self.duration, resume=False)
            else:
                frame = None
                while self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 < target:
                    if not self.capture.grab():
                        self.pause()
                        break
                    ok, candidate = self.capture.retrieve()
                    if ok:
                        frame = candidate
                if frame is not None:
                    self._display_frame(frame)
                self._set_current_time(target)
        self.after(30, self._tick)

    def skip(self, seconds: float) -> None:
        self._seek(self.current_time + seconds)

    def go_to_timestamp(self) -> None:
        try:
            self._seek(parse_timestamp(self.goto_var.get()))
        except ValueError as exc:
            messagebox.showerror("Invalid timestamp", str(exc), parent=self)

    def set_start(self) -> None:
        self.pending_start = self.current_time
        self.start_var.set(f"Start: {format_timestamp(self.pending_start)}")

    def set_end(self) -> None:
        if self.pending_start is None:
            messagebox.showinfo("Set start first", "Mark the set start first.", parent=self)
            return
        if self.current_time <= self.pending_start:
            messagebox.showerror(
                "Invalid set range",
                "The set end must be after its start.",
                parent=self,
            )
            return
        self.ranges.append([self.pending_start, self.current_time])
        self.ranges.sort(key=lambda item: item[0])
        self.pending_start = None
        self.start_var.set("Start not marked")
        self._refresh_ranges()

    def _refresh_ranges(self) -> None:
        self.range_list.delete(0, tk.END)
        for index, (start, end) in enumerate(self.ranges, 1):
            self.range_list.insert(
                tk.END,
                f"Set {index}:  {format_timestamp(start)} - {format_timestamp(end)}"
                f"   ({format_timestamp(end - start)})",
            )

    def delete_selected(self) -> None:
        selection = self.range_list.curselection()
        if not selection:
            return
        del self.ranges[selection[0]]
        self._refresh_ranges()

    def clear_ranges(self) -> None:
        self.ranges.clear()
        self.pending_start = None
        self.start_var.set("Start not marked")
        self._refresh_ranges()

    def save(self) -> None:
        if self.pending_start is not None:
            messagebox.showinfo(
                "Incomplete range",
                "Mark the current set end or clear its start before saving.",
                parent=self,
            )
            return
        if not self.ranges:
            if self.require_ranges:
                messagebox.showwarning(
                    "Set ranges required", "Mark at least one set range before saving.", parent=self
                )
                return
            answer = messagebox.askyesno(
                "Use full video?",
                "No ranges are marked. Clear the set ranges and use the full video?",
                parent=self,
            )
            if not answer:
                return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(
            f"{format_timestamp(start)} - {format_timestamp(end)}"
            for start, end in self.ranges
        )
        self.output_path.write_text(text, encoding="utf-8")
        self.close()

    def close(self) -> None:
        self.pause()
        self.capture.release()
        self.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview a video and mark set ranges")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial-ranges-json", default="[]")
    parser.add_argument("--require-ranges", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        assert parse_timestamp("01:02:03.5") == 3723.5
        assert format_timestamp(3723.5) == "01:02:03.500"
        return 0

    try:
        initial_ranges = json.loads(args.initial_ranges_json)
        if not isinstance(initial_ranges, list):
            raise ValueError("Initial ranges must be a list")
        app = VideoPreviewer(
            args.video.resolve(), args.output.resolve(), initial_ranges, args.require_ranges
        )
        app.mainloop()
        return 0
    except Exception as exc:
        try:
            messagebox.showerror("Previewer error", str(exc))
        except Exception:
            print(f"Previewer error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
