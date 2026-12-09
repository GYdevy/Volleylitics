"""Desktop interface for the Volleylitics processing pipeline."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from config import BALL_MODEL, RALLY_MODEL, WHISTLE_MODEL


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "output"
EVENT_PREFIX = "@@VOLLEYLITICS@@"
DEVICE_POLICIES = {
    "GPU required": "gpu",
    "Automatic (GPU with CPU fallback)": "auto",
    "CPU only": "cpu",
}
VIDEO_TYPES = [
    ("Video files", "*.mp4 *.mkv *.mov *.avi *.m4v *.webm"),
    ("All files", "*.*"),
]

COLORS = {
    "bg": "#0b1020",
    "panel": "#121a2b",
    "panel_alt": "#172137",
    "border": "#25324a",
    "text": "#f3f6fb",
    "muted": "#94a3b8",
    "accent": "#22c55e",
    "accent_hover": "#16a34a",
    "blue": "#38bdf8",
    "warning": "#f59e0b",
    "danger": "#ef4444",
}

STAGES = [
    ("preflight", "1  Runtime check", "Python, FFmpeg, packages, and models"),
    ("calibration", "2  Court calibration", "Court corners and net-height boundary"),
    ("rallies", "3  Rally detection", "Whistles, rally model, and above-net ball activity"),
    ("review", "4  Decision review", "Automatic and uncertain intervals"),
    ("clips", "5  Rally clips", "One video clip per detected rally"),
    ("heatmap", "6  Ball analytics", "Landings, trajectories, and court map"),
    ("complete", "7  Results", "JSON data, clips, map, and processing log"),
]

STATUS_STYLE = {
    "pending": ("○", COLORS["muted"]),
    "running": ("●", COLORS["blue"]),
    "complete": ("✓", COLORS["accent"]),
    "skipped": ("–", COLORS["warning"]),
    "failed": ("!", COLORS["danger"]),
}


def slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-_")
    return value or "match"


def parse_time(value: str) -> float:
    value = value.strip()
    if not value:
        raise ValueError("empty timestamp")
    parts = value.split(":")
    if len(parts) > 3:
        raise ValueError(f"invalid timestamp: {value}")
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"invalid timestamp: {value}") from exc
    if any(not math.isfinite(number) or number < 0 for number in numbers):
        raise ValueError(f"timestamp must be finite and nonnegative: {value}")
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60 + number
    if not math.isfinite(seconds):
        raise ValueError(f"timestamp is too large: {value}")
    return seconds


def parse_set_ranges(value: str) -> list[list[float]]:
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    ranges = []
    for index, line in enumerate(lines, 1):
        if "-" not in line:
            raise ValueError(f"Set {index}: use START - END")
        start_text, end_text = line.split("-", 1)
        start = parse_time(start_text)
        end = parse_time(end_text)
        if end <= start:
            raise ValueError(f"Set {index}: end must be after start")
        ranges.append([start, end])
    return ranges


class CalibrationWindow(tk.Toplevel):
    LABELS = [
        "Bottom-left court corner",
        "Bottom-right court corner",
        "Top-right corner near the net",
        "Top-left corner near the net",
        "Left edge of the net",
        "Right edge of the net",
    ]

    def __init__(self, parent, video_path: Path, output_path: Path, on_saved):
        super().__init__(parent)
        self.video_path = video_path
        self.output_path = output_path
        self.on_saved = on_saved
        self.points: list[tuple[int, int]] = []
        self.tk_image = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.configure(bg=COLORS["bg"])
        self.title("Court calibration — Volleylitics")
        self.geometry("1120x780")
        self.minsize(760, 560)
        self.transient(parent)

        try:
            self.frame_rgb = self._read_reference_frame()
        except Exception as exc:
            self.destroy()
            messagebox.showerror("Calibration failed", str(exc), parent=parent)
            return

        toolbar = tk.Frame(self, bg=COLORS["panel"], padx=18, pady=14)
        toolbar.pack(fill="x")
        self.instruction = tk.Label(
            toolbar,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI Semibold", 12),
        )
        self.instruction.pack(side="left")
        tk.Button(
            toolbar,
            text="Undo",
            command=self.undo,
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            activebackground=COLORS["border"],
            activeforeground=COLORS["text"],
            relief="flat",
            padx=14,
            pady=7,
        ).pack(side="right", padx=(8, 0))
        self.save_button = tk.Button(
            toolbar,
            text="Save calibration",
            command=self.save,
            state="disabled",
            bg=COLORS["accent"],
            fg="#07140b",
            disabledforeground=COLORS["muted"],
            activebackground=COLORS["accent_hover"],
            relief="flat",
            padx=14,
            pady=7,
            font=("Segoe UI Semibold", 10),
        )
        self.save_button.pack(side="right")

        self.canvas = tk.Canvas(
            self, bg="#050810", highlightthickness=0, cursor="crosshair"
        )
        self.canvas.pack(fill="both", expand=True, padx=18, pady=18)
        self.canvas.bind("<Button-1>", self.add_point)
        self.canvas.bind("<Configure>", lambda _event: self.redraw())
        self.bind("<BackSpace>", lambda _event: self.undo())
        self._update_instruction()

    def _read_reference_frame(self):
        import cv2

        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frame_count / fps if fps > 0 else 0
        seek_seconds = min(600.0, max(0.0, duration * 0.25))
        capture.set(cv2.CAP_PROP_POS_MSEC, seek_seconds * 1000)
        ok, frame = capture.read()
        if not ok:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError("Could not read a frame from the selected video")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _update_instruction(self):
        if len(self.points) < len(self.LABELS):
            text = f"Click {len(self.points) + 1} of 6: {self.LABELS[len(self.points)]}"
        else:
            text = "All points selected — review the overlay, then save"
        self.instruction.configure(text=text)
        self.save_button.configure(
            state="normal" if len(self.points) == len(self.LABELS) else "disabled"
        )

    def redraw(self):
        from PIL import Image, ImageTk

        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        source_height, source_width = self.frame_rgb.shape[:2]
        self.scale = min(canvas_width / source_width, canvas_height / source_height)
        display_width = max(1, int(source_width * self.scale))
        display_height = max(1, int(source_height * self.scale))
        self.offset_x = (canvas_width - display_width) // 2
        self.offset_y = (canvas_height - display_height) // 2
        image = Image.fromarray(self.frame_rgb).resize(
            (display_width, display_height), Image.Resampling.LANCZOS
        )
        self.tk_image = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(
            self.offset_x, self.offset_y, image=self.tk_image, anchor="nw"
        )

        display_points = [
            (
                self.offset_x + x * self.scale,
                self.offset_y + y * self.scale,
            )
            for x, y in self.points
        ]
        if len(display_points) >= 2:
            self.canvas.create_line(
                *display_points[: min(4, len(display_points))],
                fill=COLORS["accent"],
                width=3,
            )
        if len(display_points) == 4:
            self.canvas.create_line(
                *display_points[3], *display_points[0], fill=COLORS["accent"], width=3
            )
        if len(display_points) == 6:
            self.canvas.create_line(
                *display_points[4], *display_points[5], fill=COLORS["blue"], width=3
            )
        for index, (x, y) in enumerate(display_points, 1):
            radius = 7
            self.canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                fill=COLORS["accent"] if index <= 4 else COLORS["blue"],
                outline="white",
                width=2,
            )
            self.canvas.create_text(
                x + 14,
                y - 14,
                text=str(index),
                fill="white",
                font=("Segoe UI Semibold", 11),
            )

    def add_point(self, event):
        if len(self.points) >= len(self.LABELS):
            return
        source_height, source_width = self.frame_rgb.shape[:2]
        x = (event.x - self.offset_x) / self.scale
        y = (event.y - self.offset_y) / self.scale
        if 0 <= x < source_width and 0 <= y < source_height:
            self.points.append((int(round(x)), int(round(y))))
            self._update_instruction()
            self.redraw()

    def undo(self):
        if self.points:
            self.points.pop()
            self._update_instruction()
            self.redraw()

    def save(self):
        if len(self.points) != 6:
            return
        net_left, net_right = self.points[4], self.points[5]
        if net_left[0] == net_right[0]:
            messagebox.showerror(
                "Invalid net", "The left and right net points must be different."
            )
            return
        data = {
            "img_pts": [list(point) for point in self.points[:4]],
            "net_left_x": net_left[0],
            "net_right_x": net_right[0],
            "net_y_img": int(round((net_left[1] + net_right[1]) / 2)),
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.on_saved(self.output_path)
        self.destroy()


class VolleyliticsApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Volleylitics — Match Processor")
        self.geometry("1240x820")
        self.minsize(1040, 700)
        self.configure(bg=COLORS["bg"])
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.video_var = tk.StringVar()
        self.match_var = tk.StringVar(value="match")
        self.heatmap_var = tk.BooleanVar(value=True)
        self.device_var = tk.StringVar(value="GPU required")
        self.models = {
            "whistle": str(WHISTLE_MODEL),
            "rally": str(RALLY_MODEL),
            "ball": str(BALL_MODEL),
        }
        self.calibration_var = tk.StringVar(value="Not calibrated")
        self.summary_var = tk.StringVar(value="Choose a match video to begin")
        self.process: subprocess.Popen | None = None
        self.events: queue.Queue = queue.Queue()
        self.stage_widgets = {}
        self.calibration_path: Path | None = None
        self.last_output_dir: Path | None = None
        self.was_cancelled = False
        self.preview_image = None

        self._configure_styles()
        self._build_ui()
        self.match_var.trace_add("write", self._load_calibration)
        self.after(100, self._poll_events)

    def _configure_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Volleylitics.Horizontal.TProgressbar",
            troughcolor=COLORS["panel_alt"],
            background=COLORS["accent"],
            bordercolor=COLORS["panel_alt"],
            lightcolor=COLORS["accent"],
            darkcolor=COLORS["accent"],
        )
        style.configure(
            "TCheckbutton",
            background=COLORS["panel"],
            foreground=COLORS["text"],
            font=("Segoe UI", 10),
        )
        style.map("TCheckbutton", background=[("active", COLORS["panel"])])

    def _build_ui(self):
        header = tk.Frame(self, bg=COLORS["bg"], padx=28, pady=22)
        header.pack(fill="x")
        tk.Label(
            header,
            text="VOLLEYLITICS",
            bg=COLORS["bg"],
            fg=COLORS["accent"],
            font=("Segoe UI Semibold", 11),
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Turn a match video into rally analytics",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Segoe UI Semibold", 25),
        ).pack(anchor="w", pady=(2, 0))

        body = tk.Frame(self, bg=COLORS["bg"], padx=28)
        body.pack(fill="both", expand=True, pady=(0, 24))
        body.grid_columnconfigure(0, weight=0, minsize=380)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        left = tk.Frame(
            body,
            bg=COLORS["panel"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=22,
            pady=22,
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        right = tk.Frame(
            body,
            bg=COLORS["panel"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=22,
            pady=22,
        )
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_rowconfigure(2, weight=1)
        right.grid_columnconfigure(0, weight=1)

        self._build_setup_panel(left)
        self._build_progress_panel(right)

    def _section_title(self, parent, text):
        tk.Label(
            parent,
            text=text,
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI Semibold", 14),
        ).pack(anchor="w", pady=(0, 14))

    def _field_label(self, parent, text):
        tk.Label(
            parent,
            text=text,
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI Semibold", 9),
        ).pack(anchor="w", pady=(12, 6))

    def _entry(self, parent, variable):
        return tk.Entry(
            parent,
            textvariable=variable,
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["blue"],
            font=("Segoe UI", 10),
        )

    def _build_setup_panel(self, parent):
        self._section_title(parent, "Match setup")
        self._field_label(parent, "VIDEO")
        video_row = tk.Frame(parent, bg=COLORS["panel"])
        video_row.pack(fill="x")
        entry = self._entry(video_row, self.video_var)
        entry.pack(side="left", fill="x", expand=True, ipady=9)
        self._button(video_row, "Browse", self.choose_video, secondary=True).pack(
            side="left", padx=(8, 0)
        )

        self._field_label(parent, "MATCH NAME")
        self._entry(parent, self.match_var).pack(fill="x", ipady=9)

        self._field_label(parent, "SET RANGES — REQUIRED")
        self.ranges_text = tk.Text(
            parent,
            height=3,
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["blue"],
            font=("Consolas", 10),
            padx=8,
            pady=8,
        )
        self.ranges_text.pack(fill="x")
        tk.Label(
            parent,
            text="Enter one range per line, e.g. 00:05:10 - 00:29:08.",
            wraplength=325,
            justify="left",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(5, 8))

        picker_row = tk.Frame(parent, bg=COLORS["panel"])
        picker_row.pack(fill="x")
        self._button(picker_row, "Preview and mark sets", self.open_set_picker, secondary=True).pack(side="left")
        self._button(picker_row, "Choose models", self.open_model_picker, secondary=True).pack(side="right")

        self._field_label(parent, "PROCESSING DEVICE")
        ttk.Combobox(
            parent,
            textvariable=self.device_var,
            values=list(DEVICE_POLICIES),
            state="readonly",
        ).pack(fill="x")

        ttk.Checkbutton(
            parent,
            text="Generate ball tracking and court heatmap",
            variable=self.heatmap_var,
            command=self._heatmap_toggled,
        ).pack(anchor="w", pady=(8, 8))

        calibration_card = tk.Frame(
            parent,
            bg=COLORS["panel_alt"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=12,
            pady=12,
        )
        calibration_card.pack(fill="x", pady=(0, 16))
        tk.Label(
            calibration_card,
            textvariable=self.calibration_var,
            bg=COLORS["panel_alt"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="left", fill="x", expand=True)
        self.calibrate_button = self._button(
            calibration_card, "Calibrate court", self.open_calibration, secondary=True
        )
        self.calibrate_button.pack(side="right")

        self.run_button = self._button(parent, "Run full pipeline", self.start_pipeline)
        self.run_button.pack(fill="x", pady=(2, 8), ipady=4)
        action_row = tk.Frame(parent, bg=COLORS["panel"])
        action_row.pack(fill="x")
        self.stop_button = self._button(
            action_row, "Stop", self.stop_pipeline, secondary=True
        )
        self.stop_button.configure(state="disabled")
        self.stop_button.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.open_button = self._button(
            action_row, "Open results", self.open_results, secondary=True
        )
        self.open_button.configure(state="disabled")
        self.open_button.pack(side="left", fill="x", expand=True, padx=(4, 0))

    def _button(self, parent, text, command, secondary=False):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=COLORS["panel_alt"] if secondary else COLORS["accent"],
            fg=COLORS["text"] if secondary else "#07140b",
            activebackground=COLORS["border"] if secondary else COLORS["accent_hover"],
            activeforeground=COLORS["text"] if secondary else "#07140b",
            disabledforeground=COLORS["muted"],
            relief="flat",
            padx=14,
            pady=8,
            font=("Segoe UI Semibold", 9),
            cursor="hand2",
        )

    def _build_progress_panel(self, parent):
        top = tk.Frame(parent, bg=COLORS["panel"])
        top.grid(row=0, column=0, sticky="ew")
        tk.Label(
            top,
            text="Processing stages",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI Semibold", 14),
        ).pack(side="left")
        tk.Label(
            top,
            textvariable=self.summary_var,
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="right")

        stage_frame = tk.Frame(parent, bg=COLORS["panel"])
        stage_frame.grid(row=1, column=0, sticky="ew", pady=(16, 12))
        stage_frame.grid_columnconfigure(0, weight=1)
        stage_frame.grid_columnconfigure(1, weight=1)
        for index, (key, title, description) in enumerate(STAGES):
            card = tk.Frame(
                stage_frame,
                bg=COLORS["panel_alt"],
                highlightbackground=COLORS["border"],
                highlightthickness=1,
                padx=12,
                pady=9,
            )
            card.grid(
                row=index // 2,
                column=index % 2,
                sticky="ew",
                padx=(0, 6) if index % 2 == 0 else (6, 0),
                pady=4,
            )
            icon = tk.Label(
                card,
                text="○",
                width=2,
                bg=COLORS["panel_alt"],
                fg=COLORS["muted"],
                font=("Segoe UI Semibold", 13),
            )
            icon.pack(side="left", padx=(0, 8))
            text_frame = tk.Frame(card, bg=COLORS["panel_alt"])
            text_frame.pack(side="left", fill="x", expand=True)
            tk.Label(
                text_frame,
                text=title,
                bg=COLORS["panel_alt"],
                fg=COLORS["text"],
                font=("Segoe UI Semibold", 9),
            ).pack(anchor="w")
            message = tk.Label(
                text_frame,
                text=description,
                bg=COLORS["panel_alt"],
                fg=COLORS["muted"],
                font=("Segoe UI", 8),
                anchor="w",
            )
            message.pack(anchor="w")
            self.stage_widgets[key] = (icon, message)

        log_frame = tk.Frame(parent, bg=COLORS["panel_alt"])
        log_frame.grid(row=2, column=0, sticky="nsew", pady=(4, 10))
        self.log = ScrolledText(
            log_frame,
            bg="#070b14",
            fg="#cbd5e1",
            insertbackground=COLORS["text"],
            relief="flat",
            font=("Cascadia Mono", 9),
            padx=12,
            pady=10,
            wrap="word",
            state="disabled",
        )
        self.log.pack(fill="both", expand=True)

        self.progress = ttk.Progressbar(
            parent,
            mode="indeterminate",
            style="Volleylitics.Horizontal.TProgressbar",
        )
        self.progress.grid(row=3, column=0, sticky="ew")

    def choose_video(self):
        filename = filedialog.askopenfilename(title="Choose a match video", filetypes=VIDEO_TYPES)
        if not filename:
            return
        path = Path(filename)
        self.video_var.set(str(path))
        self.match_var.set(slugify(path.stem))
        self.ranges_text.delete("1.0", "end")
        self.summary_var.set(path.name)

    def _load_calibration(self, *_):
        candidate = OUTPUT_ROOT / slugify(self.match_var.get()) / "calibration.json"
        if candidate.is_file():
            self._calibration_saved(candidate)
        else:
            self.calibration_path = None
            self.calibration_var.set("Not calibrated")
            self._set_stage("calibration", "pending", "Click Calibrate court before running")

    def _run_picker(self, script, arguments):
        with tempfile.TemporaryDirectory(prefix="volleylitics-") as directory:
            result = Path(directory) / "result"
            completed = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / script), "--output", str(result), *arguments],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if completed.returncode:
                raise ValueError(completed.stderr.strip() or completed.stdout.strip() or "The picker could not open.")
            if result.is_file():
                return result.read_text(encoding="utf-8").strip()
        return None

    def open_set_picker(self):
        video = Path(self.video_var.get().strip())
        if not video.is_file():
            messagebox.showerror("Video not found", "Choose a valid match video.")
            return
        try:
            ranges = parse_set_ranges(self.ranges_text.get("1.0", "end"))
            result = self._run_picker(
                "video_previewer.py",
                [
                    "--video",
                    str(video.resolve()),
                    "--initial-ranges-json",
                    json.dumps(ranges),
                    "--require-ranges",
                ],
            )
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot open set picker", str(exc))
            return
        if result is not None:
            self.ranges_text.delete("1.0", "end")
            self.ranges_text.insert("1.0", result)

    def open_model_picker(self):
        try:
            result = self._run_picker(
                "model_selector.py", ["--initial-json", json.dumps(self.models)]
            )
            if result is not None:
                self.models = json.loads(result)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot choose models", str(exc))

    def _heatmap_toggled(self):
        enabled = self.heatmap_var.get()
        if not enabled:
            self._set_stage("heatmap", "skipped", "Heatmap generation disabled")
        else:
            self._set_stage("heatmap", "pending", "Landings, trajectories, and court map")

    def open_calibration(self):
        video = Path(self.video_var.get().strip())
        if not video.is_file():
            messagebox.showinfo("Choose a video", "Choose a valid match video first.")
            return
        match_id = slugify(self.match_var.get())
        self.match_var.set(match_id)
        path = OUTPUT_ROOT / match_id / "calibration.json"
        CalibrationWindow(self, video, path, self._calibration_saved)

    def _calibration_saved(self, path: Path):
        self.calibration_path = path
        self.calibration_var.set(f"Ready · {path.name}")
        self._set_stage("calibration", "complete", "Six court reference points saved")

    def _set_stage(self, key, status, message=""):
        if key not in self.stage_widgets:
            return
        icon, message_label = self.stage_widgets[key]
        symbol, color = STATUS_STYLE.get(status, STATUS_STYLE["pending"])
        icon.configure(text=symbol, fg=color)
        if message:
            message_label.configure(text=message, fg=color if status == "failed" else COLORS["muted"])

    def _reset_stages(self):
        for key, _title, description in STAGES:
            self._set_stage(key, "pending", description)
        if self.calibration_path:
            self._set_stage("calibration", "complete", "Six court reference points saved")
        if not self.heatmap_var.get():
            self._set_stage("heatmap", "skipped", "Heatmap generation disabled")

    def start_pipeline(self):
        if self.process and self.process.poll() is None:
            return
        video = Path(self.video_var.get().strip())
        if not video.is_file():
            messagebox.showerror("Video not found", "Choose a valid match video.")
            return
        match_id = slugify(self.match_var.get())
        self.match_var.set(match_id)
        try:
            ranges = parse_set_ranges(self.ranges_text.get("1.0", "end"))
        except ValueError as exc:
            messagebox.showerror("Invalid set ranges", str(exc))
            return
        if not ranges:
            messagebox.showerror("Set ranges required", "Add at least one set range before running.")
            return
        if self.calibration_path is None or not self.calibration_path.is_file():
            messagebox.showerror(
                "Calibration required",
                "Ball activity uses the calibrated net height. Click Calibrate court and select all six reference points first.",
            )
            return

        self.last_output_dir = OUTPUT_ROOT / match_id
        command = [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "run_pipeline.py"),
            "--video",
            str(video.resolve()),
            "--match-id",
            match_id,
            "--output-root",
            str(OUTPUT_ROOT),
            "--segments-json",
            json.dumps(ranges),
            "--device",
            DEVICE_POLICIES[self.device_var.get()],
            "--calibration",
            str(self.calibration_path),
        ]
        for model, path in self.models.items():
            command.extend([f"--{model}-model", path])
        if not self.heatmap_var.get():
            command.append("--skip-heatmap")

        self._reset_stages()
        self._clear_log()
        self._append_log(f"Starting {video.name}\n")
        self.run_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.open_button.configure(state="disabled")
        self.was_cancelled = False
        self.progress.start(12)
        self.summary_var.set("Processing…")
        threading.Thread(target=self._run_worker, args=(command,), daemon=True).start()

    def _run_worker(self, command):
        creation_flags = 0
        if os.name == "nt":
            creation_flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        try:
            self.process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creation_flags,
                env=environment,
            )
            assert self.process.stdout is not None
            for line in self.process.stdout:
                self.events.put(("line", line))
            return_code = self.process.wait()
            self.events.put(("finished", return_code))
        except Exception as exc:
            self.events.put(("worker_error", str(exc)))

    def _poll_events(self):
        try:
            while True:
                event_type, value = self.events.get_nowait()
                if event_type == "line":
                    self._handle_line(value)
                elif event_type == "finished":
                    self._pipeline_finished(value)
                elif event_type == "worker_error":
                    self._append_log(f"ERROR: {value}\n")
                    self._pipeline_finished(1)
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _handle_line(self, line: str):
        stripped = line.strip()
        if stripped.startswith(EVENT_PREFIX):
            try:
                payload = json.loads(stripped[len(EVENT_PREFIX) :])
            except json.JSONDecodeError:
                self._append_log(line)
                return
            stage = payload.get("stage")
            status = payload.get("status", "pending")
            message = payload.get("message", "")
            self._set_stage(stage, status, message)
            if stage == "complete" and payload.get("output_dir"):
                self.last_output_dir = Path(payload["output_dir"])
            self.summary_var.set(message)
            self._append_log(f"[{stage}] {message}\n")
        else:
            self._append_log(line.replace("\r", "\n"))

    def _append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _pipeline_finished(self, return_code):
        self.progress.stop()
        self.run_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.process = None
        if self.was_cancelled:
            self.summary_var.set("Processing stopped")
            self._set_stage("complete", "failed", "Stopped by user")
        elif return_code == 0:
            self.summary_var.set("Processing complete")
            self.open_button.configure(state="normal")
            self._show_result_preview()
        else:
            self.summary_var.set("Processing failed — see the log")
            self._set_stage("complete", "failed", "Pipeline failed; see the log below")
            if self.last_output_dir and self.last_output_dir.exists():
                self.open_button.configure(state="normal")

    def stop_pipeline(self):
        if not self.process or self.process.poll() is not None:
            return
        self.was_cancelled = True
        self._append_log("\nStopping the pipeline…\n")
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    check=False,
                )
            else:
                self.process.terminate()
        except OSError as exc:
            self._append_log(f"Could not stop process: {exc}\n")

    def open_results(self):
        path = self.last_output_dir
        if not path or not path.exists():
            messagebox.showinfo("No results yet", "Run the pipeline first.")
            return
        try:
            if os.name == "nt":
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except OSError as exc:
            messagebox.showerror("Could not open results", str(exc))

    def _show_result_preview(self):
        if not self.last_output_dir:
            return
        image_path = self.last_output_dir / "heatmap" / "court_map_all.png"
        if not image_path.is_file():
            return
        try:
            from PIL import Image, ImageTk

            image = Image.open(image_path)
            image.thumbnail((420, 260), Image.Resampling.LANCZOS)
            self.preview_image = ImageTk.PhotoImage(image)
            preview = tk.Toplevel(self)
            preview.title("Volleylitics result")
            preview.configure(bg=COLORS["bg"])
            tk.Label(
                preview,
                text="Court map ready",
                bg=COLORS["bg"],
                fg=COLORS["text"],
                font=("Segoe UI Semibold", 15),
                pady=14,
            ).pack()
            tk.Label(preview, image=self.preview_image, bg=COLORS["bg"]).pack(
                padx=18, pady=(0, 18)
            )
        except Exception as exc:
            self._append_log(f"Could not preview court map: {exc}\n")

    def on_close(self):
        if self.process and self.process.poll() is None:
            if not messagebox.askyesno(
                "Processing is running", "Stop processing and close Volleylitics?"
            ):
                return
            self.stop_pipeline()
        self.destroy()


def self_check() -> int:
    assert slugify("My Match 01.mp4") == "My-Match-01-mp4"
    assert parse_time("01:02:03") == 3723
    assert parse_time("05:30") == 330
    assert parse_set_ranges("00:01:00 - 00:02:00\n03:00 - 04:00") == [
        [60.0, 120.0],
        [180.0, 240.0],
    ]
    print("Volleylitics GUI self-check passed")
    return 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        raise SystemExit(self_check())
    app = VolleyliticsApp()
    app.mainloop()
