"""Post-HITL rally timeline editor with synchronized video and audio."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from rally_timeline_model import RallyTimelineModel, SetRange, TimelineValidationError
from video_previewer import (
    AudioPlayer,
    clamp_audio_volume,
    detect_audio_support,
    format_timestamp,
)


COLORS = {
    "bg": "#080c16",
    "panel": "#111827",
    "panel_alt": "#182235",
    "video": "#03050a",
    "text": "#f8fafc",
    "muted": "#94a3b8",
    "line": "#2a3850",
    "blue": "#38bdf8",
    "green": "#34d399",
    "yellow": "#fbbf24",
    "orange": "#fb923c",
    "red": "#f87171",
    "purple": "#c084fc",
}

SET_COLORS = ("#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185", "#22d3ee")
LONG_RALLY_SECONDS = 40.0


class RallyTimelineEditor(tk.Tk):
    def __init__(
        self,
        video_path: Path,
        rallies_path: Path,
        set_ranges: list[object] | None,
    ) -> None:
        super().__init__()
        self.video_path = video_path
        self.rallies_path = rallies_path
        self.capture = cv2.VideoCapture(str(video_path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(self.fps) or self.fps <= 0:
            self.fps = 30.0
        frame_count = float(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = frame_count / self.fps if frame_count > 0 else 0.0
        if self.duration <= 0:
            raise RuntimeError("Could not determine the video duration")

        raw_rallies = json.loads(rallies_path.read_text(encoding="utf-8"))
        if not isinstance(raw_rallies, list):
            raise ValueError("The reviewed rally file must contain a JSON list")
        self.model = RallyTimelineModel(raw_rallies, self.duration, set_ranges)
        self.selected_id: int | None = None
        self.pending_add_start: float | None = None
        self.pending_add_set: int | None = None
        self.pending_split_end: float | None = None
        self.pending_split_id: int | None = None
        self.dirty = False
        self.saved_once = False

        self.current_time = 0.0
        self.playing = False
        self.play_anchor_wall = 0.0
        self.play_anchor_time = 0.0
        self.seek_job: str | None = None
        self.updating_seek = False
        self.photo: ImageTk.PhotoImage | None = None
        self.lane_geometry: dict[int, tuple[SetRange, float, float, float, float]] = {}

        self.audio_support = detect_audio_support(video_path)
        self.audio_player = AudioPlayer(video_path, self.audio_support)

        self.title(f"Rally Timeline Review — {video_path.name}")
        self.geometry("1480x940")
        self.minsize(1100, 760)
        self.configure(bg=COLORS["bg"])
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._configure_styles()
        self._build_ui()
        self._bind_shortcuts()
        self._seek(0.0, resume=False)
        self.after(30, self._tick)

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Timeline.Horizontal.TScale",
            background=COLORS["panel"],
            troughcolor=COLORS["panel_alt"],
        )
        style.configure(
            "Timeline.TCombobox",
            fieldbackground=COLORS["panel_alt"],
            background=COLORS["panel_alt"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["text"],
        )

    def _button(self, parent, text, command, *, accent=False, danger=False, width=None):
        background = COLORS["blue"] if accent else COLORS["red"] if danger else COLORS["panel_alt"]
        foreground = "#04121a" if accent else COLORS["text"]
        return tk.Button(
            parent,
            text=text,
            command=command,
            width=width,
            bg=background,
            fg=foreground,
            activebackground=COLORS["yellow"] if accent else COLORS["blue"],
            activeforeground="#07111c",
            relief="flat",
            bd=0,
            padx=12,
            pady=7,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )

    def _build_ui(self) -> None:
        header = tk.Frame(self, bg=COLORS["bg"])
        header.pack(fill="x", padx=22, pady=(14, 8))
        title_group = tk.Frame(header, bg=COLORS["bg"])
        title_group.pack(side="left")
        tk.Label(
            title_group,
            text="RALLY TIMELINE REVIEW",
            bg=COLORS["bg"],
            fg=COLORS["blue"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_group,
            text="Inspect the match after ambiguity review",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w")
        self.dirty_var = tk.StringVar(value="No unsaved edits")
        tk.Label(
            header,
            textvariable=self.dirty_var,
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="right", padx=(12, 0))
        self._button(header, "Save & continue", self.save_and_close, accent=True).pack(side="right")
        self._button(header, "Save", self.save).pack(side="right", padx=8)

        player = tk.Frame(self, bg=COLORS["panel"], padx=12, pady=10)
        player.pack(fill="x", padx=22, pady=(0, 8))
        self.video_panel = tk.Frame(player, height=255, bg=COLORS["video"])
        self.video_panel.pack(fill="both", expand=True)
        self.video_panel.pack_propagate(False)
        self.video_label = tk.Label(
            self.video_panel,
            text="Loading video…",
            bg=COLORS["video"],
            fg=COLORS["muted"],
        )
        self.video_label.pack(fill="both", expand=True)

        self.time_var = tk.StringVar(value="00:00:00.000")
        seek_row = tk.Frame(player, bg=COLORS["panel"])
        seek_row.pack(fill="x", pady=(8, 4))
        tk.Label(
            seek_row,
            textvariable=self.time_var,
            width=14,
            anchor="w",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Consolas", 11, "bold"),
        ).pack(side="left")
        self.seek_var = tk.DoubleVar(value=0.0)
        self.seek_slider = ttk.Scale(
            seek_row,
            from_=0,
            to=self.duration,
            variable=self.seek_var,
            command=self._seek_slider_changed,
            style="Timeline.Horizontal.TScale",
        )
        self.seek_slider.pack(side="left", fill="x", expand=True, padx=10)
        tk.Label(
            seek_row,
            text=format_timestamp(self.duration),
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Consolas", 10),
        ).pack(side="right")

        controls = tk.Frame(player, bg=COLORS["panel"])
        controls.pack(fill="x")
        self._button(controls, "−5s", lambda: self.skip(-5)).pack(side="left")
        self._button(controls, "−1 frame", lambda: self.skip(-1 / self.fps)).pack(side="left", padx=5)
        self.play_button = self._button(controls, "Play", self.toggle_play, accent=True, width=8)
        self.play_button.pack(side="left", padx=5)
        self._button(controls, "+1 frame", lambda: self.skip(1 / self.fps)).pack(side="left", padx=5)
        self._button(controls, "+5s", lambda: self.skip(5)).pack(side="left")

        self.volume_var = tk.DoubleVar(value=20)
        self.volume_text = tk.StringVar(value="20%")
        tk.Label(
            controls,
            text="Volume",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(22, 6))
        volume = ttk.Scale(
            controls,
            from_=0,
            to=100,
            length=160,
            variable=self.volume_var,
            command=self._volume_changed,
            style="Timeline.Horizontal.TScale",
        )
        volume.pack(side="left")
        tk.Label(
            controls,
            textvariable=self.volume_text,
            width=5,
            bg=COLORS["panel"],
            fg=COLORS["blue"],
            font=("Consolas", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            controls,
            text="Space play/pause · ←/→ seek · right-click timeline for edit actions",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
        ).pack(side="right")

        timeline_panel = tk.Frame(self, bg=COLORS["panel"], padx=12, pady=10)
        timeline_panel.pack(fill="x", padx=22, pady=(0, 8))
        toolbar = tk.Frame(timeline_panel, bg=COLORS["panel"])
        toolbar.pack(fill="x", pady=(0, 8))
        tk.Label(
            toolbar,
            text="Timeline",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 12, "bold"),
        ).pack(side="left")
        self.view_var = tk.StringVar(value="All sets")
        self.view_combo = ttk.Combobox(
            toolbar,
            textvariable=self.view_var,
            values=["All sets", *[f"Set {item.number}" for item in self.model.set_ranges]],
            state="readonly",
            width=12,
            style="Timeline.TCombobox",
        )
        self.view_combo.pack(side="left", padx=(14, 8))
        self.view_combo.bind("<<ComboboxSelected>>", lambda _event: self._view_changed())
        tk.Label(
            toolbar,
            text="Zoom",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
        ).pack(side="left", padx=(10, 5))
        self.zoom_var = tk.DoubleVar(value=1.0)
        zoom = ttk.Scale(
            toolbar,
            from_=1,
            to=20,
            length=210,
            variable=self.zoom_var,
            command=lambda _value: self._draw_timeline(),
            style="Timeline.Horizontal.TScale",
        )
        zoom.pack(side="left")
        self.zoom_text = tk.StringVar(value="1.0×")
        tk.Label(
            toolbar,
            textvariable=self.zoom_text,
            width=6,
            bg=COLORS["panel"],
            fg=COLORS["blue"],
            font=("Consolas", 9, "bold"),
        ).pack(side="left")
        self._button(toolbar, "Fit", self._fit_timeline).pack(side="left", padx=6)
        self._button(toolbar, "Undo", self.undo).pack(side="right")

        canvas_frame = tk.Frame(timeline_panel, bg=COLORS["panel"])
        canvas_frame.pack(fill="x")
        self.timeline = tk.Canvas(
            canvas_frame,
            height=230,
            bg=COLORS["bg"],
            highlightthickness=0,
            cursor="crosshair",
        )
        self.timeline.pack(fill="x", expand=True)
        scroll = ttk.Scrollbar(canvas_frame, orient="horizontal", command=self.timeline.xview)
        scroll.pack(fill="x")
        self.timeline.configure(xscrollcommand=scroll.set)
        self.timeline.bind("<Button-1>", self._timeline_clicked)
        self.timeline.bind("<Button-3>", self._timeline_context_menu)
        self.timeline.bind("<Configure>", lambda _event: self._draw_timeline())

        edit_panel = tk.Frame(self, bg=COLORS["panel"], padx=12, pady=10)
        edit_panel.pack(fill="x", padx=22, pady=(0, 8), before=timeline_panel)
        self.selection_var = tk.StringVar(value="No rally selected · click a colored block")
        tk.Label(
            edit_panel,
            textvariable=self.selection_var,
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 8))
        edit_row = tk.Frame(edit_panel, bg=COLORS["panel"])
        edit_row.pack(fill="x")
        self._button(edit_row, "Approve selected", self.approve_selected).pack(side="left", padx=(0, 5))
        self._button(edit_row, "Selected start ← playhead", self.set_selected_start).pack(side="left")
        self._button(edit_row, "Selected end ← playhead", self.set_selected_end).pack(side="left", padx=5)
        self._button(edit_row, "Delete selected", self.delete_selected, danger=True).pack(side="left", padx=(0, 18))
        self._button(edit_row, "Mark new start", self.mark_new_start).pack(side="left")
        self._button(edit_row, "Finish new rally", self.finish_new_rally).pack(side="left", padx=(5, 18))
        self._button(edit_row, "Split: end first", self.mark_split_end).pack(side="left")
        self._button(edit_row, "Split: start second", self.finish_split).pack(side="left", padx=5)

        self.status_var = tk.StringVar(
            value=(
                f"Edits save directly to {self.rallies_path.name}; clips and analytics will use this list."
            )
        )
        tk.Label(
            edit_panel,
            textvariable=self.status_var,
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            wraplength=1350,
            justify="left",
        ).pack(anchor="w", pady=(8, 0))

        self.context_menu = tk.Menu(
            self,
            tearoff=False,
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            activebackground=COLORS["blue"],
            activeforeground="#06101b",
            relief="flat",
            bd=1,
            font=("Segoe UI", 9),
        )
        self.context_menu.add_command(label="Mark new rally start here", command=self.mark_new_start)
        self.context_menu.add_command(label="Finish new rally here", command=self.finish_new_rally)
        self.context_menu.add_separator()
        self.context_menu.add_command(label="Set selected start here", command=self.set_selected_start)
        self.context_menu.add_command(label="Set selected end here", command=self.set_selected_end)
        self.context_menu.add_command(label="Approve selected rally", command=self.approve_selected)
        self.context_menu.add_separator()
        self.context_menu.add_command(label="End first rally here", command=self.mark_split_end)
        self.context_menu.add_command(label="Start second rally here", command=self.finish_split)
        self.context_menu.add_separator()
        self.context_menu.add_command(label="Delete selected rally", command=self.delete_selected)

        self._draw_timeline()

    def _bind_shortcuts(self) -> None:
        self.bind("<space>", lambda _event: self.toggle_play())
        self.bind("<Left>", lambda event: self.skip(-5 if event.state & 0x1 else -1))
        self.bind("<Right>", lambda event: self.skip(5 if event.state & 0x1 else 1))
        self.bind("<Control-z>", lambda _event: self.undo())
        self.bind("<Control-s>", lambda _event: self.save())

    def _display_frame(self, frame) -> None:
        if frame is None:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        width = self.video_panel.winfo_width()
        height = self.video_panel.winfo_height()
        if width <= 1 or height <= 1:
            width, height = 1200, 360
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self.photo, text="")

    def _set_current_time(self, seconds: float) -> None:
        self.current_time = max(0.0, min(float(seconds), self.duration))
        self.time_var.set(format_timestamp(self.current_time))
        self.updating_seek = True
        self.seek_var.set(self.current_time)
        self.updating_seek = False
        self._draw_playhead()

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

    def _seek_slider_changed(self, value: str) -> None:
        if self.updating_seek:
            return
        if self.seek_job is not None:
            self.after_cancel(self.seek_job)
        self.seek_job = self.after(70, lambda: self._seek(float(value)))

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
            return
        if self.current_time >= self.duration - 0.05:
            self._seek(0.0, resume=False)
        self._start_playback()

    def _start_playback(self) -> None:
        volume = clamp_audio_volume(self.volume_var.get())
        if self.audio_support.available and not self.audio_player.play(self.current_time, volume):
            self.status_var.set("Audio could not start; video-only review remains available.")
        self.playing = True
        self.play_anchor_wall = time.monotonic()
        self.play_anchor_time = self.current_time
        self.play_button.configure(text="Pause")

    def pause(self) -> None:
        self.playing = False
        self.audio_player.stop()
        if hasattr(self, "play_button"):
            self.play_button.configure(text="Play")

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

    def _volume_changed(self, value: str) -> None:
        volume = clamp_audio_volume(float(value))
        self.volume_text.set(f"{volume}%")
        self.audio_player.set_volume(volume)

    def _visible_sets(self) -> list[SetRange]:
        value = self.view_var.get()
        if value == "All sets":
            return self.model.set_ranges
        number = int(value.split()[-1])
        return [self.model.set_range(number)]

    def _view_changed(self) -> None:
        self.timeline.xview_moveto(0)
        self._draw_timeline()

    def _fit_timeline(self) -> None:
        self.zoom_var.set(1.0)
        self.timeline.xview_moveto(0)
        self._draw_timeline()

    @staticmethod
    def _tick_step(span: float, pixels: float) -> float:
        target = max(1.0, span / max(2.0, pixels / 110.0))
        for candidate in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600):
            if candidate >= target:
                return float(candidate)
        return 900.0

    def _draw_timeline(self) -> None:
        if not hasattr(self, "timeline"):
            return
        self.timeline.delete("all")
        zoom = max(1.0, float(self.zoom_var.get()))
        self.zoom_text.set(f"{zoom:.1f}×")
        sets = self._visible_sets()
        single = len(sets) == 1
        lane_height = 170 if single else max(48, min(72, 280 // max(1, len(sets))))
        label_width = 86
        viewport = max(900, self.timeline.winfo_width())
        content_width = max(800, viewport - label_width - 20) * zoom
        total_height = 16 + len(sets) * lane_height
        self.timeline.configure(height=min(300, max(150, total_height + 4)))
        self.timeline.configure(scrollregion=(0, 0, label_width + content_width + 20, total_height))
        self.lane_geometry.clear()

        for lane_index, set_range in enumerate(sets):
            y0 = 10 + lane_index * lane_height
            y1 = y0 + lane_height - 10
            color = SET_COLORS[(set_range.number - 1) % len(SET_COLORS)]
            self.timeline.create_text(
                12,
                y0 + 18,
                text=f"SET {set_range.number}",
                anchor="w",
                fill=color,
                font=("Segoe UI", 10, "bold"),
            )
            self.timeline.create_text(
                12,
                y0 + 39,
                text=f"{format_timestamp(set_range.start)[:8]}",
                anchor="w",
                fill=COLORS["muted"],
                font=("Consolas", 8),
            )
            self.timeline.create_rectangle(
                label_width,
                y0,
                label_width + content_width,
                y1,
                fill=COLORS["panel_alt"],
                outline=color,
                width=2,
            )
            self.lane_geometry[set_range.number] = (
                set_range,
                y0,
                y1,
                float(label_width),
                float(content_width),
            )
            span = set_range.end - set_range.start
            step = self._tick_step(span, content_width)
            tick = math.ceil(set_range.start / step) * step
            while tick <= set_range.end:
                x = label_width + (tick - set_range.start) / span * content_width
                self.timeline.create_line(x, y0, x, y1, fill=COLORS["line"])
                self.timeline.create_text(
                    x + 3,
                    y0 + 8,
                    text=format_timestamp(tick)[:8],
                    anchor="nw",
                    fill=COLORS["muted"],
                    font=("Consolas", 7),
                )
                tick += step

            for rally in self.model.rallies:
                if int(rally["set"]) != set_range.number:
                    continue
                start = float(rally["start"])
                end = float(rally["end"])
                x0 = label_width + (start - set_range.start) / span * content_width
                x1 = label_width + (end - set_range.start) / span * content_width
                editor_id = int(rally["_editor_id"])
                selected = editor_id == self.selected_id
                long_rally = end - start >= LONG_RALLY_SECONDS
                label = str(rally.get("label", ""))
                fill = (
                    COLORS["orange"]
                    if long_rally
                    else COLORS["purple"]
                    if label.startswith("MANUAL")
                    else COLORS["green"]
                    if label == "HITL"
                    else "#2563a6"
                )
                block_top = y0 + 28
                block_bottom = y1 - 10
                tags = ("rally", f"rally:{editor_id}")
                self.timeline.create_rectangle(
                    x0,
                    block_top,
                    max(x0 + 3, x1),
                    block_bottom,
                    fill=fill,
                    outline=COLORS["yellow"] if selected else color,
                    width=4 if selected else 2,
                    tags=tags,
                )
                block_width = x1 - x0
                if block_width > 36:
                    text = (
                        f"{end - start:.1f}s · LONG"
                        if long_rally and block_width > 90
                        else "LONG"
                        if long_rally
                        else f"{end - start:.1f}s"
                    )
                    self.timeline.create_text(
                        x0 + 6,
                        (block_top + block_bottom) / 2,
                        text=text,
                        anchor="w",
                        fill="#06101b",
                        font=("Segoe UI", 8, "bold"),
                        tags=tags,
                    )
        self._draw_playhead()

    def _draw_playhead(self) -> None:
        if not hasattr(self, "timeline"):
            return
        self.timeline.delete("playhead")
        for set_number, (set_range, y0, y1, x0, width) in self.lane_geometry.items():
            if set_range.start <= self.current_time <= set_range.end:
                x = x0 + (self.current_time - set_range.start) / (set_range.end - set_range.start) * width
                self.timeline.create_line(
                    x,
                    y0,
                    x,
                    y1,
                    fill=COLORS["red"],
                    width=2,
                    tags=("playhead",),
                )
                self.timeline.create_polygon(
                    x - 5,
                    y0,
                    x + 5,
                    y0,
                    x,
                    y0 + 8,
                    fill=COLORS["red"],
                    tags=("playhead",),
                )
                break

    def _timeline_position(self, event) -> tuple[float, int] | None:
        x = self.timeline.canvasx(event.x)
        y = self.timeline.canvasy(event.y)
        for set_number, (set_range, y0, y1, x0, width) in self.lane_geometry.items():
            if y0 <= y <= y1 and x0 <= x <= x0 + width:
                ratio = (x - x0) / width
                return set_range.start + ratio * (set_range.end - set_range.start), set_number
        return None

    def _rally_id_at_event(self, event) -> int | None:
        x = self.timeline.canvasx(event.x)
        y = self.timeline.canvasy(event.y)
        items = self.timeline.find_overlapping(x, y, x, y)
        for item in reversed(items):
            for tag in self.timeline.gettags(item):
                if tag.startswith("rally:"):
                    return int(tag.split(":", 1)[1])
        return None

    def _timeline_clicked(self, event) -> None:
        editor_id = self._rally_id_at_event(event)
        position = self._timeline_position(event)
        if editor_id is not None:
            self.select_rally(editor_id)
            rally = self.model.get(editor_id)
            self._seek(float(rally["start"]))
            return
        if position is not None:
            seconds, _set_number = position
            self._seek(seconds)
            return
        x = self.timeline.canvasx(event.x)
        y = self.timeline.canvasy(event.y)
        for set_number, (_set_range, y0, y1, x0, _width) in self.lane_geometry.items():
            if x < x0 and y0 <= y <= y1:
                self.view_var.set(f"Set {set_number}")
                self._view_changed()
                return

    def _timeline_context_menu(self, event) -> None:
        editor_id = self._rally_id_at_event(event)
        position = self._timeline_position(event)
        if editor_id is not None:
            self.select_rally(editor_id)
        if position is not None:
            seconds, _set_number = position
            self._seek(seconds, resume=False)
        self.context_menu.tk_popup(event.x_root, event.y_root)

    def select_rally(self, editor_id: int) -> None:
        self.selected_id = editor_id
        self.pending_split_end = None
        self.pending_split_id = None
        rally = self.model.get(editor_id)
        self.selection_var.set(
            f"Set {rally['set']} · {format_timestamp(rally['start'])} → "
            f"{format_timestamp(rally['end'])} · {rally['duration']:.2f}s · "
            f"{rally.get('label', 'UNKNOWN')}"
        )
        self._draw_timeline()

    def _mark_dirty(self, message: str) -> None:
        self.dirty = True
        self.dirty_var.set("Unsaved timeline edits")
        self.status_var.set(message)
        self._draw_timeline()

    def _require_selected(self) -> int | None:
        if self.selected_id is None:
            messagebox.showinfo("Select a rally", "Click a rally block first.", parent=self)
            return None
        return self.selected_id

    def set_selected_start(self) -> None:
        editor_id = self._require_selected()
        if editor_id is None:
            return
        try:
            self.model.update(editor_id, start=self.current_time)
        except TimelineValidationError as exc:
            messagebox.showerror("Invalid rally start", str(exc), parent=self)
            return
        self.select_rally(editor_id)
        self._mark_dirty("Selected rally start moved to the playhead.")

    def set_selected_end(self) -> None:
        editor_id = self._require_selected()
        if editor_id is None:
            return
        try:
            self.model.update(editor_id, end=self.current_time)
        except TimelineValidationError as exc:
            messagebox.showerror("Invalid rally end", str(exc), parent=self)
            return
        self.select_rally(editor_id)
        self._mark_dirty("Selected rally end moved to the playhead.")

    def mark_new_start(self) -> None:
        self.pending_add_start = self.current_time
        self.pending_add_set = self.model.set_for_time(self.current_time)
        self.status_var.set(
            f"New rally start marked at {format_timestamp(self.current_time)} in set "
            f"{self.pending_add_set}. Seek to its end, then choose Finish new rally."
        )

    def finish_new_rally(self) -> None:
        if self.pending_add_start is None or self.pending_add_set is None:
            messagebox.showinfo("Mark the start", "Mark the new rally start first.", parent=self)
            return
        try:
            editor_id = self.model.add(
                self.pending_add_start,
                self.current_time,
                self.pending_add_set,
            )
        except TimelineValidationError as exc:
            messagebox.showerror("Cannot add rally", str(exc), parent=self)
            return
        self.pending_add_start = None
        self.pending_add_set = None
        self.select_rally(editor_id)
        self._mark_dirty("New rally added to the reviewed rally list.")

    def mark_split_end(self) -> None:
        editor_id = self._require_selected()
        if editor_id is None:
            return
        rally = self.model.get(editor_id)
        if not (float(rally["start"]) < self.current_time < float(rally["end"])):
            messagebox.showerror(
                "Split point outside rally",
                "Move the playhead inside the selected rally.",
                parent=self,
            )
            return
        self.pending_split_end = self.current_time
        self.pending_split_id = editor_id
        self.status_var.set(
            f"First rally will end at {format_timestamp(self.current_time)}. "
            "Seek past any dead time, then choose Split: start second."
        )

    def finish_split(self) -> None:
        if self.pending_split_end is None or self.pending_split_id is None:
            messagebox.showinfo(
                "Mark the first end",
                "Select a rally and mark where the first rally ends.",
                parent=self,
            )
            return
        try:
            second_id = self.model.split(
                self.pending_split_id,
                self.pending_split_end,
                self.current_time,
            )
        except TimelineValidationError as exc:
            messagebox.showerror("Cannot split rally", str(exc), parent=self)
            return
        self.pending_split_end = None
        self.pending_split_id = None
        self.select_rally(second_id)
        self._mark_dirty("Long rally split into two; time between the markers is excluded.")

    def delete_selected(self) -> None:
        editor_id = self._require_selected()
        if editor_id is None:
            return
        self.model.delete(editor_id)
        self.selected_id = None
        self.selection_var.set("No rally selected · click a colored block")
        self._mark_dirty("Rally removed. Use Undo if that was accidental.")

    def approve_selected(self) -> None:
        editor_id = self._require_selected()
        if editor_id is None:
            return
        self.model.approve(editor_id)
        self.select_rally(editor_id)
        self._mark_dirty("Rally approved; the decision will be saved with the timeline.")

    def undo(self) -> None:
        if not self.model.undo():
            self.status_var.set("Nothing to undo.")
            return
        if self.selected_id is not None:
            try:
                self.model.get(self.selected_id)
            except TimelineValidationError:
                self.selected_id = None
                self.selection_var.set("No rally selected · click a colored block")
        self.pending_add_start = None
        self.pending_split_end = None
        self.pending_split_id = None
        self._mark_dirty("Last timeline edit undone.")

    def save(self) -> bool:
        try:
            payload = self.model.serializable()
        except TimelineValidationError as exc:
            messagebox.showerror("Timeline cannot be saved", str(exc), parent=self)
            return False
        if not self.saved_once:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = self.rallies_path.with_name(
                f"{self.rallies_path.stem}.before-timeline-{stamp}.json"
            )
            shutil.copy2(self.rallies_path, backup)
            self.saved_once = True
        temporary = self.rallies_path.with_suffix(self.rallies_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.rallies_path)
        self.dirty = False
        self.dirty_var.set("Timeline saved")
        self.status_var.set(
            f"Saved {len(payload)} rallies to {self.rallies_path.name}. "
            "Clip generation will use these exact intervals."
        )
        return True

    def save_and_close(self) -> None:
        if self.save():
            self._close_now()

    def close(self) -> None:
        if self.dirty:
            answer = messagebox.askyesnocancel(
                "Unsaved timeline edits",
                "Save timeline edits before continuing?",
                parent=self,
            )
            if answer is None:
                return
            if answer and not self.save():
                return
        self._close_now()

    def _close_now(self) -> None:
        self.pause()
        self.capture.release()
        self.destroy()


def load_set_ranges(path: Path | None) -> list[object] | None:
    if path is None or not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("sets", payload.get("ranges"))
    if payload is not None and not isinstance(payload, list):
        raise ValueError("Set ranges file must contain a JSON list")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Review and edit the detected rally timeline")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--rallies-json", required=True, type=Path)
    parser.add_argument("--set-ranges-json", type=Path)
    args = parser.parse_args()
    try:
        editor = RallyTimelineEditor(
            args.video.resolve(),
            args.rallies_json.resolve(),
            load_set_ranges(args.set_ranges_json.resolve() if args.set_ranges_json else None),
        )
        editor.mainloop()
        return 0
    except Exception as exc:
        try:
            messagebox.showerror("Timeline editor error", str(exc))
        except Exception:
            print(f"Timeline editor error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
