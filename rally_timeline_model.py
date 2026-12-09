"""Pure data model for editing reviewed rally intervals."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Iterable


MIN_RALLY_DURATION = 0.1


@dataclass(frozen=True)
class SetRange:
    number: int
    start: float
    end: float


class TimelineValidationError(ValueError):
    pass


def normalize_set_ranges(
    raw_ranges: Iterable[object] | None,
    rallies: list[dict],
    duration: float,
) -> list[SetRange]:
    normalized: list[SetRange] = []
    for index, item in enumerate(raw_ranges or [], 1):
        if isinstance(item, dict):
            number = int(item.get("set", index))
            start = float(item["start"])
            end = float(item["end"])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            number = index
            start, end = map(float, item)
        else:
            raise TimelineValidationError(f"Invalid set range {index}: {item!r}")
        if start < 0 or end <= start or end > duration + 1e-6:
            raise TimelineValidationError(
                f"Set {number} has invalid range {start:.3f}-{end:.3f}"
            )
        normalized.append(SetRange(number, start, end))

    if normalized:
        return sorted(normalized, key=lambda item: item.number)

    grouped: dict[int, list[dict]] = {}
    for rally in rallies:
        grouped.setdefault(int(rally.get("set", 1)), []).append(rally)
    if not grouped:
        return [SetRange(1, 0.0, duration)]

    provisional = []
    for number in sorted(grouped):
        group = grouped[number]
        start = max(0.0, min(float(item["start"]) for item in group) - 15.0)
        end = min(duration, max(float(item["end"]) for item in group) + 15.0)
        provisional.append([number, start, end])
    for left, right in zip(provisional, provisional[1:]):
        if left[2] > right[1]:
            boundary = (left[2] + right[1]) / 2.0
            left[2] = boundary
            right[1] = boundary
    return [SetRange(int(number), float(start), float(end)) for number, start, end in provisional]


class RallyTimelineModel:
    def __init__(
        self,
        rallies: list[dict],
        duration: float,
        set_ranges: Iterable[object] | None = None,
    ) -> None:
        if duration <= 0:
            raise TimelineValidationError("Video duration must be positive")
        self.duration = float(duration)
        self._next_id = 1
        self.rallies: list[dict] = []
        for rally in rallies:
            item = deepcopy(rally)
            item["start"] = float(item["start"])
            item["end"] = float(item["end"])
            item["set"] = int(item.get("set", 1))
            item["_editor_id"] = self._allocate_id()
            self._refresh_duration(item)
            self.rallies.append(item)
        self.set_ranges = normalize_set_ranges(set_ranges, self.rallies, self.duration)
        self._history: list[list[dict]] = []
        self._sort_and_validate()

    def _allocate_id(self) -> int:
        editor_id = self._next_id
        self._next_id += 1
        return editor_id

    @staticmethod
    def _refresh_duration(rally: dict) -> None:
        rally["duration"] = float(rally["end"]) - float(rally["start"])

    def _remember(self) -> None:
        self._history.append(deepcopy(self.rallies))
        if len(self._history) > 100:
            self._history.pop(0)

    def undo(self) -> bool:
        if not self._history:
            return False
        self.rallies = self._history.pop()
        return True

    def get(self, editor_id: int) -> dict:
        for rally in self.rallies:
            if rally["_editor_id"] == editor_id:
                return rally
        raise TimelineValidationError("The selected rally no longer exists")

    def set_range(self, number: int) -> SetRange:
        for item in self.set_ranges:
            if item.number == number:
                return item
        raise TimelineValidationError(f"Unknown set {number}")

    def set_for_time(self, seconds: float) -> int:
        seconds = float(seconds)
        for item in self.set_ranges:
            if item.start <= seconds <= item.end:
                return item.number
        return min(
            self.set_ranges,
            key=lambda item: min(abs(seconds - item.start), abs(seconds - item.end)),
        ).number

    def add(self, start: float, end: float, set_number: int | None = None) -> int:
        set_number = set_number or self.set_for_time((float(start) + float(end)) / 2.0)
        item = {
            "start": float(start),
            "end": float(end),
            "set": int(set_number),
            "label": "MANUAL",
            "_editor_id": self._allocate_id(),
        }
        self._refresh_duration(item)
        self._remember()
        self.rallies.append(item)
        try:
            self._sort_and_validate()
        except Exception:
            self.rallies = self._history.pop()
            raise
        return int(item["_editor_id"])

    def update(self, editor_id: int, *, start: float | None = None, end: float | None = None) -> None:
        self._remember()
        item = self.get(editor_id)
        if start is not None:
            item["start"] = float(start)
        if end is not None:
            item["end"] = float(end)
        item["source_label"] = item.get("source_label", item.get("label", "UNKNOWN"))
        item["label"] = "MANUAL_EDIT"
        self._refresh_duration(item)
        try:
            self._sort_and_validate()
        except Exception:
            self.rallies = self._history.pop()
            raise

    def approve(self, editor_id: int) -> None:
        self._remember()
        item = self.get(editor_id)
        item["source_label"] = item.get("source_label", item.get("label", "UNKNOWN"))
        item["label"] = "APPROVED"

    def delete(self, editor_id: int) -> None:
        self.get(editor_id)
        self._remember()
        self.rallies = [item for item in self.rallies if item["_editor_id"] != editor_id]

    def split(self, editor_id: int, first_end: float, second_start: float) -> int:
        original = self.get(editor_id)
        original_end = float(original["end"])
        first_end = float(first_end)
        second_start = float(second_start)
        if not (float(original["start"]) < first_end <= second_start < original_end):
            raise TimelineValidationError(
                "Split points must be inside the selected rally and the second start "
                "cannot be before the first end"
            )

        self._remember()
        original["source_label"] = original.get("source_label", original.get("label", "UNKNOWN"))
        original["label"] = "MANUAL_SPLIT"
        original["end"] = first_end
        self._refresh_duration(original)
        second = deepcopy(original)
        second["_editor_id"] = self._allocate_id()
        second["start"] = second_start
        second["end"] = original_end
        self._refresh_duration(second)
        self.rallies.append(second)
        try:
            self._sort_and_validate()
        except Exception:
            self.rallies = self._history.pop()
            raise
        return int(second["_editor_id"])

    def _sort_and_validate(self) -> None:
        self.rallies.sort(key=lambda item: (float(item["start"]), float(item["end"])))
        for rally in self.rallies:
            start = float(rally["start"])
            end = float(rally["end"])
            if start < 0 or end > self.duration + 1e-6:
                raise TimelineValidationError("Rally boundaries must stay inside the video")
            if end - start < MIN_RALLY_DURATION:
                raise TimelineValidationError(
                    f"A rally must be at least {MIN_RALLY_DURATION:.1f} seconds long"
                )
            set_range = self.set_range(int(rally["set"]))
            if start < set_range.start - 1e-6 or end > set_range.end + 1e-6:
                raise TimelineValidationError(
                    f"Rally {start:.3f}-{end:.3f} must stay inside set {set_range.number} "
                    f"({set_range.start:.3f}-{set_range.end:.3f})"
                )
            self._refresh_duration(rally)
        for previous, current in zip(self.rallies, self.rallies[1:]):
            if float(current["start"]) < float(previous["end"]) - 1e-6:
                raise TimelineValidationError(
                    f"Rallies overlap: {previous['start']:.3f}-{previous['end']:.3f} and "
                    f"{current['start']:.3f}-{current['end']:.3f}"
                )

    def serializable(self) -> list[dict]:
        self._sort_and_validate()
        output = []
        for rally in self.rallies:
            item = deepcopy(rally)
            item.pop("_editor_id", None)
            for derived in ("id", "clip_start", "clip_end", "clip_path"):
                item.pop(derived, None)
            self._refresh_duration(item)
            output.append(item)
        return output
