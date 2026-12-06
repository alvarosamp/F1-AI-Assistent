"""Speech queue (one phrase, never overlapping) and local macOS voice.

Caller wiring: push(callout, now) after corner exit; tick(now) on every loop
iteration; new_lap() at each lap start; clear() on pause/flashback/session end
or when another corner starts. No threads: the speaker starts playback
without blocking and reports is_busy().
"""
from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path
from typing import Protocol

from .rules import Callout


class Speaker(Protocol):
    def speak(self, text: str) -> None: ...  # non-blocking start

    def is_busy(self) -> bool: ...


class FakeSpeaker:
    """Test double: records spoken texts; set `busy` to simulate playback."""

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.busy = False

    def speak(self, text: str) -> None:
        self.spoken.append(text)

    def is_busy(self) -> bool:
        return self.busy


def shorten(text: str, max_words: int) -> str | None:
    """Keep the longest prefix ending at a clause boundary (, ; . ! ? :) with
    <= max_words words; None if no such prefix exists."""
    text = text.strip()
    if len(text.split()) <= max_words:
        return text
    best = None
    for m in re.finditer(r"[,;.!?:]", text):
        prefix = text[: m.start()].strip()
        if prefix and len(prefix.split()) <= max_words:
            best = prefix
    return best


class SpeechQueue:
    def __init__(self, speaker: Speaker, max_age_s: float = 3.0, max_words: int = 8):
        self.speaker = speaker
        self.max_age_s = max_age_s
        self.max_words = max_words
        self._queued: Callout | None = None
        self._spoken_corners: set[int] = set()

    def new_lap(self) -> None:
        """Forget which corners were spoken (one phrase per corner per lap)."""
        self._spoken_corners.clear()

    def clear(self) -> None:
        self._queued = None

    def push(self, callout: Callout, now: float) -> None:
        if callout.corner is not None and callout.corner in self._spoken_corners:
            return
        short = shorten(callout.text, self.max_words)
        if short is None:
            return  # cannot be said in time: dropped
        if short != callout.text:
            callout = Callout(callout.kind, short, callout.corner,
                              callout.priority, callout.created_at)
        q = self._queued
        if q is None or callout.priority <= q.priority:
            self._queued = callout

    def tick(self, now: float) -> None:
        q = self._queued
        if q is None or self.speaker.is_busy():
            return
        self._queued = None
        if now - q.created_at > self.max_age_s:
            return
        if q.corner is not None:
            self._spoken_corners.add(q.corner)
        self.speaker.speak(q.text)


class MacSpeaker:
    def __init__(self, voice: str = "Luciana", cache_dir: Path = Path("cache/voice")):
        self.voice = voice
        self.cache_dir = Path(cache_dir)
        self._proc = None

    def speak(self, text: str) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha1((self.voice + text).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{name}.aiff"
        if not path.exists():
            subprocess.run(["say", "-v", self.voice, "-o", str(path), text],
                           check=True)
        self._proc = subprocess.Popen(["afplay", str(path)])

    def is_busy(self) -> bool:
        return self._proc is not None and self._proc.poll() is None
