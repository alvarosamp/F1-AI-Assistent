"""Speech queue (one phrase, never overlapping) and local macOS voice.

Caller wiring: push(callout, now) after corner exit; tick(now) on every loop
iteration; new_lap() at each lap start; clear() on pause/flashback/session end
or when another corner starts. No threads: playback starts without blocking
(afplay via Popen) and is_busy() reports it; a cache miss does block while
`say` renders the phrase. A stale-dropped callout does not consume its corner,
so the corner may be pushed again.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from .rules import Callout

log = logging.getLogger(__name__)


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
    if not text:
        return None
    if len(text.split()) <= max_words:
        return text
    best = None
    for m in re.finditer(r"[,;.!?:](?=\s|$)", text):
        prefix = text[: m.start()].strip()
        if prefix and len(prefix.split()) <= max_words:
            best = prefix
    return best


class SpeechQueue:
    def __init__(self, speaker: Speaker, max_age_s: float = 3.0, max_words: int = 8,
                 on_discard: Callable[[Callout, str], None] | None = None):
        """on_discard(callout, reason) is called for every callout dropped
        unspoken: "spoken_corner", "too_long", "lower_priority", "replaced",
        "cleared" or "stale"."""
        self.speaker = speaker
        self.on_discard = on_discard
        self.max_age_s = max_age_s
        self.max_words = max_words
        self._queued: Callout | None = None
        self._spoken_corners: set[int] = set()

    def new_lap(self) -> None:
        """Forget which corners were spoken (one phrase per corner per lap)."""
        self._spoken_corners.clear()

    def _discard(self, callout: Callout, reason: str) -> None:
        if self.on_discard is not None:
            self.on_discard(callout, reason)

    def clear(self) -> None:
        q, self._queued = self._queued, None
        if q is not None:
            self._discard(q, "cleared")

    @property
    def queued(self) -> Callout | None:
        """The callout waiting to be spoken (read-only), or None."""
        return self._queued

    def push(self, callout: Callout, now: float) -> None:
        if callout.corner is not None and callout.corner in self._spoken_corners:
            self._discard(callout, "spoken_corner")
            return
        short = shorten(callout.text, self.max_words)
        if short is None:
            self._discard(callout, "too_long")  # cannot be said in time
            return
        if short != callout.text:
            callout = replace(callout, text=short)
        q = self._queued
        if q is None or callout.priority <= q.priority:
            self._queued = callout
            if q is not None:
                self._discard(q, "replaced")
        else:
            self._discard(callout, "lower_priority")

    def tick(self, now: float) -> None:
        q = self._queued
        if q is None or self.speaker.is_busy():
            return
        self._queued = None
        if now - q.created_at > self.max_age_s:
            self._discard(q, "stale")
            return
        if q.corner is not None:
            self._spoken_corners.add(q.corner)
        self.speaker.speak(q.text)


SAY_TIMEOUT_S = 3.0  # synthesis runs inside the UDP loop: never block long


class MacSpeaker:
    def __init__(self, voice: str = "Luciana", cache_dir: Path = Path.home() / ".cache" / "engenheiro" / "voice"):
        self.voice = voice
        self.cache_dir = Path(cache_dir)
        self._proc = None

    def speak(self, text: str) -> None:
        """Never raises for voice failures (logs, stays silent)."""
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha1((self.voice + "\0" + text).encode("utf-8"))
            path = self.cache_dir / f"{key.hexdigest()}.aiff"
            if not path.exists() or path.stat().st_size == 0:
                tmp = path.with_suffix(".tmp")
                try:
                    subprocess.run(
                        ["say", "-v", self.voice, "-o", str(tmp), "--", text],
                        check=True, timeout=SAY_TIMEOUT_S)
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
            self._proc = subprocess.Popen(["afplay", str(path)])
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            log.warning("voice failed: %s", exc)

    def is_busy(self) -> bool:
        return self._proc is not None and self._proc.poll() is None
