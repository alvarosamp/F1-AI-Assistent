"""Compact lap payload and optional LLM race-engineer summary."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .corners import CornerMap, corner_metrics
from .laps import LapTrace
from .packets import CarDamage

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 300
WHEELS = ("RL", "RR", "FL", "FR")

SYSTEM_PROMPT = (
    "Você é um engenheiro de corrida de F1. Resuma a volta/stint em pt-BR, em 3 a 5 "
    "frases curtas, a partir do JSON de dados recebido. Aponte 1 ou 2 curvas onde "
    "o tempo é perdido e uma observação concreta de consistência. "
    "NÃO dê ordens de frenagem (como frear mais tarde) nem instruções de pilotagem "
    "relevantes para segurança: apenas observações sobre os dados. "
    "Não invente números que não estejam no JSON."
)


def _r(x: float, nd: int = 1) -> float:
    return round(float(x), nd)


def build_payload(laps: list[LapTrace], corner_map: CornerMap,
                  damage: CarDamage) -> dict:
    valid = [t for t in laps if t.valid]
    times = [int(t.time_ms) for t in valid]
    payload: dict = {
        "lap_count": len(valid),
        "lap_times_ms": times,
        "best_lap_ms": min(times) if times else None,
        "lap_time_std_ms": _r(np.std(times)) if times else None,
        "corners": [],
        "tyre_wear_pct": {w: _r(v) for w, v in zip(WHEELS, damage.tyre_wear)},
    }
    if not valid:
        return payload
    best = min(valid, key=lambda t: t.time_ms)
    corners = corner_map.corners()
    per_lap = [corner_metrics(t, corners) for t in valid]
    best_m = per_lap[valid.index(best)]
    for c in corners:
        ms = [m[c.number] for m in per_lap if c.number in m]
        if not ms:
            continue
        brakes = [m.brake_start_m for m in ms]
        t_ms = [m.corner_time_ms for m in ms]
        ref = best_m.get(c.number)
        payload["corners"].append({
            "number": c.number,
            "mean_time_ms": int(round(np.mean(t_ms))),
            "best_time_ms": int(min(t_ms)),
            "mean_exit_kph": _r(np.mean([m.exit_speed_kph for m in ms])),
            "brake_delta_m": _r(np.mean(brakes) - ref.brake_start_m) if ref else None,
            "brake_std_m": _r(np.std(brakes)),
        })
    return payload


def _save(payload: dict, out_dir: Path) -> None:
    try:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        (out_dir / f"summary_{ts}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def summarize(payload: dict, client=None, out_dir: Path = Path("out")) -> str | None:
    """LLM summary text, or None (payload saved to out_dir) on any failure."""
    try:
        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("no api key")
            import anthropic
            client = anthropic.Anthropic()
        resp = client.messages.create(
            model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT,
            messages=[{"role": "user",
                       "content": json.dumps(payload, ensure_ascii=False)}])
        text = resp.content[0].text
        if not text or not text.strip():
            raise RuntimeError("empty response")
        return text
    except Exception:
        _save(payload, out_dir)
        return None
