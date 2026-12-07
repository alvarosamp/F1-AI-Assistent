import json
from types import SimpleNamespace

import pytest

from engenheiro import summary
from engenheiro.corners import CornerMap
from engenheiro.packets import CarDamage
from conftest import make_trace

DMG = CarDamage((10.5, 11.2, 8.1, 9.0), (0,) * 4, (0,) * 4, (0,) * 4, (0,) * 18)
N = 2400


def many_corners(shift=0, vmin=80):
    return [(300 + 750 * k + shift, 380 + 750 * k + shift, vmin + k, None)
            for k in range(15)]


def make_laps(count=5):
    laps = []
    for i in range(count):
        t = make_trace(many_corners(shift=i * 4, vmin=80 - i), n=N)
        t.time_ms = 90000 + i * 150
        laps.append(t)
    return laps


def build():
    laps = make_laps()
    cm = CornerMap()
    for lap in laps:
        cm.update(lap)
    return summary.build_payload(laps, cm, DMG)


class FakeClient:
    def __init__(self, text="Perdeu tempo na curva 3.", exc=None, empty=False):
        self.calls = []
        self.exc = exc
        self.empty = empty
        self.text = text
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        if self.empty:
            return SimpleNamespace(content=[])
        return SimpleNamespace(content=[SimpleNamespace(text=self.text)])


def test_payload_is_small_and_has_corner_times():
    p = build()
    assert len(json.dumps(p)) < 4096
    assert p["lap_count"] == 5
    assert p["best_lap_ms"] == 90000
    assert len(p["corners"]) == 15
    c = p["corners"][0]
    assert {"number", "mean_time_ms", "best_time_ms", "mean_exit_kph",
            "brake_delta_m", "brake_std_m"} <= set(c)
    assert p["tyre_wear_pct"] == {"RL": 10.5, "RR": 11.2, "FL": 8.1, "FR": 9.0}
    assert p["lap_time_std_ms"] > 0


def test_summary_with_fake_client_returns_text(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    p = build()
    fc = FakeClient()
    assert summary.summarize(p, client=fc, out_dir=tmp_path) == "Perdeu tempo na curva 3."
    kw = fc.calls[0]
    assert kw["model"] == "claude-haiku-5-5"
    assert kw["max_tokens"] == 300
    assert kw["messages"] == [{"role": "user",
                               "content": json.dumps(p, ensure_ascii=False)}]
    assert "NÃO dê ordens" in kw["system"]
    assert list(tmp_path.iterdir()) == []


def test_no_api_key_returns_none_and_saves_payload(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out = tmp_path / "novo"
    p = {"lap_count": 1}
    assert summary.summarize(p, out_dir=out) is None
    files = list(out.glob("summary_*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text()) == p


def test_api_error_returns_none_and_saves_payload(tmp_path):
    p = {"lap_count": 2}
    assert summary.summarize(p, client=FakeClient(exc=RuntimeError("boom")),
                             out_dir=tmp_path) is None
    assert json.loads(next(tmp_path.glob("summary_*.json")).read_text()) == p


def test_empty_response_returns_none_and_saves_payload(tmp_path):
    p = {"lap_count": 3}
    assert summary.summarize(p, client=FakeClient(empty=True), out_dir=tmp_path) is None
    assert json.loads(next(tmp_path.glob("summary_*.json")).read_text()) == p


def test_best_lap_not_first_does_not_crash():
    laps = make_laps()[::-1]
    cm = CornerMap()
    for lap in laps:
        cm.update(lap)
    p = summary.build_payload(laps, cm, DMG)
    assert p["best_lap_ms"] == 90000
    assert p["corners"][0]["brake_delta_m"] is not None


def test_empty_laps_payload():
    p = summary.build_payload([], CornerMap(), DMG)
    assert p["corners"] == [] and p["best_lap_ms"] is None and p["lap_count"] == 0


def test_client_built_with_short_timeout_no_retries(monkeypatch, tmp_path):
    import anthropic
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return FakeClient()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(anthropic, "Anthropic", fake)
    assert summary.summarize({"a": 1}, out_dir=tmp_path) == "Perdeu tempo na curva 3."
    assert seen == {"timeout": 20.0, "max_retries": 0}


def test_save_handles_numpy_and_nan(tmp_path):
    import numpy as np
    p = {"a": np.float64(1.5), "b": np.int64(3), "c": float("nan"),
         "d": np.array([1, 2]), "e": float("inf"), "f": object}
    assert summary.summarize(p, client=FakeClient(exc=RuntimeError()),
                             out_dir=tmp_path) is None
    d = json.loads(next(tmp_path.glob("summary_*.json")).read_text())
    assert d["a"] == 1.5 and d["b"] == 3 and d["c"] is None
    assert d["d"] == [1, 2] and d["e"] is None and isinstance(d["f"], str)


def test_block_without_text_returns_none_and_saves(tmp_path):
    fc = FakeClient()
    fc.messages = SimpleNamespace(create=lambda **kw: SimpleNamespace(
        content=[SimpleNamespace(type="tool_use")]))
    assert summary.summarize({"a": 1}, client=fc, out_dir=tmp_path) is None
    assert len(list(tmp_path.glob("summary_*.json"))) == 1


def test_import_failure_returns_none_and_saves(monkeypatch, tmp_path):
    import sys
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setitem(sys.modules, "anthropic", None)
    assert summary.summarize({"a": 1}, out_dir=tmp_path) is None
    assert len(list(tmp_path.glob("summary_*.json"))) == 1
