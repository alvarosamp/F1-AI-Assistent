import hashlib
import subprocess
from pathlib import Path

from engenheiro.rules import Callout
from engenheiro.speech import FakeSpeaker, MacSpeaker, SpeechQueue


def co(text="Freia mais tarde", corner=3, prio=3, kind="describe", t=0.0):
    return Callout(kind=kind, text=text, corner=corner, priority=prio, created_at=t)


def make():
    sp = FakeSpeaker()
    return sp, SpeechQueue(sp)


def test_speaks_fresh_callout_and_clears_queue():
    sp, q = make()
    q.push(co(t=0.0), now=0.0)
    q.tick(now=1.0)
    q.tick(now=1.5)
    assert sp.spoken == ["Freia mais tarde"]


def test_drops_stale_callout():
    sp, q = make()
    q.push(co(t=0.0), now=0.0)
    q.tick(now=3.5)
    assert sp.spoken == []
    q.tick(now=3.6)
    assert sp.spoken == []


def test_one_phrase_per_corner():
    sp, q = make()
    q.push(co("Primeira", corner=3), now=0.0)
    q.tick(now=0.1)
    q.push(co("Segunda", corner=3, kind="order", prio=2), now=0.2)
    q.tick(now=0.3)
    assert sp.spoken == ["Primeira"]
    q.push(co("Outra curva", corner=4), now=0.4)
    q.tick(now=0.5)
    assert sp.spoken == ["Primeira", "Outra curva"]
    q.new_lap()
    q.push(co("Terceira", corner=3), now=1.0)
    q.tick(now=1.1)
    assert sp.spoken[-1] == "Terceira"


def test_new_callout_replaces_queued_one():
    sp, q = make()
    q.push(co("Velha", corner=3, prio=3), now=0.0)
    q.push(co("Nova", corner=4, prio=3), now=0.1)
    q.tick(now=0.2)
    assert sp.spoken == ["Nova"]


def test_less_urgent_does_not_replace_more_urgent():
    sp, q = make()
    q.push(co("Ordem", corner=3, kind="order", prio=2), now=0.0)
    q.push(co("Descricao", corner=4, prio=3), now=0.1)
    q.tick(now=0.2)
    assert sp.spoken == ["Ordem"]


def test_state_callout_replaces_queued_describe():
    sp, q = make()
    q.push(co("Descricao", corner=3, prio=3), now=0.0)
    q.push(co("Combustivel baixo", corner=None, prio=1, kind="state"), now=0.1)
    q.tick(now=0.2)
    assert sp.spoken == ["Combustivel baixo"]


def test_busy_speaker_defers_speaking():
    sp, q = make()
    sp.busy = True
    q.push(co(), now=0.0)
    q.tick(now=1.0)
    assert sp.spoken == []
    sp.busy = False
    q.tick(now=2.0)
    assert sp.spoken == ["Freia mais tarde"]


def test_long_phrase_is_shortened_or_dropped():
    sp, q = make()
    q.push(co("Freia mais tarde na curva quatro, senao perde tempo na saida"), now=0.0)
    q.tick(now=0.1)
    assert sp.spoken == ["Freia mais tarde na curva quatro"]
    sp2, q2 = make()
    q2.push(co("um dois tres quatro cinco seis sete oito nove dez"), now=0.0)
    q2.tick(now=0.1)
    assert sp2.spoken == []


def test_clear_on_pause():
    sp, q = make()
    q.push(co(), now=0.0)
    q.clear()
    q.tick(now=0.1)
    assert sp.spoken == []


def test_mac_speaker_uses_cache(tmp_path, monkeypatch):
    runs, pops = [], []

    class P:
        def poll(self):
            return None

    def fake_run(argv, **kw):
        runs.append(argv)
        Path(argv[argv.index("-o") + 1]).write_bytes(b"x")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kw: pops.append(argv) or P())
    cache = tmp_path / "c" / "d"
    sp = MacSpeaker(cache_dir=cache)
    sp.speak("Freia mais tarde")
    sp.speak("Freia mais tarde")
    assert len(runs) == 1 and len(pops) == 2
    name = hashlib.sha1("LucianaFreia mais tarde".encode()).hexdigest() + ".aiff"
    assert runs[0][:3] == ["say", "-v", "Luciana"] and runs[0][-1] == "Freia mais tarde"
    assert pops[0] == ["afplay", str(cache / name)]
    assert sp.is_busy()
