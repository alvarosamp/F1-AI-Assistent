"""SPIKE DESCARTÁVEL: captura pacotes UDP do F1 25 e mostra o que o jogo está enviando.

Não decodifica os campos de telemetria. Só:
  - grava cada pacote bruto num arquivo (para reproduzir depois),
  - lê o cabeçalho assumindo o layout das versões anteriores (F1 23/24):
      uint16 packetFormat, uint8 gameYear, uint8 majorVersion, uint8 minorVersion,
      uint8 packetVersion, uint8 packetId, uint64 sessionUID, float sessionTime,
      uint32 frameIdentifier, uint32 overallFrameIdentifier,
      uint8 playerCarIndex, uint8 secondaryPlayerCarIndex   (29 bytes, little-endian)
    ATENÇÃO: isso NÃO foi confirmado para o F1 25. Se os números do resumo parecerem
    absurdos, o layout do cabeçalho mudou: o arquivo gravado serve para investigar.

Uso (no computador do projeto):
    python3 capture.py --seconds 60
    python3 capture.py --port 20777 --out captura.bin
Ctrl+C para parar antes.
"""
from __future__ import annotations

import argparse
import socket
import struct
import time
from collections import defaultdict

HEADER = struct.Struct("<HBBBBBQfIIBB")  # 29 bytes (suposição, ver acima)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=20777)
    ap.add_argument("--out", default="captura.bin")
    ap.add_argument("--seconds", type=float, default=60.0)
    a = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", a.port))
    sock.settimeout(1.0)
    print(f"Escutando UDP na porta {a.port} por {a.seconds:.0f}s... (Ctrl+C para parar)")

    counts: dict[int, int] = defaultdict(int)
    sizes: dict[int, set] = defaultdict(set)
    formats: dict[tuple, int] = defaultdict(int)
    senders: set = set()
    first_t: dict[int, float] = {}
    last_t: dict[int, float] = {}
    max_gap: dict[int, float] = {}
    t0 = time.time()
    total = 0
    short = 0
    warned = -1

    try:
        with open(a.out, "wb") as f:
            while time.time() - t0 < a.seconds:
                try:
                    data, addr = sock.recvfrom(4096)
                except socket.timeout:
                    elapsed = int(time.time() - t0)
                    if total == 0 and elapsed >= 10 and elapsed % 15 < 1 and elapsed != warned:
                        warned = elapsed
                        print("  ...nada recebido ainda. Confira IP/porta no jogo e o firewall.")
                    continue
                senders.add(addr[0])
                total += 1
                # formato do arquivo: [float64 tempo][uint16 tamanho][bytes]
                f.write(struct.pack("<dH", time.time(), len(data)) + data)
                if len(data) < HEADER.size:
                    short += 1
                    continue
                (fmt, year, major, minor, pver, pid, _uid, _st, frame, _oframe,
                 _pi, _si) = HEADER.unpack_from(data)
                counts[pid] += 1
                sizes[pid].add(len(data))
                formats[(fmt, year, major, minor)] += 1
                now = time.time()
                first_t.setdefault(pid, now)
                if pid in last_t:
                    max_gap[pid] = max(max_gap.get(pid, 0.0), now - last_t[pid])
                last_t[pid] = now
    except KeyboardInterrupt:
        print("\nInterrompido.")

    dur = max(time.time() - t0, 1e-9)
    print(f"\n=== Resumo ({dur:.1f}s, {total} pacotes, remetentes: {sorted(senders) or '-'}) ===")
    if total == 0:
        print("Nenhum pacote chegou. Verifique: UDP ligado no jogo, IP do computador certo, "
              "porta, broadcast desligado, firewall liberando a porta.")
        return
    print("Formatos no cabeçalho (packetFormat, ano, versão maior, versão menor) -> pacotes:")
    for k, v in sorted(formats.items(), key=lambda kv: -kv[1]):
        print(f"  {k} -> {v}")
    print("\nPor packetId: pacotes | por segundo (do 1º ao último pacote do tipo) | "
          "tamanhos | maior intervalo entre pacotes")
    for pid in sorted(counts):
        active = max(last_t[pid] - first_t[pid], 1e-9)
        rate = (counts[pid] - 1) / active if counts[pid] > 1 else 0.0
        print(f"  id {pid:2d}: {counts[pid]:6d} | {rate:6.1f}/s | "
              f"{sorted(sizes[pid])} | {max_gap.get(pid, 0.0):.2f}s")
    print("\n(O frameIdentifier do cabeçalho NÃO é contador de pacotes: ele às vezes pula "
          "sem perda. Por isso não estimamos perda por ele.)")
    if short:
        print(f"\n{short} pacotes menores que o cabeçalho (29 bytes) foram gravados mas não analisados.")
    print(f"\nArquivo bruto: {a.out}")


if __name__ == "__main__":
    main()
