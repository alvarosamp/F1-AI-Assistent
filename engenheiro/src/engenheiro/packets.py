"""Cabeçalho e validação de pacotes UDP do F1 25 (formato 2026)."""

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

HEADER = struct.Struct("<HBBBBBQfIIBB")
FORMAT_2026 = 2026

# Tamanho total (cabeçalho incluso) por packet_id. Vale só para o formato 2026;
# os ids 8, 9 e 14 vêm de projetos de terceiros e não foram observados.
PACKET_SIZES_2026: dict[int, int] = {
    0: 1325, 1: 926, 2: 1399, 3: 45, 4: 1470, 5: 1233, 6: 1448, 7: 1445,
    8: 1134, 9: 1062, 10: 1133, 11: 1460, 12: 231, 13: 273, 14: 104,
    15: 1231, 16: 269,
}

_RECORD = struct.Struct("<dH")


@dataclass
class Header:
    packet_format: int
    game_year: int
    game_major: int
    game_minor: int
    packet_version: int
    packet_id: int
    session_uid: int
    session_time: float
    frame_id: int
    overall_frame_id: int
    player_car_index: int
    secondary_player_car_index: int


def parse_packet(data: bytes) -> tuple[Header, bytes] | None:
    """Devolve (cabeçalho, corpo), ou None se o formato ou o tamanho não baterem."""
    if len(data) < HEADER.size:
        return None
    header = Header(*HEADER.unpack_from(data))
    if header.packet_format != FORMAT_2026:
        return None
    if PACKET_SIZES_2026.get(header.packet_id) != len(data):
        return None
    return header, data[HEADER.size:]


def read_capture(path: str | Path) -> Iterator[tuple[float, bytes]]:
    """Lê registros [float64 tempo][uint16 tamanho][bytes] de um arquivo .bin.

    Um registro final truncado (cabeçalho ou dados incompletos) é descartado
    em silêncio: a leitura termina sem erro.
    """
    with open(path, "rb") as f:
        while head := f.read(_RECORD.size):
            if len(head) < _RECORD.size:
                return
            timestamp, size = _RECORD.unpack(head)
            data = f.read(size)
            if len(data) < size:
                return
            yield timestamp, data
