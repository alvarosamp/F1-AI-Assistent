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


# --- Decodificadores por carro -------------------------------------------------
# `body` é o que parse_packet devolve (sem cabeçalho); o carro i começa em
# i * STRUCT.size. Bytes de cauda após o array de carros não fazem parte do struct.

TELEMETRY_STRUCT = struct.Struct("<HfffBbHBBH4H4B4BB4f4B")
LAP_STRUCT = struct.Struct("<IIHBHBHBHBfffBBBBBBBBBBBBBBBHHBfB")
STATUS_STRUCT = struct.Struct("<BBBBBfffHHBBHBBBbfffBffffB")
DAMAGE_STRUCT = struct.Struct("<4f4B4B4B18B")


@dataclass
class CarTelemetry:
    speed_kph: int
    throttle: float
    steer: float
    brake: float
    clutch: int
    gear: int
    rpm: int
    drs: int
    rev_pct: int
    rev_bits: int
    brake_temps: tuple[int, ...]  # RL, RR, FL, FR
    tyre_surface: tuple[int, ...]
    tyre_inner: tuple[int, ...]
    engine_temp: int
    tyre_pressure: tuple[float, ...]
    surface_type: tuple[int, ...]


@dataclass
class LapData:
    last_lap_ms: int
    cur_lap_ms: int
    sector1_ms: int
    sector1_min: int
    sector2_ms: int
    sector2_min: int
    delta_front_ms: int
    delta_front_min: int
    delta_leader_ms: int
    delta_leader_min: int
    lap_distance: float
    total_distance: float
    safety_car_delta: float
    position: int
    lap_num: int
    pit_status: int
    num_pit_stops: int
    sector: int
    lap_invalid: int
    penalties: int
    total_warnings: int
    corner_cut_warnings: int
    unserved_drive_through: int
    unserved_stop_go: int
    grid_position: int
    driver_status: int
    result_status: int
    pit_lane_timer_active: int
    pit_lane_time_ms: int
    pit_stop_time_ms: int
    pit_stop_should_serve_pen: int
    speed_trap_fastest_speed: float
    speed_trap_fastest_lap: int


@dataclass
class CarStatus:
    traction_control: int
    abs: int
    fuel_mix: int
    front_brake_bias: int
    pit_limiter: int
    fuel_in_tank: float
    fuel_capacity: float
    fuel_remaining_laps: float
    max_rpm: int
    idle_rpm: int
    max_gears: int
    drs_allowed: int
    drs_activation_distance: int
    actual_compound: int
    visual_compound: int
    tyre_age_laps: int
    fia_flags: int
    engine_power_ice: float
    engine_power_mguk: float
    ers_store: float
    ers_mode: int
    ers_harvest_mguk: float
    ers_harvest_mguh: float
    ers_deployed: float
    extra_float: float  # campo float final sem nome na especificação
    network_paused: int


@dataclass
class CarDamage:
    tyre_wear: tuple[float, ...]  # %
    tyre_damage: tuple[int, ...]
    brake_damage: tuple[int, ...]
    blisters: tuple[int, ...]
    components: tuple[int, ...]  # 18 bytes: asas, assoalho, motor etc.


def _offset(struct_: struct.Struct, car: int) -> int:
    if car < 0:
        raise IndexError(car)
    return car * struct_.size


def decode_car_telemetry(body: bytes, car: int) -> CarTelemetry:
    v = TELEMETRY_STRUCT.unpack_from(body, _offset(TELEMETRY_STRUCT, car))
    return CarTelemetry(*v[:10], v[10:14], v[14:18], v[18:22], v[22], v[23:27], v[27:31])


def decode_lap_data(body: bytes, car: int) -> LapData:
    return LapData(*LAP_STRUCT.unpack_from(body, _offset(LAP_STRUCT, car)))


def decode_car_status(body: bytes, car: int) -> CarStatus:
    return CarStatus(*STATUS_STRUCT.unpack_from(body, _offset(STATUS_STRUCT, car)))


def decode_car_damage(body: bytes, car: int) -> CarDamage:
    v = DAMAGE_STRUCT.unpack_from(body, _offset(DAMAGE_STRUCT, car))
    return CarDamage(v[0:4], v[4:8], v[8:12], v[12:16], v[16:])
