from pathlib import Path

from engenheiro.packets import (
    DAMAGE_STRUCT, LAP_STRUCT, PACKET_SIZES_2026, STATUS_STRUCT, TELEMETRY_STRUCT,
    decode_car_damage, decode_car_status, decode_car_telemetry, decode_lap_data,
    parse_packet, read_capture,
)

FIXTURE = Path(__file__).parent / "data" / "captura_10s.bin"


def test_all_fixture_packets_parse():
    n = 0
    for _, data in read_capture(FIXTURE):
        parsed = parse_packet(data)
        assert parsed is not None
        header, _body = parsed
        assert header.packet_format == 2026
        assert header.game_year == 25
        # única exceção: eventos pré-sessão (id 3, session_time == 0) vêm com índice 0
        if header.packet_id == 3 and header.session_time == 0:
            assert header.player_car_index == 0
        else:
            assert header.player_car_index == 10
        n += 1
    assert n > 0


def test_sizes_table():
    assert PACKET_SIZES_2026 == {
        0: 1325, 1: 926, 2: 1399, 3: 45, 4: 1470, 5: 1233, 6: 1448, 7: 1445,
        8: 1134, 9: 1062, 10: 1133, 11: 1460, 12: 231, 13: 273, 14: 104,
        15: 1231, 16: 269,
    }


def _first_packet():
    _, data = next(iter(read_capture(FIXTURE)))
    return data


def test_wrong_format_or_size_returns_none():
    data = _first_packet()
    wrong_format = (2025).to_bytes(2, "little") + data[2:]
    assert parse_packet(wrong_format) is None
    assert parse_packet(data[:-1]) is None
    assert parse_packet(b"") is None


def test_unknown_packet_id_returns_none():
    data = bytearray(_first_packet())
    data[6] = 99  # packet_id fica no byte 6 do cabeçalho
    assert parse_packet(bytes(data)) is None


def test_size_plus_one_returns_none():
    assert parse_packet(_first_packet() + b"\x00") is None


def _first_body(packet_id):
    """(header, corpo) do primeiro pacote com o id dado e session_time > 0."""
    for _, data in read_capture(FIXTURE):
        header, body = parse_packet(data)
        if header.packet_id == packet_id and header.session_time > 0:
            return header, body
    raise AssertionError(f"sem pacote {packet_id}")


def test_struct_sizes():
    assert TELEMETRY_STRUCT.size == 59
    assert LAP_STRUCT.size == 57
    assert STATUS_STRUCT.size == 59
    assert DAMAGE_STRUCT.size == 46


def test_telemetry_ranges():
    header, body = _first_body(6)
    t = decode_car_telemetry(body, header.player_car_index)
    assert 0 <= t.throttle <= 1
    assert 0 <= t.brake <= 1
    assert -1 <= t.gear <= 8
    assert 0 < t.speed_kph < 400


def test_lap_data_fields():
    header, body = _first_body(2)
    lap = decode_lap_data(body, header.player_car_index)
    assert lap.lap_num == 1
    assert 1 <= lap.position <= 24


def test_status_constants():
    header, body = _first_body(7)
    s = decode_car_status(body, header.player_car_index)
    assert s.fuel_capacity == 110.0
    assert s.max_rpm == 13099


def test_damage_wear_range():
    header, body = _first_body(10)
    d = decode_car_damage(body, header.player_car_index)
    assert len(d.tyre_wear) == 4
    assert all(0 <= w <= 100 for w in d.tyre_wear)
