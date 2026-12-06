from pathlib import Path

from engenheiro.packets import PACKET_SIZES_2026, parse_packet, read_capture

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
