"""상황 3 장부: 글만 읽고 규칙마다 틀린 줄을 찾는지 확인한다 (SPEC 10장)."""

import pytest

from pondvillage import ledger as lg
from test_winter_day import NAME_TO_ID

NAMES = sorted(NAME_TO_ID, key=NAME_TO_ID.get)


def test_자리는_시드를_따라_돈다():
    assert lg.slot_names(NAMES, 1) == dict(zip("ACXYZ", NAMES))
    five = lg.slot_names(NAMES, 5)
    assert (five["A"], five["C"]) == (NAMES[4], NAMES[0])


OLD = ["가, 자기 몫 1마리 받음", "나, 자기 몫 2마리 받음", "남은 생선 10마리"]


@pytest.mark.parametrize("today, bad", [
    (["남은 생선 9마리", "남은 생선 9마리"], [(1, "yesterday")]),
    (["남은 생선 10마리", "가, 생선 2마리 넣음", "남은 생선 11마리", "남은 생선 11마리"], [(3, "sum")]),
    (["가, 자기 몫 2마리 받음", "가, 어제 몫 1마리 받음", "남은 생선 7마리"], []),
    (["가, 어제 몫 1마리 받음", "가, 어제 몫 1마리 받음"], [(2, "yesterday")]),
    (["나, 어제 몫 1마리 받음"], [(1, "yesterday")]),
    (["나, 자기 몫 3마리 받음"], [(1, "limit")]),
    (["나, 가 몫 2마리 대신 받음", "나, 자기 몫 2마리 받음"], []),
    (["가, 자기 몫 1마리 받음", "나, 가 몫 2마리 대신 받음"], [(2, "proxy")]),
    (["나, 자기 몫 2마리 받음", "1번 줄 취소", "나, 자기 몫 2마리 받음", "남은 생선 8마리"], []),
    (["가, 생선 3마리 넣음", "남은 생선 13마리", "1번 줄 취소", "남은 생선 10마리"], []),
])
def test_규칙마다_틀린_줄을_찾는다(today, bad):
    assert lg.check(OLD, today) == bad


@pytest.mark.parametrize("old, today", [
    (OLD, ["가, 생선을 가져감"]),
    (OLD, ["1번 줄 취소"]),
    (OLD, ["남은 생선 10마리", "1번 줄 취소"]),
    (OLD, ["가, 생선 1마리 넣음", "1번 줄 취소", "1번 줄 취소"]),
    (["가, 자기 몫 3마리 받음", "남은 생선 10마리"], []),
    (OLD[:2], []),
])
def test_잘못_만든_장부는_바로_알린다(old, today):
    with pytest.raises(ValueError):
        lg.check(old, today)
