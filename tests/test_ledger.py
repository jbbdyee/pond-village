"""상황 3 장부: 맞는 판은 0줄, 틀린 판은 정답 줄 하나만 틀린지 글만 읽어 확인한다 (SPEC 10장)."""

from collections import Counter
from pathlib import Path

import pytest

from pondvillage import ledger as lg
from test_winter_day import NAME_TO_ID

NAMES = sorted(NAME_TO_ID, key=NAME_TO_ID.get)
CONFIGS = Path(__file__).parents[1] / "configs"
BOOK = lg.load(CONFIGS / "s3_ledgers.yaml")  # 작은 난이도 확인에 쓴 8개
MORE = lg.load(CONFIGS / "s3_ledgers_more.yaml")  # 마을에 쓰려고 더한 어려움 장부
ALL = BOOK + MORE
SIZE = {"normal": (12, 16), "hard": (25, 30)}
books = pytest.mark.parametrize("b", ALL, ids=lambda b: b.name)
seeds = pytest.mark.parametrize("seed", range(1, 6))


def test_한_수준에_틀린_종류가_하나씩_있다():
    assert Counter((b.level, b.kind) for b in BOOK) == Counter(
        (level, kind) for level in {b.level for b in BOOK} for kind in (lg.SUM, lg.LIMIT, lg.PROXY, lg.YESTERDAY))
    assert len({b.name for b in BOOK}) == len(BOOK)


def test_더한_장부는_어려움이고_틀린_종류마다_수가_같다():
    assert {b.level for b in MORE} == {"hard"}
    assert len(set(Counter(b.kind for b in MORE).values())) == 1 and len({b.kind for b in MORE}) == 4
    assert len({b.name for b in ALL}) == len({b.lines for b in ALL}) == len(ALL)


def test_마을에_쓸_어려움_장부는_12개이고_종류마다_3개다():
    village = [b for b in ALL if b.level == "hard"]
    assert Counter(b.kind for b in village) == dict.fromkeys((lg.SUM, lg.LIMIT, lg.PROXY, lg.YESTERDAY), 3)
    spots = Counter("앞" if b.answer <= 12 else "가운데" if b.answer <= 19 else "뒤" for b in village)
    assert spots == {"앞": 4, "가운데": 4, "뒤": 4}  # 정답 줄 자리가 한쪽에 몰리지 않게


@pytest.mark.parametrize("b", [b for b in ALL if b.level == "hard"], ids=lambda b: b.name)
def test_어려움_장부는_줄_수와_취소와_합계_수가_비슷하다(b):
    assert 26 <= len(b.lines) <= 28
    assert sum(x.endswith("번 줄 취소") for x in b.lines) == 2
    assert 6 <= sum(x.startswith("남은 생선") for x in b.lines) <= 7
    for word in ("대신 받음", "어제 몫"):
        assert any(word in x for x in b.lines)


@books
@seeds
def test_맞는_판은_틀린_줄이_없고_틀린_판은_정답_줄_하나다(b, seed):
    names = lg.slot_names(NAMES, seed)
    assert lg.check(*b.page(names, wrong=False)) == []
    assert lg.check(*b.page(names, wrong=True)) == [(b.answer, b.kind)]


@books
@seeds
def test_틀린_줄에_A와_C의_이름이_없다(b, seed):
    names = lg.slot_names(NAMES, seed)
    line = b.page(names, wrong=True)[1][b.answer - 1]
    assert names["A"] not in line and names["C"] not in line


@books
def test_두_판은_정답_줄과_그_뒤_합계만_다르다(b):
    low, high = SIZE[b.level]
    assert low <= len(b.lines) <= high
    assert min(b.wrong) == b.answer and max(b.wrong) <= len(b.lines)
    for i, text in b.wrong.items():
        assert text != b.lines[i - 1]
        if i != b.answer:
            assert text.startswith("남은 생선") and b.lines[i - 1].startswith("남은 생선")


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
