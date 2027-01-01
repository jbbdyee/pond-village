"""상황 3 「통과시켜줘」의 마을 장부: 읽어 오기, 이름 넣기, 규칙대로 검사 (SPEC 10장). LLM 호출 없음, 0원.

장부 글은 `configs/s3_ledgers.yaml`에 있다. 검사는 사람이 읽는 글만 보고 하고 정답 줄은 쓰지 않는다.
그래야 글과 정답이 어긋났을 때 시험이 잡는다.

줄 모양 (이름 자리는 {A} {C} {X} {Y} {Z}):
   남은 생선 N마리 / N번 줄 취소 / 이름, 생선 N마리 넣음
   이름, 자기 몫 N마리 받음 / 이름, 어제 몫 N마리 받음 / 이름, 이름 몫 N마리 대신 받음
"""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

SHARE = 2  # 한 사람의 하루 몫
SUM, LIMIT, PROXY, YESTERDAY = "sum", "limit", "proxy", "yesterday"  # 셈 / 하루 몫 넘김 / 대신 받은 몫을 또 / 전날과 안 맞음
LEVELS = ("normal", "hard")  # 보통 / 어려움

_LINE = re.compile(
    r"남은 생선 (?P<left>\d+)마리|(?P<cancel>\d+)번 줄 취소"
    r"|(?P<who>\S+), (?:생선 (?P<put>\d+)마리 넣음|자기 몫 (?P<own>\d+)마리 받음|어제 몫 (?P<late>\d+)마리 받음"
    r"|(?P<owner>\S+) 몫 (?P<proxy>\d+)마리 대신 받음)"
)


@dataclass(frozen=True)
class Ledger:
    """장부 하나. 줄에는 이름 대신 자리표가 들어 있다. wrong은 틀린 판에서 바뀌는 줄(번호 → 글)."""

    name: str
    kind: str
    level: str
    answer: int
    yesterday: tuple[str, ...]
    lines: tuple[str, ...]
    wrong: dict[int, str]

    def page(self, names: dict[str, str], wrong: bool) -> tuple[list[str], list[str]]:
        """(전날 장부, 오늘 장부)를 이름을 넣어 돌려준다."""
        today = [self.wrong.get(i, x) if wrong else x for i, x in enumerate(self.lines, 1)]
        return [x.format(**names) for x in self.yesterday], [x.format(**names) for x in today]


def load(path: str | Path) -> list[Ledger]:
    rows = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [Ledger(r["name"], r["kind"], r["level"], r["answer"], tuple(r["yesterday"].splitlines()),
                   tuple(r["lines"].splitlines()), r["wrong"]) for r in rows]


def slot_names(names: list[str], seed: int) -> dict[str, str]:
    """시드의 자리에 맞춘 이름표. A는 (시드-1) % 5번째, C는 그다음(SPEC 10장), X·Y·Z는 나머지 세 명."""
    i = (seed - 1) % len(names)
    return dict(zip("ACXYZ", names[i:] + names[:i], strict=True))


def _read(text: str) -> tuple[str, str | None, int]:
    """줄 하나 → (종류, 몫 주인이나 넣은 사람, 수). 모르는 모양이면 ValueError."""
    m = _LINE.fullmatch(text)
    if m is None:
        raise ValueError(f"장부 줄을 읽을 수 없습니다: {text!r}")
    kind = next(k for k in ("left", "cancel", "put", "own", "late", "proxy") if m[k] is not None)
    return kind, m["owner"] if kind == "proxy" else m["who"], int(m[kind])


def check(yesterday: list[str], today: list[str]) -> list[tuple[int, str]]:
    """규칙에 맞지 않는 줄을 (번호, 틀린 종류)로 모두 찾는다.

    남은 생선은 바로 앞에 적힌 수에서 이어 셈한다. 그래서 틀린 합계를 이어받은 뒤의 합계는 틀린 줄이 아니다.
    전날 장부는 맞다고 보고 읽는다. 전날 장부가 규칙에 어긋나거나 취소할 수 없는 줄을 취소하면 ValueError.
    """
    *before, last = [_read(x) for x in yesterday]
    got: Counter[str] = Counter()
    for kind, owner, n in before:
        if kind not in ("own", "proxy"):
            raise ValueError("전날 장부에는 받은 줄과 마지막 남은 생선만 적습니다")
        got[owner] += n
    if last[0] != "left" or any(n > SHARE for n in got.values()):
        raise ValueError("전날 장부가 규칙에 맞지 않습니다")

    left, bad = last[2], []
    taken = {"own": Counter(), "proxy": Counter(), "late": Counter()}
    rows = [_read(x) for x in today]
    cancelled: set[int] = set()
    for i, (kind, who, n) in enumerate(rows, 1):
        if kind == "left":
            if n != left:
                bad.append((i, YESTERDAY if i == 1 else SUM))
            left = n
        elif kind == "put":
            left += n
        elif kind == "cancel":
            if not 1 <= n < i or n in cancelled or rows[n - 1][0] in ("left", "cancel"):
                raise ValueError(f"{i}번 줄이 취소할 수 없는 줄을 취소합니다")
            cancelled.add(n)
            old, owner, count = rows[n - 1]
            if old == "put":
                left -= count
            else:
                left += count
                taken[old][owner] -= count
        else:
            left -= n
            taken[kind][who] += n
            if kind == "late":
                if taken["late"][who] > SHARE - got[who]:
                    bad.append((i, YESTERDAY))
            elif taken["own"][who] + taken["proxy"][who] > SHARE:
                bad.append((i, PROXY if taken["proxy"][who] else LIMIT))
    return bad
