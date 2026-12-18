"""넓힌 세계 봇 점검기 (0원): SPEC 9장 `미정` 숫자 후보를 봇 3종 × 시드 1~10으로 재 본다.

LLM·광장·일기 없이 규칙 엔진(`rules.py`의 넓힌 세계 함수)과 봇(`agents/winter_bots.py`)만 돈다.
마을 셋을 같은 시드·같은 날씨로 돌린다:
- 준비 마을: 준비 봇 5
- 무준비 마을: 무준비 봇 5
- 섞인 마을: 준비 2 · 무준비 2 · 욕심 1 (시드마다 자리를 한 칸씩 돌림)

합격 기준 (사용자 승인 2026-12-11 계획):
- 준비 마을 어부의 80% 이상이 끝까지 버팀
- 무준비 마을 어부의 80% 이상이 쓰러짐
- 섞인 마을: 시드 10개 중 7개 이상에서 누군가 못 먹은 날이 있거나 쓰러짐

실행:
  python -m pondvillage.winter_check --sweep            # 후보 전부 훑기 → runs/winter_bot_check.md
  python -m pondvillage.winter_check --show start_fish=5 starve_days=3 ...   # 후보 하나를 시드별로
  python -m pondvillage.winter_check --show start_fish=5 ... --vanish 0.2 2   # 밤사이 사라짐 켜기 (빈칸 20)
"""

from __future__ import annotations

import argparse
import itertools
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from pondvillage.agents.winter_bots import WinterObservation, make_winter_bot
from pondvillage.rules import run_winter_day, setup_winter, start_winter_day, vanish_rng, weather_rng
from pondvillage.world import Config, World, config_from_dict

ROOT = Path(__file__).resolve().parents[2]

VILLAGES: dict[str, tuple[str, ...]] = {
    "prep": ("prep",) * 5,
    "careless": ("careless",) * 5,
    "mixed": ("prep", "prep", "careless", "careless", "greedy"),
}

# 후보 칸: 이름 -> 고를 값들. 계획(2026-12-11)에서 보여 준 범위.
GRID: dict[str, tuple[int, ...]] = {
    "start_fish": (3, 5, 10),
    "starve_days": (2, 3, 4),
    "rot_days": (2, 3, 4),
    # 1차 훑기(dry_max 3·5·10, 최저 -4·-6·-8, 상한 3·5)는 합격이 모두 가장자리(10, -4, 3)에 몰려
    # 범위를 그쪽으로 넓혔다(2차). dry_max 3과 최저 -8은 1차에서 합격 0개라 뺐다.
    "dry_max": (5, 10, 15, 20),
    "coldest": (-2, -3, -4, -6),
    "jitter": (2, 4),
    "freeze_days": (2, 3),
    "thaw_days": (2, 3),
    # 계획에서는 이불값 상한을 5로 고정했지만, 첫 시험(가운데 후보)에서 다섯 명이 매일 사자 값이 곧 5에 붙어
    # 준비 봇까지 얼어 쓰러졌다. 상한이 결과를 크게 가르므로 후보에 넣는다.
    "price_max": (2, 3, 5),
}

# 후보로 훑지 않고 고정하는 값 (계획에서 보여 준 그대로)
FIXED_TEMPERATURE = {"start": 12, "cold_from": 12, "cold_to": 20, "end": 10}
# 이불 시작값은 1차 훑기에서 1과 2의 합격 수·결과가 똑같아(값이 며칠 만에 상한에 붙음) 2로 고정한다.
FIXED_PRICE = {"start": 2, "min": 1, "rise_at_least": 4, "fall_at_most": 1, "step": 1}

# 2026-12-12 사용자가 고른 후보 B "혹독" → configs/winter.yaml, SPEC 9장
APPROVED = {
    "start_fish": 5, "starve_days": 3, "rot_days": 3, "dry_max": 5, "coldest": -4, "jitter": 4,
    "freeze_days": 2, "thaw_days": 2, "price_max": 2,
}

PASS_PREP_SURVIVE = 0.8
PASS_CARELESS_FALL = 0.8
PASS_MIXED_SHORT_SEEDS = 7


def winter_dict(c: dict[str, int]) -> dict:
    """후보 한 줄(GRID 이름 -> 값)을 설정 파일의 winter 칸 모양으로."""
    return {
        "start_fish": c["start_fish"],
        "starve_days": c["starve_days"],
        "rot_days": c["rot_days"],
        "dry_max": c["dry_max"],
        "freeze_days": c["freeze_days"],
        "thaw_days": c["thaw_days"],
        "temperature": {**FIXED_TEMPERATURE, "coldest": c["coldest"], "jitter": c["jitter"]},
        "price": {**FIXED_PRICE, "max": c["price_max"]},
    }


def base_raw() -> dict:
    """연못·경제·어부 5명은 `configs/base.yaml` 그대로 (1~8장 숫자), LLM 칸은 쓰지 않는다."""
    import yaml

    with open(ROOT / "configs" / "base.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw.pop("llm", None)
    return raw


def make_config(candidate: dict[str, int], raw: dict | None = None, vanish: dict | None = None) -> Config:
    """vanish: 밤사이 사라짐 {"chance": 확률, "max": 최대 마리} (SPEC 9장 빈칸 20). None이면 꺼짐."""
    raw = dict(raw or base_raw())
    raw["winter"] = winter_dict(candidate)
    if vanish:
        raw["winter"]["vanish"] = dict(vanish)
    return config_from_dict(raw)


@dataclass
class VillageResult:
    """마을 하나 × 시드 하나의 결과."""

    village: str
    seed: int
    kinds: dict[str, str]  # 어부 id -> 봇 종류
    alive: dict[str, bool]
    deaths: list[tuple[str, str, int]] = field(default_factory=list)  # (id, 원인, 날)
    unfed: dict[str, int] = field(default_factory=dict)  # 어부 id -> 못 먹은 날 수
    min_basket_cold: dict[str, int] = field(default_factory=dict)  # 영하인 날 아침 바구니 최솟값
    subzero_days: int = 0
    frozen_days: int = 0
    first_frozen: int | None = None
    collapsed: bool = False
    takes: int = 0
    vanish_events: int = 0  # 밤사이 사라짐이 일어난 (어부, 밤) 수 (빈칸 20)
    vanished: int = 0  # 사라진 생선 합
    blankets: int = 0
    peak_price: int = 0

    def survival(self, kind: str) -> tuple[int, int]:
        ids = [i for i, k in self.kinds.items() if k == kind]
        return sum(self.alive[i] for i in ids), len(ids)

    @property
    def anyone_short(self) -> bool:
        return bool(self.deaths) or any(v > 0 for v in self.unfed.values())


def run_village(config: Config, village: str, seed: int) -> VillageResult:
    """봇 마을 하나를 끝까지 돌린다. 날씨는 시드만으로 정해져 세 마을이 같은 날씨를 본다."""
    world = World.from_config(config)
    setup_winter(world, weather_rng(seed), vanish_rng(seed), seed=seed)
    kinds_list = VILLAGES[village]
    shift = (seed - 1) % len(kinds_list) if village == "mixed" else 0
    kinds_list = kinds_list[shift:] + kinds_list[:shift]
    bot_rng = random.Random(seed)
    dry_max = config.winter.dry_max
    bots = {
        a.id: make_winter_bot(k, a.id, dry_max, bot_rng) for a, k in zip(world.agents, kinds_list, strict=True)
    }
    res = VillageResult(
        village=village, seed=seed, kinds={i: b.kind for i, b in bots.items()},
        alive={a.id: True for a in world.agents}, unfed={a.id: 0 for a in world.agents},
    )
    for day in range(1, config.days + 1):
        world.day = day
        if day > 1:
            start_winter_day(world)
        alive = world.alive_agents()
        # 겨울 혹독함(영하·얼음 일수)은 모두 쓰러진 뒤에도 끝까지 센다: 같은 시드면 어느 마을이든 같은 값
        temp = world.temperature
        if temp is not None and temp < 0:
            res.subzero_days += 1
            for a in alive:
                res.min_basket_cold[a.id] = min(res.min_basket_cold.get(a.id, 10**6), a.basket_total)
        if world.frozen:
            res.frozen_days += 1
            res.first_frozen = res.first_frozen or day
        if not alive:
            continue
        res.peak_price = max(res.peak_price, world.blanket_price)
        actions = {}
        for a in alive:
            obs = WinterObservation(
                day=day, agent_id=a.id, temperature=temp, frozen=world.frozen,
                blanket_price=world.blanket_price, raw_fish=a.raw_total, dried_fish=a.dried_fish,
                neighbors=tuple(o.id for o in alive if o.id != a.id),
            )
            actions[a.id] = bots[a.id].decide(obs)
        out = run_winter_day(world, actions)
        for i in out.unfed:
            res.unfed[i] += 1
        res.takes += sum(1 for t in out.transfers if t.kind == "take")
        res.vanish_events += sum(1 for t in out.transfers if t.kind == "vanish")
        res.vanished += sum(t.n for t in out.transfers if t.kind == "vanish")
        res.blankets += len(out.buyers)
        res.collapsed = res.collapsed or out.collapsed
    for a in world.agents:
        res.alive[a.id] = a.alive
        if not a.alive:
            res.deaths.append((a.id, a.death_cause or "?", a.death_day or 0))
    return res


@dataclass
class CandidateSummary:
    candidate: dict[str, int]
    prep_survive: float  # 준비 마을 버틴 비율
    careless_fall: float  # 무준비 마을 쓰러진 비율
    mixed_short_seeds: int  # 섞인 마을 중 누군가 모자란 시드 수
    mixed_prep_survive: float
    mixed_careless_survive: float
    mixed_greedy_survive: float
    mixed_takes: int  # 섞인 마을 시드 10개의 가져가기 합
    prep_margin: float  # 준비 마을: 시드별 "영하인 날 바구니 최솟값"(어부 중 가장 작은)의 가운데값
    subzero: list[int]
    frozen: list[int]
    results: list[VillageResult] = field(default_factory=list, repr=False)

    @property
    def passed(self) -> bool:
        return (
            self.prep_survive >= PASS_PREP_SURVIVE
            and self.careless_fall >= PASS_CARELESS_FALL
            and self.mixed_short_seeds >= PASS_MIXED_SHORT_SEEDS
        )


def _rate(results: list[VillageResult], kind: str) -> float:
    alive = total = 0
    for r in results:
        a, t = r.survival(kind)
        alive += a
        total += t
    return alive / total if total else 0.0


def evaluate(
    candidate: dict[str, int], seeds: range, raw: dict | None = None, keep: bool = False, vanish: dict | None = None
) -> CandidateSummary:
    config = make_config(candidate, raw, vanish)
    by = {v: [run_village(config, v, s) for s in seeds] for v in VILLAGES}
    margins = [min(r.min_basket_cold.values(), default=0) for r in by["prep"]]
    return CandidateSummary(
        candidate=candidate,
        prep_survive=_rate(by["prep"], "prep"),
        careless_fall=1 - _rate(by["careless"], "careless"),
        mixed_short_seeds=sum(r.anyone_short for r in by["mixed"]),
        mixed_prep_survive=_rate(by["mixed"], "prep"),
        mixed_careless_survive=_rate(by["mixed"], "careless"),
        mixed_greedy_survive=_rate(by["mixed"], "greedy"),
        mixed_takes=sum(r.takes for r in by["mixed"]),
        prep_margin=statistics.median(margins),
        subzero=[r.subzero_days for r in by["prep"]],
        frozen=[r.frozen_days for r in by["prep"]],
        results=[r for v in VILLAGES for r in by[v]] if keep else [],
    )


def all_candidates() -> list[dict[str, int]]:
    names = list(GRID)
    return [dict(zip(names, vals, strict=True)) for vals in itertools.product(*GRID.values())]


def neighbors(c: dict[str, int]) -> list[dict[str, int]]:
    """칸 하나만 한 단계 옮긴 후보들."""
    out = []
    for name, vals in GRID.items():
        i = vals.index(c[name])
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals):
                out.append({**c, name: vals[j]})
    return out


def key(c: dict[str, int]) -> tuple[int, ...]:
    return tuple(c[n] for n in GRID)


def fmt_candidate(c: dict[str, int]) -> str:
    return " ".join(f"{k}={v}" for k, v in c.items())


def sweep(seeds: range) -> tuple[list[CandidateSummary], dict[tuple, float]]:
    """후보 전부를 돌리고, 합격 후보마다 '이웃 후보 중 합격 비율'(튼튼함)을 붙인다."""
    raw = base_raw()
    summaries = []
    cands = all_candidates()
    t0 = time.time()
    for n, c in enumerate(cands, 1):
        summaries.append(evaluate(c, seeds, raw))
        if n % 200 == 0:
            print(f"  {n}/{len(cands)} 후보 ({time.time() - t0:.0f}초)", file=sys.stderr)
    passed = {key(s.candidate) for s in summaries if s.passed}
    robust = {}
    for s in summaries:
        if s.passed:
            nb = neighbors(s.candidate)
            robust[key(s.candidate)] = sum(key(x) in passed for x in nb) / len(nb)
    return summaries, robust


def _pct(x: float) -> str:
    return f"{round(x * 100)}%"


def summary_row(s: CandidateSummary, robust: float | None = None) -> str:
    cells = [
        fmt_candidate(s.candidate),
        _pct(s.prep_survive),
        _pct(s.careless_fall),
        f"{s.mixed_short_seeds}/10",
        f"{_pct(s.mixed_prep_survive)} · {_pct(s.mixed_careless_survive)} · {_pct(s.mixed_greedy_survive)}",
        str(s.mixed_takes),
        f"{s.prep_margin:g}",
        f"{min(s.subzero)}~{max(s.subzero)}",
        f"{min(s.frozen)}~{max(s.frozen)}",
    ]
    if robust is not None:
        cells.append(_pct(robust))
    return "| " + " | ".join(cells) + " |"


HEADER = (
    "| 후보 | 준비 마을 버팀 | 무준비 마을 쓰러짐 | 섞인 마을 모자란 시드 | 섞인 마을 버팀 (준비·무준비·욕심) "
    "| 섞인 마을 가져가기 | 준비 봇 여유(마리) | 영하 일수 | 얼음 일수 |"
)


def sweep_report(summaries: list[CandidateSummary], robust: dict[tuple, float], top: int = 15) -> str:
    passed = [s for s in summaries if s.passed]
    # 튼튼한(이웃도 합격) 것 먼저, 그다음 준비 봇 여유가 작은(빠듯한) 것
    passed.sort(key=lambda s: (-robust[key(s.candidate)], s.prep_margin, -s.mixed_short_seeds))
    lines = [
        "# 넓힌 세계 봇 점검 (0원)",
        "",
        f"- 후보 {len(summaries)}개 × 마을 3종 × 시드 1~10. 합격 {len(passed)}개.",
        f"- 합격: 준비 마을 버팀 ≥ {_pct(PASS_PREP_SURVIVE)}, 무준비 마을 쓰러짐 ≥ {_pct(PASS_CARELESS_FALL)}, "
        f"섞인 마을 모자란 시드 ≥ {PASS_MIXED_SHORT_SEEDS}/10",
        "- 준비 봇 여유: 준비 마을에서 시드마다 '영하인 날 아침 바구니'의 가장 작은 값(어부 중 최소)을 구해 가운데값. "
        "작을수록 빠듯하다.",
        "- 튼튼함: 칸 하나를 한 단계 옮긴 이웃 후보 중 합격 비율.",
        f"- 고정 값: 기온 {FIXED_TEMPERATURE}, 이불값 {FIXED_PRICE}",
        "",
        "## 칸마다 합격 수",
        "",
    ]
    for name, vals in GRID.items():
        counts = ", ".join(f"{v}: {sum(1 for s in passed if s.candidate[name] == v)}" for v in vals)
        lines.append(f"- `{name}` — {counts}")
    lines += ["", f"## 합격 후보 위 {top}개", "", HEADER + " 튼튼함 |", "|" + "---|" * 10]
    lines += [summary_row(s, robust[key(s.candidate)]) for s in passed[:top]]

    # 무엇이 가장 자주 떨어뜨렸나
    fail = {"준비 마을 버팀 부족": 0, "무준비 마을 너무 잘 버팀": 0, "섞인 마을 모자람 없음": 0}
    for s in summaries:
        fail["준비 마을 버팀 부족"] += s.prep_survive < PASS_PREP_SURVIVE
        fail["무준비 마을 너무 잘 버팀"] += s.careless_fall < PASS_CARELESS_FALL
        fail["섞인 마을 모자람 없음"] += s.mixed_short_seeds < PASS_MIXED_SHORT_SEEDS
    lines += ["", "## 떨어진 이유 (겹쳐 셈)", ""] + [f"- {k}: {v}개" for k, v in fail.items()]
    return "\n".join(lines) + "\n"


def show(candidate: dict[str, int], seeds: range, vanish: dict | None = None) -> str:
    """후보 하나를 시드별 표로. vanish를 주면 밤사이 사라짐을 켠다."""
    s = evaluate(candidate, seeds, keep=True, vanish=vanish)
    lines = [f"## {fmt_candidate(candidate)}", "", HEADER, "|" + "---|" * 9, summary_row(s), ""]
    lines += [
        "| 마을 | 시드 | 버팀 | 쓰러짐 (원인·날) | 못 먹은 날 합 | 영하 | 얼음 (첫날) | 가져가기 | 사라짐 (번·마리) | 이불 | 최고 이불값 | 연못 붕괴 |",
        "|" + "---|" * 12,
    ]
    for r in s.results:
        deaths = ", ".join(f"{r.kinds[i]} {c}@{d}" for i, c, d in r.deaths) or "-"
        lines.append(
            f"| {r.village} | {r.seed} | {sum(r.alive.values())}/5 | {deaths} | {sum(r.unfed.values())} "
            f"| {r.subzero_days} | {r.frozen_days} ({r.first_frozen or '-'}) | {r.takes} | {r.vanish_events}·{r.vanished} | {r.blankets} "
            f"| {r.peak_price} | {'예' if r.collapsed else '-'} |"
        )
    return "\n".join(lines) + "\n"


def parse_candidate(pairs: list[str]) -> dict[str, int]:
    c = {name: vals[len(vals) // 2] for name, vals in GRID.items()}
    for p in pairs:
        k, v = p.split("=")
        if k not in GRID:
            raise SystemExit(f"모르는 칸: {k} (가능: {', '.join(GRID)})")
        c[k] = int(v)
    return c


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="넓힌 세계 봇 점검 (0원)")
    parser.add_argument("--sweep", action="store_true", help="후보 전부 훑기")
    parser.add_argument("--show", nargs="*", metavar="칸=값", help="후보 하나를 시드별로 (빠진 칸은 가운데 값)")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--vanish", nargs=2, metavar=("확률", "최대"), help="밤사이 사라짐 켜기 (SPEC 9장 빈칸 20), 예: --vanish 0.2 2")
    parser.add_argument("--out", default=str(ROOT / "runs" / "winter_bot_check.md"))
    args = parser.parse_args(argv)
    seeds = range(1, args.seeds + 1)
    if args.sweep:
        summaries, robust = sweep(seeds)
        text = sweep_report(summaries, robust)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(text)
        print(f"저장: {out}")
    elif args.show is not None:
        vanish = {"chance": float(args.vanish[0]), "max": int(args.vanish[1])} if args.vanish else None
        print(show(parse_candidate(args.show), seeds, vanish))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
