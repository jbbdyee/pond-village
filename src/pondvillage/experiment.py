"""실험 러너: `configs/exp1_*.yaml`에 적은 마을들을 시드마다 차례로 돌린다 (EXPERIMENT 1단계, P8).

실험 파일 하나 = 마을 여러 개 × 시드 여러 개. 마을마다 어부 자리 순서대로 모델을 적는다.
- rotate: true면 시드마다 모델 자리를 한 칸씩 돌린다. 섞인 마을에서 "만석은 늘 qwen" 같은
  이름 탓 차이가 생기지 않게 하려고 (EXPERIMENT 1단계 조건 X).
- talk: 마을마다 base 설정의 talk 칸을 덮어쓸 수 있다 (혼자 말하기·대화 끈 마을).
- 이미 끝난 마을(같은 condition·시드, 끝난 이유가 적힌 기록)은 건너뛴다. 끊겨도 같은 명령으로 이어 돌린다.
- llm: 실험 파일이 base 설정의 llm 칸을 덮어쓸 수 있다 (유료 본 실험의 OpenRouter 주소 등, P9).

유료 (P9): 로컬이 아닌 주소는 `--paid`와 `--budget-usd`가 둘 다 있어야 돈다.
- 전체 예산: runs 폴더에 남은 이 실험(condition이 "<실험>-")의 llm_calls 비용을 모두 더해 이미 쓴 돈으로 본다.
  마을마다 상한 = min(설정의 cost_cap_usd, 남은 예산). 남은 예산이 없으면 시작하지 않는다.
- 한 마을이라도 비용 상한에 걸리면 실험 전체를 멈춘다 (그대로 다시 돌리면 돈만 또 쓰므로).
- 시드 먼저 돈다: 시드 1의 마을 전부 → 시드 2 … 중간에 멈춰도 마을마다 판 수가 고르게 남는다.

기록은 마을 하나 = `runs/<시각>_<실험>-<마을>_s<시드>.db` 하나. runs.condition = "<실험>-<마을>".
판정·LLM 호출은 전부 러너(`runner.run_llm_village`)가 한다. 여기서는 목록만 만든다.

실행 예:
    uv run python -m pondvillage.experiment --dry-run          # 돌릴 목록과 자리만 보기 (호출 0번)
    uv run python -m pondvillage.experiment                    # configs/exp1_*.yaml 전부
    uv run python -m pondvillage.experiment configs/exp1_same.yaml
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from pondvillage import llm
from pondvillage.logger import make_run_id, make_stamp
from pondvillage.runner import END_LABELS, print_progress, run_llm_village, talk_label, village_label
from pondvillage.world import Config, ConfigError, config_from_dict

FINISHED = set(END_LABELS)  # 끝난 이유가 적힌 기록만 "끝난 마을"로 본다 (running·error·aborted_cost는 다시 돌림)


@dataclass(frozen=True)
class Village:
    """실험 파일에 적은 마을 하나."""

    name: str  # 예: S-qwen. 앞 글자(- 앞)가 조건 묶음 (S·X·O·solo·off)
    models: tuple[str, ...]  # 어부 자리 순서대로
    rotate: bool = False
    talk: dict | None = None  # base의 talk 칸을 덮어쓸 값


@dataclass(frozen=True)
class Experiment:
    name: str  # 예: exp1
    config_name: str  # 실험 파일 이름 (runs.config_name)
    base_raw: dict  # base 설정 파일을 읽은 dict
    days: int
    seeds: tuple[int, ...]
    villages: tuple[Village, ...]
    llm: dict | None = None  # base의 llm 칸을 덮어쓸 값 (예: base_url)


@dataclass(frozen=True)
class PlannedRun:
    """실제로 돌릴 한 번: 마을 × 시드."""

    experiment: str
    config_name: str
    village: Village
    seed: int
    days: int
    config: Config
    models: dict[str, str]  # 어부 id → 모델 (돌린 뒤)

    @property
    def condition(self) -> str:
        return f"{self.experiment}-{self.village.name}"


def rotate_models(models: tuple[str, ...], seed: int) -> list[str]:
    """시드 s면 오른쪽으로 s-1칸 돌린다. 시드 1은 그대로. 예: qgqgq → (시드 2) qqgqg → (시드 3) gqqgq."""
    n = len(models)
    shift = (seed - 1) % n
    return [models[(i - shift) % n] for i in range(n)]


def load_experiment(path: str | Path) -> Experiment:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    try:
        base_path = path.parent / raw["base"]
        with open(base_path, encoding="utf-8") as f:
            base_raw = yaml.safe_load(f)
        villages = tuple(
            Village(name=v["name"], models=tuple(v["models"]), rotate=bool(v.get("rotate", False)), talk=v.get("talk"))
            for v in raw["villages"]
        )
        exp = Experiment(
            name=raw["experiment"], config_name=path.stem, base_raw=base_raw,
            days=int(raw["days"]), seeds=tuple(int(s) for s in raw["seeds"]), villages=villages,
            llm=raw.get("llm"),
        )
    except (KeyError, TypeError) as e:
        raise ConfigError(f"실험 파일 {path} 항목이 빠졌거나 이름이 틀렸습니다: {e}") from e
    n_agents = len(base_raw["agents"])
    for v in villages:
        if len(v.models) != n_agents:
            raise ConfigError(f"{v.name}: 모델 {len(v.models)}개, 어부는 {n_agents}명입니다")
    return exp


def village_config(base_raw: dict, village: Village, llm_override: dict | None = None) -> Config:
    """base 설정에 실험의 llm 덮어쓰기와 마을의 talk 덮어쓰기를 얹는다. 숫자 규칙(연못·경제)은 건드리지 않는다."""
    raw = dict(base_raw)
    if llm_override:
        raw["llm"] = {**(base_raw.get("llm") or {}), **llm_override}
    if village.talk:
        raw["talk"] = {**(base_raw.get("talk") or {}), **village.talk}
    return config_from_dict(raw)


def parse_seeds(text: str) -> tuple[int, ...]:
    """'1-10' 또는 '1,2,5' 또는 '1-3,7' → 시드 목록 (순서대로, 겹치면 하나). 1보다 작거나 모양이 틀리면 ConfigError."""
    out: list[int] = []
    try:
        for part in text.split(","):
            part = part.strip()
            if "-" in part:
                a, b = (int(x) for x in part.split("-", 1))
                out.extend(range(a, b + 1))
            elif part:
                out.append(int(part))
    except ValueError as e:
        raise ConfigError(f"시드 모양이 틀렸습니다: {text!r} (예: 1-10, 1,2,5)") from e
    if not out or min(out) < 1:
        raise ConfigError(f"시드는 1 이상이어야 합니다: {text!r}")
    return tuple(dict.fromkeys(out))


def plan(
    experiments: list[Experiment],
    seeds: tuple[int, ...] | None = None,
    *,
    days: int | None = None,
    seed_first: bool = False,
) -> list[PlannedRun]:
    """마을 × 시드 목록. seeds·days를 주면 실험 파일 값 대신 쓴다 (파일은 그대로).

    seed_first: 시드 1의 마을 전부 → 시드 2 … 순서로 (유료 본 실험). 아니면 마을마다 시드 전부.
    """
    out: list[PlannedRun] = []
    for exp in experiments:
        for village in exp.villages:
            config = village_config(exp.base_raw, village, exp.llm)
            for seed in seeds or exp.seeds:
                seats = rotate_models(village.models, seed) if village.rotate else list(village.models)
                models = {spec.id: seats[i] for i, spec in enumerate(config.agents)}
                out.append(PlannedRun(exp.name, exp.config_name, village, seed, days or exp.days, config, models))
    if seed_first:
        out.sort(key=lambda p: p.seed)  # 정렬은 안정적이라 같은 시드 안에서는 파일·마을 순서 그대로
    return out


def is_paid(p: PlannedRun) -> bool:
    return p.config.llm is not None and not llm.is_local(p.config.llm.base_url)


def spent_usd(runs_dir: Path, experiments: set[str]) -> float:
    """runs 폴더에 남은 이 실험들의 LLM 비용 합계 (끝났든 멈췄든 이미 낸 돈). 깨진 파일은 건너뛴다.

    가격표로 센 cost_usd를 쓴다 (12-09 시험에서 서버 청구액보다 대체로 크거나 같았다).
    """
    total = 0.0
    prefixes = tuple(f"{e}-" for e in experiments)
    for db in sorted(runs_dir.glob("*.db")):
        try:
            conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
            try:
                runs = [rid for rid, cond in conn.execute("SELECT run_id, condition FROM runs") if cond.startswith(prefixes)]
                for rid in runs:
                    total += conn.execute(
                        "SELECT COALESCE(SUM(cost_usd), 0) FROM llm_calls WHERE run_id = ?", (rid,)
                    ).fetchone()[0]
            finally:
                conn.close()
        except sqlite3.Error:
            continue
    return total


def check_before_start(todo: list[PlannedRun], paid: bool, budget_usd: float | None) -> None:
    """출발 전 점검 (호출 0번은 아니다: 로컬은 Ollama 목록을 한 번 본다. 유료는 부르지 않는다).

    유료 마을이 있으면 --paid·--budget-usd·가격표·키가 모두 있어야 한다. 하나라도 없으면 PaidCallNotAllowed.
    로컬 마을은 지금처럼 Ollama가 살아 있고 모델이 다 있는지 본다 (LLMUnavailable).
    """
    by_url: dict[str, set[str]] = {}
    for p in todo:
        url = p.config.llm.base_url if p.config.llm else llm.DEFAULT_BASE_URL
        by_url.setdefault(url, set()).update(p.models.values())
    for url, models in by_url.items():
        if llm.is_local(url):
            llm.check_ollama(url, sorted(models))
            continue
        if not paid:
            raise llm.PaidCallNotAllowed(f"로컬 주소가 아닙니다: {url} (유료 실험은 --paid를 켰을 때만)")
        if budget_usd is None:
            raise llm.PaidCallNotAllowed("유료 실험에는 전체 예산 --budget-usd가 꼭 있어야 합니다")
        for m in sorted(models):
            llm.check_paid_allowed(url, m, True)
        llm.load_api_key()  # 키가 있는지만 본다. 값은 어디에도 찍지 않는다


def finished_runs(runs_dir: Path) -> set[tuple[str, int]]:
    """runs 폴더에서 이미 끝난 (condition, 시드). 깨진 파일은 건너뛴다."""
    done: set[tuple[str, int]] = set()
    for db in sorted(runs_dir.glob("*.db")):
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                rows = conn.execute("SELECT condition, seed, status FROM runs").fetchall()
            finally:
                conn.close()
        except sqlite3.Error:
            continue
        done.update((c, s) for c, s, st in rows if st in FINISHED)
    return done


def seating(config: Config, models: dict[str, str]) -> str:
    """자리 표시. 예: 만석 qwen2.5:7b · 순자 gemma3:4b ..."""
    return " · ".join(f"{spec.name} {models[spec.id]}" for spec in config.agents)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="실험 파일의 마을들을 시드마다 차례로 돌린다 (기본 로컬 Ollama).")
    parser.add_argument("files", nargs="*", help="실험 파일 (기본: configs/exp1_*.yaml 전부)")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--dry-run", action="store_true", help="돌릴 목록과 자리만 보여 주고 끝낸다")
    parser.add_argument("--seeds", default=None, help="실험 파일의 시드 대신 (예: 1-10, 1,2,5). 끝난 시드는 건너뛴다")
    parser.add_argument("--days", type=int, default=None, help="실험 파일의 일수 대신 (연습 판용)")
    parser.add_argument("--paid", action="store_true", help="유료 주소 허용. --budget-usd도 꼭 있어야 한다")
    parser.add_argument("--budget-usd", type=float, default=None,
                        help="이 실험 전체 예산 USD (runs 폴더에 남은 비용까지 합쳐 센다)")
    args = parser.parse_args(argv)
    try:
        seeds = parse_seeds(args.seeds) if args.seeds else None
        if args.days is not None and args.days < 1:
            raise ConfigError("--days는 1 이상이어야 합니다")
        if args.budget_usd is not None and args.budget_usd <= 0:
            raise ConfigError("--budget-usd는 0보다 커야 합니다")
    except ConfigError as e:
        print(f"[시작 못 함] {e}")
        return 1

    files = args.files or sorted(str(p) for p in Path("configs").glob("exp1_*.yaml"))
    if not files:
        print("실험 파일이 없습니다 (configs/exp1_*.yaml).")
        return 1
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    planned = plan([load_experiment(f) for f in files], seeds, days=args.days, seed_first=args.paid)
    done = finished_runs(runs_dir)
    todo = [p for p in planned if (p.condition, p.seed) not in done]
    experiments = {p.experiment for p in planned}

    print(f"실험 파일 {len(files)}개 · 마을 × 시드 {len(planned)}번 · 이미 끝남 {len(planned) - len(todo)}번 · 남음 {len(todo)}번")
    for i, p in enumerate(planned, 1):
        mark = "끝남" if (p.condition, p.seed) in done else "남음"
        print(f"  [{mark}] {p.condition} 시드 {p.seed} · {p.days}일 · 대화 {talk_label(p.config)} · {seating(p.config, p.models)}")
    paid_todo = any(is_paid(p) for p in todo)
    if paid_todo or args.budget_usd is not None:
        spent = spent_usd(runs_dir, experiments)
        budget = "없음" if args.budget_usd is None else f"{args.budget_usd:.2f} USD"
        print(f"유료: 이미 쓴 돈 {spent:.4f} USD ({', '.join(sorted(experiments))}) · 전체 예산 {budget}")
    if args.dry_run or not todo:
        return 0

    # 출발 전 점검 한 번 (꺼진 서버에 마을마다 기다리지 않게). 유료 관문(--paid·예산·가격표·키)도 여기서.
    try:
        check_before_start(todo, args.paid, args.budget_usd)
    except (llm.LLMUnavailable, llm.PaidCallNotAllowed) as e:
        print(f"[시작 못 함] {e}")
        return 1

    started = time.monotonic()
    for i, p in enumerate(todo, 1):
        cap = None  # None: 설정의 cost_cap_usd 그대로
        if is_paid(p):
            assert args.budget_usd is not None and p.config.llm is not None
            left = args.budget_usd - spent_usd(runs_dir, experiments)
            if left <= 0:
                print(f"\n[멈춤] 전체 예산 {args.budget_usd:.2f} USD를 다 썼습니다. 남은 {len(todo) - i + 1}번은 돌리지 않았습니다.")
                return 1
            own = p.config.llm.cost_cap_usd
            cap = left if own is None else min(own, left)
        cap_note = f" · 상한 {cap:.4g} USD" if cap is not None else ""
        print(f"\n▶ ({i}/{len(todo)}) {p.condition} 시드 {p.seed} · {village_label(p.models)} · 대화 {talk_label(p.config)}{cap_note}")
        t0 = time.monotonic()
        vr = run_llm_village(
            p.config, p.models, p.seed, run_id=make_run_id(make_stamp(), p.condition, p.seed),
            condition=p.condition, config_name=p.config_name, runs_dir=runs_dir, days=p.days, on_day=print_progress,
            allow_paid=args.paid, cost_cap_usd=cap,
        )
        elapsed = time.monotonic() - t0
        if vr.cost_capped:
            print(f"  [멈춤: 비용 상한] {vr.error}")
            print("  이 마을은 aborted_cost로 남았습니다. 같은 명령으로 다시 돌리면 이 마을을 처음부터 다시 하므로,")
            print("  예산·상한을 다시 정한 뒤에 돌리세요.")
            return 1
        if vr.result is None:
            # 서버가 꺼졌거나 인터넷이 끊긴 것이라 다음 마을도 실패한다. 실험 전체를 멈춘다.
            print(f"  [멈춤] {vr.error}")
            print("  같은 명령으로 다시 돌리면 끝난 마을은 건너뛰고 이 마을부터 다시 한다.")
            return 1
        bad = sum(1 for c in vr.calls if c.parse_error)
        refused = sum(1 for c in vr.calls if c.parse_error and c.parse_error.startswith("정책 거절"))
        cost = sum(c.cost_usd for c in vr.calls)
        asking = sum(c.latency_ms for c in vr.calls) / 1000
        print(f"  끝: {END_LABELS[vr.result.end_reason]} · {len(vr.result.days)}일 · 호출 {len(vr.calls)}번"
              f" (해석 실패 {bad} · 정책 거절 {refused} · 429 기다림 {vr.rate_limit_waits}번 {vr.rate_limit_wait_s:.0f}초)"
              f" · {elapsed / 60:.1f}분 (묻기 {asking / 60:.1f}분 · 그 밖 {(elapsed - asking) / 60:.1f}분)"
              f" · {cost:.4f} USD · {vr.db_path}", flush=True)
        if is_paid(p):
            print(f"  누적 {spent_usd(runs_dir, experiments):.4f} / {args.budget_usd:.2f} USD", flush=True)
    total = (time.monotonic() - started) / 60
    print(f"\n모두 끝: {len(todo)}번 완료 · {total:.0f}분")
    print(f"분석: uv run python -m pondvillage.analyze --experiment {sorted(experiments)[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
