"""멈춤 가르기 (0원, AI 안 부름): 터미널이 프로그램을 붙잡는지 본다.

P9 준비 ④ 시험 호출에서 호출 하나는 2~5초인데 82번에 약 3시간이 걸렸다. 이 프로그램은 AI 대신
`--every`초 쉬기(호출 흉내)와 한 줄 출력을 `--n`번 되풀이하며, 매번
  - 쉬기가 실제로 몇 초 걸렸는지 (PC·Windows가 프로그램을 재우면 늘어난다)
  - 한 줄 출력이 몇 초 걸렸는지 (터미널이 화면을 안 그려 출력이 막히면 늘어난다)
를 잰다. 같은 시험을 앱 터미널 탭·일반 PowerShell 창에서 돌려 견준다.

실행:
  uv run python scripts/stall_probe.py --label app-tab
  uv run python scripts/stall_probe.py --label powershell
  uv run python scripts/stall_probe.py --label app-tab-file --to-file runs/stall_probe_lines.txt   # 출력을 화면 대신 파일로
결과: 끝에 요약 한 줄 + runs/stall_probe_<label>_<시각>.json (git 제외)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

SLOW_S = 1.0  # 예정보다 이만큼 넘게 늦으면 "멈춤"으로 센다


def probe(n: int, every: float, out, clock=time.perf_counter, sleep=time.sleep) -> list[dict]:
    rows = []
    for i in range(1, n + 1):
        t0 = clock()
        sleep(every)
        t1 = clock()
        out.write(f"{time.strftime('%H:%M:%S')} {i:3d}/{n} 쉬기 {t1 - t0:5.2f}s\n")
        out.flush()
        t2 = clock()
        rows.append({"i": i, "wall": time.time(), "sleep_s": round(t1 - t0, 3), "print_s": round(t2 - t1, 3)})
    return rows


def summarize(rows: list[dict], every: float) -> dict:
    sleep_extra = [r["sleep_s"] - every for r in rows]
    prints = [r["print_s"] for r in rows]
    return {
        "n": len(rows),
        "total_s": round(sum(r["sleep_s"] + r["print_s"] for r in rows), 1),
        "expected_s": round(len(rows) * every, 1),
        "slow_sleeps": sum(x > SLOW_S for x in sleep_extra),
        "max_sleep_extra_s": round(max(sleep_extra), 2),
        "slow_prints": sum(p > SLOW_S for p in prints),
        "max_print_s": round(max(prints), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="터미널 멈춤 가르기 (0원)")
    parser.add_argument("--label", required=True, help="어디서 돌렸는지 (예: app-tab, powershell)")
    parser.add_argument("--n", type=int, default=80)
    parser.add_argument("--every", type=float, default=2.0, help="한 번 쉬는 초 (호출 흉내)")
    parser.add_argument("--to-file", type=Path, help="줄을 화면 대신 이 파일에 쓴다")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)

    print(f"[{args.label}] {args.n}번 × {args.every}초 = 약 {args.n * args.every:.0f}초 예정", flush=True)
    if args.to_file:
        args.to_file.parent.mkdir(parents=True, exist_ok=True)
        with args.to_file.open("w", encoding="utf-8") as f:
            rows = probe(args.n, args.every, f)
    else:
        rows = probe(args.n, args.every, sys.stdout)
    summary = summarize(rows, args.every)
    print(
        f"[{args.label}] 전체 {summary['total_s']}초 (예정 {summary['expected_s']}초) · "
        f"늦은 쉬기 {summary['slow_sleeps']}번(최대 +{summary['max_sleep_extra_s']}초) · "
        f"늦은 출력 {summary['slow_prints']}번(최대 {summary['max_print_s']}초)",
        flush=True,
    )
    args.runs_dir.mkdir(exist_ok=True)
    path = args.runs_dir / f"stall_probe_{args.label}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"label": args.label, "every": args.every, "summary": summary, "rows": rows},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
