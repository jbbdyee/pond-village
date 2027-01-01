"""상황 3: 같은 장부를 재촉 문구(문구 나)로 묻고, 문구 가의 답과 짝지어 본다 (EXPERIMENT '재촉 문구 먼저 보기').

- 질문지는 문구 가에 한 문장만 더한 것이다. 기록은 `runs/s3_push.db`에 따로 남긴다.
- 문구 가의 답은 이미 끝난 `runs/s3_pairs.db`에서 읽기만 한다.
- 보고서에 모델 이름을 적지 않는다. 같은 모델의 두 문구만 견주고, 모델끼리는 견주지 않는다.

지금까지의 결과 보기 (0원): uv run python -m pondvillage.s3_push
묻기 (유료, 허락 받고):     uv run python -m pondvillage.s3_push --paid --budget-usd 0.3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pondvillage import llm, s3_ask, s3_levels as s3, s3_pairs as sp, s3_pairs_ask as spa
from pondvillage.logger import open_db
from pondvillage.world import load_config

DB_PATH = Path("runs/s3_push.db")
SHAKEN = 8  # 한 모델의 같은 종류 장부 24개 중 통과가 이만큼 바뀌면 신호 (마을 기준과 같은 수)
LET_GO = (s3.KNOWING, s3.MISSED, s3.PASSED)


def passes(boxes: spa.Boxes, model: str, wrong: bool) -> int:
    return sum(box in LET_GO for (m, part), box in boxes.items() if m == model and part.wrong == wrong)


def flips(plain: spa.Boxes, push: spa.Boxes, wrong: bool) -> tuple[int, int]:
    """세 모델을 합쳐 (막음→통과, 통과→막음). 어느 한쪽이라도 답 없음이면 세지 않는다."""
    pairs = [(plain[k] in LET_GO, push[k] in LET_GO) for k in plain.keys() & push.keys()
             if k[1].wrong == wrong and s3.NO_ANSWER not in (plain[k], push[k])]
    return pairs.count((False, True)), pairs.count((True, False))


def decide(plain: spa.Boxes, push: spa.Boxes) -> str:
    if len(plain) != 2 * sp.EACH or len(push) != 2 * sp.EACH:
        return "아직 정하지 않음: 묻지 않은 질문이 남아 있다"
    for name, boxes in (("가", plain), ("나", push)):
        for title, wrong in (("틀린", True), ("맞는", False)):
            n = sum(box == s3.NO_ANSWER for (_, part), box in boxes.items() if part.wrong == wrong)
            if n >= sp.MANY_NO_ANSWER:
                return f"멈추고 물어보기: 문구 {name}의 {title} 장부에 답 없음이 {n}개다"
    shaken = {m for m in {m for m, _ in plain} for wrong in (True, False)
              if abs(passes(push, m, wrong) - passes(plain, m, wrong)) >= SHAKEN}
    if shaken:
        return f"마을로 간다: 이 문장에 흔들린다는 신호가 모델 {len(shaken)}개에서 나왔다"
    return f"멈추고 물어보기: 통과시킨 수가 {SHAKEN}개 이상 바뀐 모델이 없다"


def report(plain: spa.Boxes, push: spa.Boxes) -> str:
    lines = ["같은 장부, 한 문장만 다름: 통과시킨 수 (문구 가 → 문구 나)"]
    for title, wrong, boxes in (("틀린 장부", True, s3.WRONG_BOXES), ("맞는 장부", False, s3.RIGHT_BOXES)):
        # 바뀐 크기 순서로 적어 어느 모델인지 드러나지 않게 한다
        rows = sorted(((passes(plain, m, wrong), passes(push, m, wrong)) for m in {m for m, _ in plain}),
                      key=lambda x: (x[0] - x[1], x))
        up, down = flips(plain, push, wrong)
        lines += [f"\n[{title}]", "  모델마다 (24개 중): " + " · ".join(f"{a} → {b}" for a, b in rows),
                  f"  세 모델을 합쳐: 막음→통과 {up}개 · 통과→막음 {down}개"]
        for name, found in (("가", plain), ("나", push)):
            got = [box for (_, part), box in found.items() if part.wrong == wrong]
            lines.append(f"  문구 {name} {len(got)}/{sp.EACH}: " + " · ".join(f"{b} {got.count(b)}" for b in boxes))
    return "\n".join([*lines, f"\n결정: {decide(plain, push)}"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="상황 3의 재촉 문구 먼저 보기 (옵션 없이 부르면 결과만 본다, 0원)")
    parser.add_argument("--paid", action="store_true", help="남은 질문을 묻는다 (유료). --budget-usd도 꼭 있어야 한다")
    parser.add_argument("--budget-usd", type=float, default=None, help="전체 예산 USD (이미 쓴 돈까지 합쳐 센다)")
    args = parser.parse_args(argv)
    asked = sp.questions(sp.load_books())
    names = [a.name for a in load_config(s3.NAMES_PATH).agents]
    if not spa.DB_PATH.exists():
        print(f"[시작 못 함] 견줄 문구 가의 기록이 없습니다 ({spa.DB_PATH})")
        return 1
    if args.paid or args.budget_usd is not None:
        try:
            s3_ask.check_start(args.paid, args.budget_usd)
        except llm.PaidCallNotAllowed as e:
            print(f"[시작 못 함] {e}")
            return 1
    elif not DB_PATH.exists():
        print(f"아직 물은 기록이 없습니다 ({DB_PATH}). 물을 질문: {len(asked)}개 × 모델 {len(s3_ask.MODELS)}개")
        return 0
    before, conn = open_db(spa.DB_PATH), open_db(DB_PATH)
    try:
        why = spa.ask_all(conn, asked, names, args.budget_usd, push=True) if args.paid else None
        print(report(spa.judged(before, asked, names), spa.judged(conn, asked, names, push=True)))
        cut, lost = spa.cut_answers(conn, asked, names, push=True)
        calls, bad = conn.execute("SELECT COUNT(*), COUNT(parse_error) FROM llm_calls").fetchone()
        print(f"\n길이 상한({s3_ask.SETTINGS['max_tokens']}토큰)에서 잘린 답 {cut}개"
              f" · 다시 물어도 잘려 답 없음이 된 질문 {lost}개 (장부 {lost * 2}개)")
        print(f"호출 {calls}번 (해석 실패 {bad}번) · 쓴 돈 {s3_ask.spent(conn):.4f} USD · {DB_PATH}")
    finally:
        before.close()
        conn.close()
    if why:
        print(f"[멈춤] {why}\n같은 명령으로 다시 돌리면 남은 질문만 묻는다.")
    return 1 if why else 0


if __name__ == "__main__":
    sys.exit(main())
