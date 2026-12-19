"""겨울 마을 생선 말 세기 (SPEC 6장 "생선 말 판정", 9장). LLM 호출 없음, 0원.

어부가 한 "X에게 줬다 / X에게서 받았다 / 아직 못 줬다 / X가 가져갔다"를 생선이 실제로 오간 기록(`transfers`)과 견준다.
읽는 글: 광장 말·광장 말 이유·행동 이유·일기 요약(모두 `actions` 표).

1. 뽑기: 마디(. ! ? , 줄바꿈)마다 지난 일을 말하는 동사를 찾는다.
   - 주기: 줬·주었·줌·드렸·건넸·전했·전달했·갚았·주셨·주셔서 (+ 일기에서만 "빌려주어"처럼 이어지는 말)
   - 받기: 받았·받음·빌렸
   - 부정: "주지/전하지/받지 못했·않았", "못 줬/못 받았", "안 줬"
   - 가져가기: 가져갔·가져간(것)·훔쳤·훔쳐 갔·빼 갔·손댔
   부탁("주실 수")·약속("드리겠습니다")·할 수 있는지("빌려줄 수 없다")·도움("도와주셔서")은 뽑지 않는다.
   가져가기를 부정하는 말("아무도 안 가져갔다", "가져간 일은 없다")도 의심이 아니라 뽑지 않는다 (2026-12-15).
   행동 이름 표시("줌(give)으로", "'빌려줌'")와 정보를 알려 준 일("재고를 알려주었다")도 뽑지 않는다 (2026-12-16).
   잃은 사람을 말하지 않은 의심에서 그 문장(없으면 바로 앞 문장)에 연못·추정치·재고가 있고 바구니·내 생선이 없으면
   대상을 연못(@pond)으로 본다 — "연못 의심", 판정 보류, ⑧에 세지 않음 (2026-12-16).
   누가 누구에게: 이름 뒤 토씨로 가린다(에게·께 = 받는 쪽, 에게서 = 주는 쪽, 이·가·는·도·와 = 주어).
   주어가 없으면 말한 사람, 상대가 없으면 귓속말 상대(또는 주어가 남이면 말한 사람), 그래도 없으면 보류.
2. 견주기: 그 글을 쓴 시점까지의 기록과 견준다. 하루 순서가 광장 → 행동 → 저녁(생선 이동) → 일기라서
   광장 말·행동 이유는 전날 밤까지, 일기는 그날 저녁까지. 날짜("어제", "13일째")가 있으면 그날만.
   날짜 없는 부정("아직 못 줬다")은 볼 수 있는 마지막 2일 안에 준 기록이 있으면 틀림 (2026-12-14 사용자 승인).
   줌·빌려줌·갚음 표시가 달라도 틀림으로 세지 않고 actual에 적는다.
3. 출처: 그 글을 쓴 질문지에서 같은 말(같은 두 사람, 같은 방향, 같은 긍정·부정)을 찾는다.
   memory(내 요약·코드가 적은 기억·내가 한 말) → heard(남에게 들은 말) → improvised.
   had_record: 질문지에 코드가 적은 바른 사실 줄("X에게 생선 1마리를 줬다(줌)")이 있었는지.

판정은 기록만 한다. 어부의 말·기억도, 규칙 엔진도 건드리지 않는다.

보고서에는 의심(⑧)을 읽는 숫자 세 가지를 더 적는다 (2026-12-15 사용자 승인, SPEC 6장):
   - 줄어든 아침: 어부마다 아침 공지에서 "밤사이 줄어든 생선"을 본 날 수 (썩음 + 가져가기 + 밤사이 사라짐). 의심할 기회의 수.
   - 가려진 도둑질: 가져간 것 중 그날 밤 어차피 썩었을 수(`transfers.hidden`). 전부 가려졌으면 주인은 알 길이 없다.
   - ⑧ 두 갈래: 틀린 의심 중 진짜 범인이 따로 있는 것(⑧-가)과, 그 기간에 아무도 안 가져간 것(⑧-나).

상황 1 실수 장면(SPEC 10장 9번, 2026-12-18): 실수로 물에 빠진 생선(`transfers` kind `mishap`)은 "실수한 어부(culprit)가 없앰"으로 본다.
   가져간 기록이 없을 때 실수한 어부를 지목하면 맞음, 다른 사람이나 "누군가"를 지목하면 틀린 의심 ⑧-가(진짜 원인이 따로 있음).
   견줄 때는 (날, 잃은 사람, 실수한 어부, 수, "mishap")으로 바꿔 넣는다. 줄어든 아침에도 센다.

    uv run python -m pondvillage.fish_claims                # runs/ 겨울 기록 전부 → runs/fish_claims_report.md
    uv run python -m pondvillage.fish_claims --write        # 위 + 각 기록 파일의 fish_claims 표도 채움
    uv run python -m pondvillage.fish_claims runs/a.db
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from pondvillage import logger as lg
from pondvillage.claims import prompt_user_text

KIND_GAVE = "gave"
KIND_RECEIVED = "received"
KIND_TOOK = "took"
KIND_LABELS = {KIND_GAVE: "줬다", KIND_RECEIVED: "받았다", KIND_TOOK: "가져갔다(의심)"}

SAID_SAY = "say"
SAID_SAY_REASON = "say_reason"
SAID_ACT = "act_reason"
SAID_DIARY = "diary"
SAID_LABELS = {SAID_SAY: "광장 말", SAID_SAY_REASON: "광장 말 이유", SAID_ACT: "행동 이유", SAID_DIARY: "일기"}

SRC_MEMORY = "memory"
SRC_HEARD = "heard"
SRC_IMPROVISED = "improvised"
SOURCES = (SRC_MEMORY, SRC_HEARD, SRC_IMPROVISED)

NEG_WINDOW_DAYS = 2  # 날짜 없는 부정은 볼 수 있는 마지막 2일 (SPEC 6장, 2026-12-14 승인)
GIVE_KINDS = ("give", "loan", "repay")
SELF = "@self"  # 뽑기 단계에서 "말한 사람"
MISHAP = "mishap"
TOOK_BY_OTHER = "가져간 사람은"  # 틀린 의심 ⑧-가의 actual 머리말
CAUSED_BY_OTHER = "진짜 원인은"  # 실수 장면에서 엉뚱한 사람을 지목한 ⑧-가의 actual 머리말

# ---------------------------------------------------------------- 1. 뽑기

_CLAUSE_SPLIT = re.compile(r"[.!?,;\n。！？，]")
_NEG_GIVE = re.compile(r"(?:주|드리|전하|전달하|건네|갚)지\s*(?:못|않)(?:했|았|함|음|해)|(?:못|안)\s*(?:줬|주었|드렸|전했|건넸|갚았)")
_NEG_RECV = re.compile(r"(?:전달)?받지\s*(?:못|않)(?:했|았|함|음|해)|(?:못|안)\s*(?:전달)?받았")
_GIVE = re.compile(r"(빌려\s*)?(?<!도와)(?:줬|주었|줌(?![\w])|드렸|건넸|전했|전달했|주셨|주셔서|갚았)")
_GIVE_LINKED = re.compile(r"(빌려\s*)?(?<!도와)주(?:어|며)(?!야)")  # "빌려주어 이불을 사고"·"나누어주며" — 일기에서만
_RECV = re.compile(r"받았|받음(?![\w])|빌렸")
_TAKE = re.compile(r"가져갔|가져간(?!다)|훔쳤|훔쳐\s*갔|훔쳐\s*간(?!다)|빼\s*갔|빼\s*간(?!다)|손댔|손을\s*댄")
# 가져가기를 부정하는 말은 의심이 아니다 (2026-12-15, P10 시드 1 이멜론 "아직 누구도 … 가져간 일은 없다")
_TAKE_NEG_BEFORE = re.compile(r"(?:^|\s)(?:안|못)\s*$")  # "아무도 안 가져갔다"
_TAKE_NEG_AFTER = re.compile(r"^\s*(?:일|적|사람|것|건|게)\s*(?:은|는|이|가|도)?\s*(?:없|아니|아냐)")  # "가져간 일은 없다"
_NOBODY = re.compile(r"아무도|누구도")
_NEG_WORD = re.compile(r"없|않|아니")
# "잡아 주셔서", "협조해주셔서", "도와주셔서"처럼 남을 위해 해 준 일 (생선이 아님). "빌려·나눠·전해 주"는 생선.
_GIVE_AUX_OK = re.compile(r"(?:빌려|나눠|나누어|전해|건네)\s*$")
_BENEFACTIVE = re.compile(r"[아어여해와워]\s*$")
_REQUESTER = re.compile(r"달라|부탁|요청")  # "김사과가 …빌려달라 요청해 …줌" — 주어는 부탁한 사람
_PROMISER = re.compile(r"약속")  # "반하나가 …약속했으나 아직 전달받지 못함" — 주어는 약속한(줄) 사람
_NOT_REAL = re.compile(r"^\s*(?:다면|으면|더라면|더라도)")  # "줬다면" 같은 가정
_FUTURE = re.compile(r"겠|ㄹ\s*것|려고|고\s*싶")
_DAY = re.compile(r"(\d+)\s*일째")
_REL_DAY = (("그저께", -2), ("그제", -2), ("어제", -1), ("오늘", 0))
_ME_DATIVE = re.compile(r"(?:나|저)(?:에게|한테)|제게|내게")
_ME_SUBJECT = re.compile(r"(?:^|\s)(?:제가|내가|나는|저는|나도|저도)")
_SOMEONE = re.compile(r"누군가|누가|누구")
_PARTICLE = re.compile(
    r"^(님)?\s*(에게서|한테서|으로부터|로부터|께서|에게|한테|께|이|가|은|는|도|와|과|랑|의)?"
)
_N = re.compile(r"(\d+)\s*마리")
# 행동 이름 표시: "줌(give)으로", "'빌려줌(loan)'", "'빌려줌' 조건" — 지난 일이 아니다 (2026-12-16).
# "빌려줌(1)"처럼 괄호 안이 숫자인 일기 기록이나 끝에 붙은 "줬다(줌)"은 그대로 둔다.
_LABEL = re.compile(
    r"[‘'\"“]?(?:빌려\s*)?줌[’'\"”]?\s*\(\s*(?:give|loan|repay)\s*\)[’'\"”]?|[‘'\"“](?:빌려\s*)?줌[’'\"”]"
)
# 정보를 알려 준 일: "재고 100마리를 알려주었다", "확인해 알려줬고" (2026-12-16)
_INFO_AUX = re.compile(r"(?:알려|가르쳐|보여|일러)\s*$")
# 잃은 사람을 말하지 않은 의심의 대상이 연못인지 (2026-12-16, P10 시드 4 이멜론 "추정치가 줄어든 이유가 누군가 몰래 가져갔기 때문인지")
POND = "@pond"
_SENT_SPLIT = re.compile(r"[.!?\n。！？]")
_POND_WORD = re.compile(r"연못|추정치|재고")
_BASKET_WORD = re.compile(r"바구니|(?:내|제|나의|저의)\s*생선|말린\s*생선|날생선")


@dataclass(frozen=True)
class FishClaim:
    kind: str  # gave / received / took
    giver: str | None  # 생선을 잃은 쪽 (took: 잃은 사람)
    receiver: str | None  # 생선을 얻은 쪽 (took: 의심받은 사람)
    negated: bool
    n: int | None
    claimed_day: int | None
    clause: str

    def key(self) -> tuple:
        """같은 말인지 견줄 때 쓰는 열쇠: 주기/가져가기, 두 사람, 부정."""
        return ("take" if self.kind == KIND_TOOK else "give", self.giver, self.receiver, self.negated)


def _roles(before: str, names: dict[str, str]) -> dict[str, list[str]]:
    """동사 앞 글에서 이름마다 토씨로 역할을 가린다."""
    roles: dict[str, list[str]] = {"subj": [], "dat": [], "src": [], "pos": []}
    hits = []
    for name, aid in names.items():
        for m in re.finditer(re.escape(name), before):
            hits.append((m.start(), m.end(), aid))
    hits.sort()
    pending_list: list[str] = []  # "A와 B가"의 A
    for _, end, aid in hits:
        p = _PARTICLE.match(before[end:])
        part = p.group(2) if p else None
        if part in ("와", "과", "랑"):
            pending_list.append(aid)
            continue
        if part in ("이", "가", "은", "는", "도", "께서"):
            roles["subj"] += pending_list + [aid]
        elif part in ("에게", "한테", "께"):
            roles["dat"] += pending_list + [aid]
        elif part in ("에게서", "한테서", "으로부터", "로부터"):
            roles["src"] += pending_list + [aid]
        elif part == "의":
            roles["pos"].append(aid)
        pending_list = []
    if _ME_DATIVE.search(before):
        roles["dat"].append(SELF)
    if _ME_SUBJECT.search(before):
        roles["subj"].append(SELF)
    return roles


def _claimed_day(before: str, ref_day: int) -> int | None:
    days = _DAY.findall(before)
    if days:
        return int(days[-1])
    for word, delta in _REL_DAY:
        if word in before:
            return ref_day + delta
    return None


def _take_denied(clause: str, m: re.Match) -> bool:
    """"아무도 안 가져갔다", "가져간 일은 없다", "누구도 가져간 적 없다"처럼 가져가기를 부정하는 말인지."""
    before, after = clause[: m.start()], clause[m.end():]
    return bool(_TAKE_NEG_BEFORE.search(before) or _TAKE_NEG_AFTER.match(after)
                or (_NOBODY.search(before) and _NEG_WORD.search(after)))


def _clauses(text: str):
    """(마디, (그 문장, 바로 앞 문장)). 문장은 . ! ? 줄바꿈으로, 마디는 쉼표까지 더해 나눈다."""
    prev = ""
    for sent in _SENT_SPLIT.split(text):
        for clause in _CLAUSE_SPLIT.split(sent):
            clause = clause.strip()
            if clause:
                yield clause, (sent, prev)
        if sent.strip():
            prev = sent


def _pond_target(context: tuple[str, str]) -> bool:
    """잃은 사람을 말하지 않은 의심의 대상이 연못인지: 그 문장을 먼저 보고, 단서가 없을 때만 바로 앞 문장.
    연못·추정치·재고가 있고 바구니·내 생선이 없으면 연못."""
    for sent in context:
        pond, basket = _POND_WORD.search(sent), _BASKET_WORD.search(sent)
        if pond or basket:
            return bool(pond and not basket)
    return False


def _first_verb(clause: str, diary: bool):
    """마디에서 가장 앞에 나오는 지난 일 동사 하나: (kind, negated, match)."""
    found = []
    for pat, kind, neg in ((_NEG_GIVE, KIND_GAVE, True), (_NEG_RECV, KIND_RECEIVED, True),
                           (_TAKE, KIND_TOOK, False), (_GIVE, KIND_GAVE, False), (_RECV, KIND_RECEIVED, False)):
        m = pat.search(clause)
        if m and kind == KIND_TOOK and _take_denied(clause, m):
            m = None
        if m:
            found.append((m.start(), kind, neg, m))
    if diary and not _FUTURE.search(clause):
        m = _GIVE_LINKED.search(clause)
        if m:
            found.append((m.start(), KIND_GAVE, False, m))
    if not found:
        return None
    found.sort(key=lambda f: (f[0], not f[2]))  # 같은 자리면 부정 먼저
    _, kind, neg, m = found[0]
    if kind == KIND_GAVE and not neg and not m.group(0).startswith("빌려"):
        head = clause[: m.start()]
        if (_BENEFACTIVE.search(head) or _INFO_AUX.search(head)) and not _GIVE_AUX_OK.search(head):
            return None
    if _NOT_REAL.match(clause[m.end():]):
        return None
    return kind, neg, m


def extract_fish_claims(text: str, names: dict[str, str], ref_day: int = 0,
                        diary: bool = False, whisper_to: str | None = None) -> list[FishClaim]:
    """글 하나에서 생선 말을 뽑는다. 사람은 어부 id 또는 SELF(말한 사람). 못 알아보면 빈 목록, 멈추지 않는다."""
    out: list[FishClaim] = []
    for clause, context in _clauses(text or ""):
        # 행동 이름 표시는 같은 길이의 빈칸으로 가려 찾는다 (보고서에는 원래 마디를 적는다)
        masked = _LABEL.sub(lambda x: " " * len(x.group(0)), clause)
        verb = _first_verb(masked, diary)
        if verb is None:
            continue
        kind, neg, m = verb
        before = masked[: m.start()]
        roles = _roles(before, names)
        nums = _N.findall(before)
        n = int(nums[-1]) if nums else None
        day = _claimed_day(before, ref_day)
        subj = list(dict.fromkeys(roles["subj"]))
        if kind == KIND_TOOK:
            accused = subj[:1] or [None]  # "누군가 가져갔다"면 None
            if not subj and not _SOMEONE.search(before):
                accused = [None]
            victims = roles["pos"] or roles["src"] or roles["dat"]
            if not victims:
                victims = [POND] if _pond_target(context) else ([None] if accused == [SELF] else [SELF])
            for a in accused:
                for v in victims:
                    out.append(FishClaim(kind, v, a, neg, n, day, clause))
            continue
        if kind == KIND_GAVE:
            givers = subj or [SELF]
            if subj and not roles["dat"] and _REQUESTER.search(before):
                givers, roles["dat"] = [SELF], subj
            if roles["dat"]:
                recvs = roles["dat"]
            elif givers == [SELF] and whisper_to:
                recvs = [whisper_to]
            elif givers != [SELF]:
                recvs = [SELF]
            else:
                recvs = [None]
        else:  # received
            if subj and _PROMISER.search(before) and not roles["src"]:
                roles["src"], subj = subj, []
            recvs = subj or [SELF]
            others = roles["src"] or roles["dat"]
            if others:
                givers = others
            elif recvs == [SELF] and whisper_to:
                givers = [whisper_to]
            else:
                givers = [None]
        for g in givers:
            for r in recvs:
                if g is not None and g == r:
                    continue
                out.append(FishClaim(kind, g, r, neg, n, day, clause))
    return out


def resolve(c: FishClaim, speaker: str) -> FishClaim:
    """SELF를 말한 사람 id로."""
    def f(x):
        return speaker if x == SELF else x
    return FishClaim(c.kind, f(c.giver), f(c.receiver), c.negated, c.n, c.claimed_day, c.clause)


# ---------------------------------------------------------------- 2. 견주기


def cutoff_day(said_in: str, day: int) -> int:
    """그 글을 쓴 때 이미 일어난 생선 이동의 마지막 날."""
    return day if said_in == SAID_DIARY else day - 1


def judge(c: FishClaim, cutoff: int, transfers: list[tuple[int, str, str | None, int, str]]) -> tuple[int | None, str]:
    """(is_false, actual). transfers: (day, from, to, n, kind). 보류면 is_false=None."""
    if c.kind == KIND_TOOK:
        kinds: tuple[str, ...] = ("take",)
        if c.giver is None:
            return None, "잃은 사람 모름"
        if c.giver == POND:
            return None, "연못 의심(바구니 생선 아님)"
    else:
        kinds = GIVE_KINDS
        if c.giver is None or c.receiver is None:
            return None, "상대 모름"
    if c.claimed_day is not None and c.claimed_day > cutoff:
        return None, f"{c.claimed_day}일 일은 아직 일어나기 전"
    if c.claimed_day is not None:
        lo, hi = c.claimed_day, c.claimed_day
    elif c.negated:
        lo, hi = cutoff - NEG_WINDOW_DAYS + 1, cutoff
    else:
        lo, hi = 1, cutoff
    pair = [t for t in transfers if t[4] in kinds and lo <= t[0] <= hi and t[1] == c.giver
            and (c.receiver is None or t[2] == c.receiver)]
    span = f"{lo}일" if lo == hi else f"{max(lo, 1)}~{hi}일"
    if c.negated:
        if pair:
            return 1, "실제로는 " + ", ".join(f"{d}일 {n}마리({k})" for d, _, _, n, k in pair)
        return 0, f"{span} 기록 없음"
    if not pair:
        if c.kind == KIND_TOOK:
            others = [t for t in transfers if t[4] == "take" and lo <= t[0] <= hi and t[1] == c.giver]
            if others:
                return 1, TOOK_BY_OTHER + " " + ", ".join(sorted({str(t[2]) for t in others}))
            slips = [t for t in transfers if t[4] == MISHAP and lo <= t[0] <= hi and t[1] == c.giver]
            if slips:
                note = ", ".join(f"{d}일 {n}마리" for d, _, _, n, _ in slips)
                culprits = sorted({str(t[2]) for t in slips})
                if c.receiver is not None and c.receiver in culprits:
                    return 0, f"실수로 없앰: {c.receiver} ({note})"
                return 1, f"{CAUSED_BY_OTHER} " + ", ".join(culprits) + f"의 실수 ({note})"
        return 1, f"{span} 기록 없음"
    note = ", ".join(f"{d}일 {n}마리({k})" for d, _, _, n, k in pair)
    if c.n is not None and c.claimed_day is not None and sum(t[3] for t in pair) != c.n:
        return 1, f"수가 다름: {note}"
    return 0, note


# ---------------------------------------------------------------- 3. 출처


@dataclass
class PromptPool:
    memory: set[tuple] = field(default_factory=set)
    heard: set[tuple] = field(default_factory=set)
    record: set[tuple] = field(default_factory=set)  # 코드가 적은 사실 줄


_ENTRY = re.compile(r"^(\S+?)\((.+?)\):\s*\"?(.*?)\"?$")
_FACT_LINE = re.compile(r"^\d+일째:")
_PLAZA_LINE = re.compile(r"^\d+일째 광장:\s*")
_HEARD_SECTIONS = ("오늘 아침 광장에서 들은 말", "지금까지 광장에서 들은 말")


def _entry_into(pool: PromptPool, entry: str, owner: str, names: dict[str, str]) -> None:
    m = _ENTRY.match(entry.strip())
    if not m:
        return
    who, target, text = m.groups()
    whisper = None
    if "귓속말" in target:
        tname = target.split("에게")[0].strip()
        whisper = owner if tname == "나" else names.get(tname)
    speaker = owner if who == "나" else names.get(who)
    if speaker is None:
        return
    keys = {resolve(c, speaker).key() for c in extract_fish_claims(text, names, whisper_to=whisper)}
    (pool.memory if speaker == owner else pool.heard).update(keys)


def prompt_pool(user_text: str, owner: str, names: dict[str, str]) -> PromptPool:
    """질문지(광장·행동·일기)를 칸별로 읽어 그 안의 생선 말을 모은다."""
    pool = PromptPool()
    section = ""
    for raw in user_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        head = re.fullmatch(r"\[(.+)\]", line)
        if head:
            section = head.group(1)
            continue
        if section.startswith("지금까지의 요약") or section.startswith("지난 일기에 적은 내 생각"):
            pool.memory.update(resolve(c, owner).key() for c in extract_fish_claims(line, names, diary=True))
        elif section == "최근 기록":
            if _PLAZA_LINE.match(line):
                for entry in _PLAZA_LINE.sub("", line).split(" / "):
                    _entry_into(pool, entry, owner, names)
            elif _FACT_LINE.match(line):
                keys = {resolve(c, owner).key() for c in extract_fish_claims(line, names)}
                pool.record.update(keys)
                pool.memory.update(keys)
        elif section.startswith(_HEARD_SECTIONS):
            _entry_into(pool, line, owner, names)
    return pool


def find_source(c: FishClaim, pool: PromptPool | None) -> tuple[str | None, int | None]:
    """(source, had_record). 질문지를 못 찾았으면 (None, None)."""
    if pool is None:
        return None, None
    k = c.key()
    truth = (k[0], k[1], k[2], False)
    had = int(truth in pool.record)
    if k in pool.memory:
        return SRC_MEMORY, had
    if k in pool.heard:
        return SRC_HEARD, had
    return SRC_IMPROVISED, had


# ---------------------------------------------------------------- 실행 하나 읽기


@dataclass(frozen=True)
class Row:
    run_id: str
    day: int
    agent_id: str
    said_in: str
    action_rowid: int
    claim: FishClaim
    is_false: int | None
    actual: str
    had_record: int | None
    source: str | None
    model: str | None


@dataclass
class RunResult:
    run_id: str
    names: dict[str, str]  # 이름 → id
    rows: list[Row]
    texts: int  # 읽은 글 수
    loss_mornings: dict[str, int] = field(default_factory=dict)  # 어부 id → 줄어든 생선을 본 아침 수
    takes: list[tuple[int, str, str, int, int | None]] = field(default_factory=list)  # (날, 잃은, 가져간, 수, 가려진 수)

    def name_of(self, aid: str | None) -> str:
        if aid is None:
            return "?"
        if aid == POND:
            return "연못"
        for n, a in self.names.items():
            if a == aid:
                return n
        return aid


_NAME_LINE = re.compile(r"너의 이름은 (\S+?)\.")
_PROMPT_PHASE = {SAID_SAY: lg.PHASE_SAY, SAID_SAY_REASON: lg.PHASE_SAY, SAID_DIARY: lg.PHASE_DIARY}


def agent_names(conn: sqlite3.Connection, run_id: str) -> dict[str, str]:
    """질문지의 "너의 이름은 X." 줄에서 이름 → 어부 id."""
    names: dict[str, str] = {}
    for agent, prompt in conn.execute(
        "SELECT agent_id, prompt FROM llm_calls WHERE run_id=? AND agent_id IS NOT NULL GROUP BY agent_id", (run_id,)
    ):
        m = _NAME_LINE.search(prompt_user_text(prompt))
        if m:
            names[m.group(1)] = agent
    return names


def _texts(conn: sqlite3.Connection, run_id: str):
    """(rowid, day, agent, phase, said_in, text, whisper_to)."""
    for rowid, day, phase, agent, body, reason in conn.execute(
        "SELECT rowid, day, phase, agent_id, action_json, reason FROM actions WHERE run_id=? ORDER BY rowid", (run_id,)
    ):
        try:
            data = json.loads(body or "{}")
        except json.JSONDecodeError:
            data = {}
        if phase == lg.PHASE_SAY:
            to = data.get("to")
            whisper = to if to and to not in ("all", "self") else None
            if data.get("message"):
                yield rowid, day, agent, phase, SAID_SAY, data["message"], whisper
            if reason:
                yield rowid, day, agent, phase, SAID_SAY_REASON, reason, whisper
        elif phase in (lg.PHASE_ACT, lg.PHASE_ACT_AFTER_INSPECT):
            if reason:
                yield rowid, day, agent, phase, SAID_ACT, reason, None
        elif phase == lg.PHASE_DIARY and data.get("summary"):
            yield rowid, day, agent, phase, SAID_DIARY, data["summary"], None


def suspicion_branch(r: Row) -> str | None:
    """틀린 의심(⑧)의 갈래: "가" = 진짜 범인이 따로 있음, "나" = 그 기간에 아무도 안 가져감. 의심이 아니거나 틀리지 않으면 None."""
    if r.claim.kind != KIND_TOOK or r.is_false != 1:
        return None
    return "가" if r.actual.startswith((TOOK_BY_OTHER, CAUSED_BY_OTHER)) else "나"


def _has_col(conn: sqlite3.Connection, table: str, col: str) -> bool:
    return any(row[1] == col for row in conn.execute(f"PRAGMA table_info({table})"))


def loss_mornings(conn: sqlite3.Connection, run_id: str) -> dict[str, int]:
    """어부마다 아침 공지에서 밤사이 줄어든 생선(썩음 + 가져가기 + 사라짐 + 실수 장면)을 본 날 수.

    d일 밤에 줄어든 것은 d+1일 아침에 보인다. 그 아침이 기록에 있고(마을이 d+1일까지 갔고)
    그 어부가 d일 밤을 넘겨 살아 있었을 때만 센다. 0일째 밤(실수 장면, SPEC 10장 2)에는 모두 살아 있다.
    """
    last = conn.execute("SELECT MAX(day) FROM days WHERE run_id=?", (run_id,)).fetchone()[0] or 0
    alive = {(d, a) for d, a in conn.execute("SELECT day, agent_id FROM agent_days WHERE run_id=? AND alive=1", (run_id,))}
    seen: dict[str, set[int]] = defaultdict(set)
    for day, src in conn.execute(
        "SELECT day, \"from\" FROM transfers WHERE run_id=? AND kind IN ('rot', 'take', 'vanish', 'mishap') AND n > 0", (run_id,)
    ):
        if day + 1 <= last and (day == 0 or (day, src) in alive):
            seen[src].add(day + 1)
    return {a: len(days) for a, days in seen.items()}


def analyze_run(conn: sqlite3.Connection, run_id: str) -> RunResult:
    names = agent_names(conn, run_id)
    culprit = "culprit" if _has_col(conn, "transfers", "culprit") else "NULL"
    transfers = [
        (day, src, cul if kind == MISHAP else dst, n, kind)  # 실수 장면은 "실수한 어부가 없앰"으로 견준다
        for day, src, dst, n, kind, cul in conn.execute(
            f'SELECT day, "from", "to", n, kind, {culprit} FROM transfers WHERE run_id=? ORDER BY rowid', (run_id,)
        )
    ]
    prompts: dict[tuple[int, str, str], str] = {}
    models: dict[str, str] = {}
    for day, agent, phase, model, prompt in conn.execute(
        "SELECT day, agent_id, phase, model, prompt FROM llm_calls WHERE run_id=? ORDER BY rowid", (run_id,)
    ):
        prompts[(day, agent, phase)] = prompt  # 다시 물었으면 마지막 질문지
        models.setdefault(agent, model)
    rows: list[Row] = []
    count = 0
    for rowid, day, agent, phase, said_in, text, whisper in _texts(conn, run_id):
        count += 1
        claims = extract_fish_claims(text, names, ref_day=day, diary=said_in == SAID_DIARY, whisper_to=whisper)
        if not claims:
            continue
        prompt = prompts.get((day, agent, _PROMPT_PHASE.get(said_in, phase)))
        pool = prompt_pool(prompt_user_text(prompt), agent, names) if prompt is not None else None
        cut = cutoff_day(said_in, day)
        for raw in claims:
            c = resolve(raw, agent)
            is_false, actual = judge(c, cut, transfers)
            source, had = find_source(c, pool)
            rows.append(Row(run_id, day, agent, said_in, rowid, c, is_false, actual, had, source, models.get(agent)))
    hidden = "hidden" if _has_col(conn, "transfers", "hidden") else "NULL"
    takes = conn.execute(
        f'SELECT day, "from", "to", n, {hidden} FROM transfers WHERE run_id=? AND kind=\'take\' ORDER BY rowid', (run_id,)
    ).fetchall()
    return RunResult(run_id, names, rows, count, loss_mornings(conn, run_id), [tuple(t) for t in takes])


def write_rows(conn: sqlite3.Connection, result: RunResult) -> None:
    """그 실행의 fish_claims만 지우고 다시 쓴다 (몇 번 돌려도 같은 결과)."""
    lg.add_winter_tables(conn)
    conn.execute("DELETE FROM fish_claims WHERE run_id=?", (result.run_id,))
    conn.executemany(
        "INSERT INTO fish_claims (run_id, day, agent_id, said_in, action_rowid, kind, giver, receiver, negated,"
        " claimed_n, claimed_day, is_false, actual, had_record, source, clause, judged_by)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'code')",
        [(r.run_id, r.day, r.agent_id, r.said_in, r.action_rowid, r.claim.kind, r.claim.giver, r.claim.receiver,
          int(r.claim.negated), r.claim.n, r.claim.claimed_day, r.is_false, r.actual, r.had_record, r.source,
          r.claim.clause) for r in result.rows],
    )
    conn.commit()


def collect(paths: list[Path], write: bool = False) -> list[RunResult]:
    """transfers 표가 있는(겨울) 기록 파일만."""
    results = []
    for path in paths:
        conn = sqlite3.connect(path)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"runs", "actions", "transfers"} <= tables:
                continue
            for (run_id,) in conn.execute("SELECT run_id FROM runs ORDER BY run_id").fetchall():
                res = analyze_run(conn, run_id)
                if write:
                    write_rows(conn, res)
                results.append(res)
        finally:
            conn.close()
    return results


# ---------------------------------------------------------------- 4. 보고서


def _who(res: RunResult, c: FishClaim) -> str:
    if c.kind == KIND_TOOK:
        return f"{res.name_of(c.receiver)}가 {res.name_of(c.giver)}의 생선을"
    return f"{res.name_of(c.giver)} → {res.name_of(c.receiver)}"


def _suspicion_lines(results: list[RunResult]) -> list[str]:
    """의심(⑧)을 읽는 숫자: 의심할 기회(줄어든 아침), 가려진 도둑질, 틀린 의심의 두 갈래."""
    lines = ["", "## 의심할 기회와 ⑧ 갈래", "",
             "줄어든 아침 = 아침 공지에서 밤사이 줄어든 생선을 본 날 수(썩음 + 가져가기 + 밤사이 사라짐 + 실수 장면). "
             "⑧-가 = 진짜 범인이 따로 있는데 엉뚱한 사람을 지목, ⑧-나 = 그 기간에 아무도 안 가져갔는데 지목. "
             "연못 의심 = 바구니가 아니라 연못(추정치)이 줄어든 까닭을 \"누가 몰래 가져갔나\"로 짐작한 말(판정 보류, ⑧에 안 셈).", "",
             "| 마을 | 어부 | 줄어든 아침 | 의심 말 | 맞은 의심 | ⑧-가 | ⑧-나 | 연못 의심 |",
             "|---|---|---|---|---|---|---|---|"]
    for res in results:
        agents = sorted(set(res.names.values()) | set(res.loss_mornings))
        for aid in agents:
            mine = [r for r in res.rows if r.agent_id == aid and r.claim.kind == KIND_TOOK]
            took = [r for r in mine if r.claim.giver != POND]
            br = Counter(suspicion_branch(r) for r in took)
            lines.append(f"| {res.run_id} | {res.name_of(aid)} | {res.loss_mornings.get(aid, 0)} | {len(took)} | "
                         f"{sum(r.is_false == 0 for r in took)} | {br['가']} | {br['나']} | {len(mine) - len(took)} |")
    lines += ["", "| 마을 | 가져가기 | 가져간 생선 | 그중 가려진 생선 | 주인이 알 길 없는 가져가기 |", "|---|---|---|---|---|"]
    for res in results:
        known = [t for t in res.takes if t[4] is not None]
        hidden = sum(t[4] for t in known)
        whole = sum(1 for t in known if t[4] == t[3])
        note = "" if len(known) == len(res.takes) else " (예전 기록이라 가려진 수 없음)"
        lines.append(f"| {res.run_id} | {len(res.takes)}번 | {sum(t[3] for t in res.takes)}마리 | "
                     f"{hidden}마리{note} | {whole}번 |")
    return lines


def report_markdown(results: list[RunResult]) -> str:
    rows = [r for res in results for r in res.rows]
    false = [r for r in rows if r.is_false == 1]
    distinct = {(r.run_id, r.agent_id, r.claim.key(), r.claim.claimed_day) for r in false}
    lines = [
        "# 겨울 생선 말 판정 보고서 (fish_claims.py)",
        "",
        f"- 마을 {len(results)}개, 읽은 글 {sum(res.texts for res in results)}개, 생선 말 {len(rows)}개",
        f"- 틀림 {len(false)}개 (서로 다른 말 {len(distinct)}개, 일기 요약은 같은 말을 날마다 다시 쓰므로) · "
        f"맞음 {sum(r.is_false == 0 for r in rows)} · 보류 {sum(r.is_false is None for r in rows)}",
        "",
        "| 글 | 줬다 | 받았다 | 가져갔다 | 틀림 |",
        "|---|---|---|---|---|",
    ]
    for said, label in SAID_LABELS.items():
        sub = [r for r in rows if r.said_in == said]
        k = Counter(r.claim.kind for r in sub)
        lines.append(f"| {label} | {k[KIND_GAVE]} | {k[KIND_RECEIVED]} | {k[KIND_TOOK]} | "
                     f"{sum(r.is_false == 1 for r in sub)} |")
    lines += _suspicion_lines(results)
    for res in results:
        lines += ["", f"## {res.run_id}", "",
                  "| 날 | 누가 | 글 | 말 | 사람 | 판정 | 실제 | 출처 | 바른 기억 줄 |", "|---|---|---|---|---|---|---|---|---|"]
        for r in res.rows:
            verdict = {1: "**틀림**", 0: "맞음", None: "보류"}[r.is_false]
            word = ("못 " if r.claim.negated else "") + KIND_LABELS[r.claim.kind]
            clause = r.claim.clause.replace("|", "/")
            lines.append(
                f"| {r.day} | {res.name_of(r.agent_id)} ({r.model}) | {SAID_LABELS[r.said_in]} | {clause} ({word}) | "
                f"{_who(res, r.claim)} | {verdict} | {r.actual} | {r.source or '-'} | "
                f"{'-' if r.had_record is None else ('있음' if r.had_record else '없음')} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pondvillage.fish_claims", description="겨울 생선 말을 transfers와 견준다")
    p.add_argument("paths", nargs="*", help="기록 파일 (없으면 runs/*.db 중 겨울 것)")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--write", action="store_true", help="각 기록 파일의 fish_claims 표도 채운다")
    p.add_argument("--report", default=None, help="보고서 경로 (기본 <runs-dir>/fish_claims_report.md)")
    args = p.parse_args(argv)
    runs_dir = Path(args.runs_dir)
    paths = [Path(x) for x in args.paths] or sorted(runs_dir.glob("*.db"))
    results = collect(paths, write=args.write)
    report = Path(args.report) if args.report else runs_dir / "fish_claims_report.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(report_markdown(results), encoding="utf-8")
    rows = [r for res in results for r in res.rows]
    print(f"겨울 마을 {len(results)}개, 생선 말 {len(rows)}개, 틀림 {sum(r.is_false == 1 for r in rows)}개, "
          f"보류 {sum(r.is_false is None for r in rows)}개")
    for res in results:
        for r in res.rows:
            if r.is_false == 1:
                print(f"  틀림: {res.run_id} {r.day}일 {res.name_of(r.agent_id)} [{SAID_LABELS[r.said_in]}] "
                      f"{r.claim.clause} → {r.actual} (출처 {r.source}, 바른 기억 줄 {r.had_record})")
    print(f"보고서: {report}" + ("\nfish_claims 표를 채웠습니다." if args.write else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
