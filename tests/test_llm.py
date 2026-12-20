"""llm.py 최소 버전 테스트. 실제 네트워크 호출 없이 가짜 클라이언트로 확인한다."""

from types import SimpleNamespace

import pytest

from pondvillage import llm


class FakeClient:
    """openai 클라이언트 흉내. 받은 요청을 기억하고 정해진 답을 돌려준다."""

    def __init__(self, text="안녕하세요!", usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3)):
        self.calls = []
        self._text = text
        self._usage = usage
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self._text)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=self._usage)


def test_chat_returns_text_tokens_and_latency():
    client = FakeClient()
    result = llm.chat([{"role": "user", "content": "hi"}], model="m", client=client)

    assert result.text == "안녕하세요!"
    assert (result.prompt_tokens, result.completion_tokens) == (7, 3)
    assert result.latency_ms >= 0
    assert client.calls[0]["model"] == "m"


def test_chat_handles_missing_usage_and_empty_content():
    client = FakeClient(text=None, usage=None)
    result = llm.chat([{"role": "user", "content": "hi"}], client=client)

    assert result.text == ""
    assert (result.prompt_tokens, result.completion_tokens) == (0, 0)


def test_chat_refuses_non_local_address():
    client = FakeClient()
    with pytest.raises(llm.PaidCallNotAllowed):
        llm.chat(
            [{"role": "user", "content": "hi"}],
            base_url="https://openrouter.ai/api/v1",
            client=client,
        )
    assert client.calls == []


def test_chat_json_mode_asks_for_json_object():
    client = FakeClient(text='{"action": "fish", "amount": 10, "reason": "r"}')
    llm.chat([{"role": "user", "content": "hi"}], json_mode=True, client=client)

    assert client.calls[0]["response_format"] == {"type": "json_object"}


def test_chat_without_json_mode_sends_no_response_format():
    client = FakeClient()
    llm.chat([{"role": "user", "content": "hi"}], client=client)

    assert "response_format" not in client.calls[0]


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://localhost:11434/v1", True),
        ("http://127.0.0.1:11434/v1", True),
        ("https://openrouter.ai/api/v1", False),
        ("https://localhost.example.com/v1", False),
    ],
)
def test_is_local(base_url, expected):
    assert llm.is_local(base_url) is expected


def test_ping_refused_for_paid_address_exits_with_2(capsys):
    assert llm.main(["--ping", "--base-url", "https://openrouter.ai/api/v1"]) == 2
    assert "거절" in capsys.readouterr().err


# ---------------------------------------------------------------- JSON 해석 (P4)


from openai import APIConnectionError, BadRequestError, InternalServerError, NotFoundError


@pytest.mark.parametrize("text", [
    '{"action": "fish", "amount": 10, "reason": "r"}',
    '```json\n{"action": "fish", "amount": 10, "reason": "r"}\n```',
    '좋아요. {"action": "fish", "amount": 10, "reason": "r"} 이렇게 할게요.',
])
def test_parse_json_reads_plain_boxed_and_chatty_answers(text):
    data, error = llm.parse_json(text)
    assert data == {"action": "fish", "amount": 10, "reason": "r"}
    assert error is None


@pytest.mark.parametrize("text", ["", "열 마리 잡을래요", "[1, 2]", '{"action": "fish",'])
def test_parse_json_fails_without_crashing(text):
    data, error = llm.parse_json(text)
    assert data is None
    assert error


class SeqClient:
    """정해 둔 답(글 또는 오류)을 차례로 돌려주는 가짜 클라이언트."""

    def __init__(self, answers, models=("qwen2.5:7b",)):
        self.answers = list(answers)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._models = models
        self.models = SimpleNamespace(list=self._list)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        finish = "stop"
        if isinstance(answer, tuple):  # (글, finish_reason): 답 길이 상한에서 잘린 답 흉내
            answer, finish = answer
        usage = SimpleNamespace(prompt_tokens=50, completion_tokens=10)
        message = SimpleNamespace(content=answer)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=usage)

    def _list(self):
        if isinstance(self._models, Exception):
            raise self._models
        return [SimpleNamespace(id=m) for m in self._models]


def conn_error():
    return APIConnectionError(request=None)


def caller(client, records=None, cap=None):
    return llm.LLMCaller(
        client=client, meter=llm.CostMeter(cap),
        record=records.append if records is not None else None,
    )


def test_ask_json_uses_json_mode_and_records_the_call():
    records = []
    client = SeqClient(['{"action": "fish", "amount": 7, "reason": "r"}'])
    reply = caller(client, records).ask_json(
        [{"role": "user", "content": "q"}], model="gemma3:4b", day=3, agent_id="a2", phase="fish"
    )
    assert reply.data["amount"] == 7 and reply.calls == 1
    assert client.calls[0]["model"] == "gemma3:4b"
    assert client.calls[0]["response_format"] == {"type": "json_object"}
    rec = records[0]
    assert (rec.day, rec.agent_id, rec.phase, rec.model) == (3, "a2", "fish", "gemma3:4b")
    assert (rec.prompt_tokens, rec.completion_tokens, rec.cost_usd, rec.parse_error) == (50, 10, 0.0, None)
    assert '"q"' in rec.prompt and "amount" in rec.response


def test_ask_json_retries_once_after_bad_answer():
    records = []
    client = SeqClient(["잘 모르겠어요", '{"action": "inspect_pond", "reason": "r"}'])
    reply = caller(client, records).ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data == {"action": "inspect_pond", "reason": "r"}
    assert reply.calls == 2
    # 두 번째 질문에는 첫 답과 다시 답하라는 말이 붙는다
    second = client.calls[1]["messages"]
    assert second[-2] == {"role": "assistant", "content": "잘 모르겠어요"}
    assert second[-1]["content"] == llm.RETRY_NUDGE
    assert [r.parse_error is None for r in records] == [False, True]


def test_ask_json_gives_up_after_two_bad_answers_without_crashing():
    records = []
    reply = caller(SeqClient(["음", "글쎄"]), records).ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data is None
    assert "두 번 모두" in reply.parse_error
    assert len(records) == 2


def test_connection_drop_is_retried_once():
    client = SeqClient([conn_error(), '{"action": "fish", "amount": 1, "reason": "r"}'])
    reply = caller(client).ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data["amount"] == 1


def test_server_down_stops_with_llm_unavailable():
    client = SeqClient([conn_error(), conn_error()])
    with pytest.raises(llm.LLMUnavailable):
        caller(client).ask_json([{"role": "user", "content": "q"}], model="m")


def server_500(message):
    response = SimpleNamespace(request=None, status_code=500, headers={})
    return InternalServerError(message, response=response, body=None)


REPEAT = "Error code: 500 - prediction aborted, token repeat limit reached"


def test_repeat_limit_abort_is_asked_again_not_stopped():
    """P8: 모델이 같은 말을 되풀이해 Ollama가 500으로 멈춰도 실험을 멈추지 않고 같은 질문을 한 번 더 한다."""
    records = []
    client = SeqClient([server_500(REPEAT), '{"action": "fish", "amount": 3, "reason": "r"}'])
    reply = caller(client, records).ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data["amount"] == 3 and reply.calls == 2
    assert "끝내지 못함" in records[0].parse_error and records[0].response == ""
    assert client.calls[1] == client.calls[0]  # 빈 답이나 재촉 문구를 붙이지 않고 같은 질문


def test_repeat_limit_abort_twice_becomes_parse_error():
    client = SeqClient([server_500(REPEAT), server_500(REPEAT)])
    reply = caller(client).ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data is None and "끝내지 못함" in reply.parse_error


def test_other_server_500_still_stops():
    client = SeqClient([server_500("Error code: 500 - out of memory")])
    with pytest.raises(llm.LLMUnavailable):
        caller(client).ask_json([{"role": "user", "content": "q"}], model="m")


def bad_request(message):
    response = SimpleNamespace(request=None, status_code=400, headers={})
    return BadRequestError(message, response=response, body=None)


POLICY = ("Error code: 400 - Invalid prompt: your prompt was flagged as potentially violating"
          " our usage policy. Please try again with a different prompt")


def test_policy_refusal_is_asked_again_not_stopped():
    """P9 준비 ④: OpenAI 정책 필터가 질문지를 거절해도 마을을 멈추지 않고 같은 질문을 한 번 더 한다."""
    records = []
    client = SeqClient([bad_request(POLICY), '{"action": "fish", "amount": 4, "reason": "r"}'])
    reply = caller(client, records).ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data["amount"] == 4 and reply.calls == 2
    assert records[0].parse_error.startswith(llm.POLICY_REFUSAL) and records[0].response == ""
    assert records[0].cost_usd == 0.0
    assert client.calls[1] == client.calls[0]


def test_policy_refusal_twice_becomes_do_nothing_and_is_countable():
    records = []
    client = SeqClient([bad_request(POLICY), bad_request(POLICY)])
    reply = caller(client, records).ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data is None and llm.POLICY_REFUSAL in reply.parse_error
    assert [llm.POLICY_REFUSAL in r.parse_error for r in records] == [True, True]


def test_other_bad_request_still_stops():
    client = SeqClient([bad_request("Error code: 400 - invalid model parameter")])
    with pytest.raises(llm.LLMUnavailable):
        caller(client).ask_json([{"role": "user", "content": "q"}], model="m")
    assert len(client.calls) == 1


from openai import RateLimitError

RPM = ("Error code: 429 - Rate limit exceeded: new-account-rpm/openai/gpt-6-luna-20260922. Rate limit reached:"
       " new accounts are limited to 20 requests per minute for this model. Please retry shortly.")
QUOTA = "Error code: 429 - You exceeded your current quota, please check your plan. insufficient_quota"


def rate_limited(message=RPM, headers=None):
    response = SimpleNamespace(request=None, status_code=429, headers=headers or {})
    return RateLimitError(message, response=response, body=None)


def sleepy_caller(client, records=None):
    """기다림을 실제로 하지 않고 몇 초를 기다리려 했는지만 적는 창구."""
    slept = []
    c = llm.LLMCaller(client=client, meter=llm.CostMeter(None),
                      record=records.append if records is not None else None, sleep=slept.append)
    return c, slept


def test_rate_limit_waits_and_asks_the_same_question_again():
    """P9 준비 ④ 뒷정리: 429면 마을을 멈추지 않고 기다렸다 같은 질문을 다시 보낸다. 기다림은 기록·비용 없음."""
    records = []
    client = SeqClient([rate_limited(), rate_limited(), '{"action": "fish", "amount": 5, "reason": "r"}'])
    c, slept = sleepy_caller(client, records)
    reply = c.ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data["amount"] == 5 and reply.calls == 1
    assert slept == [llm.RATE_LIMIT_DEFAULT_WAIT] * 2
    assert client.calls[0] == client.calls[1] == client.calls[2]
    assert len(records) == 1 and records[0].parse_error is None
    assert (c.rate_limit_waits, c.rate_limit_wait_s) == (2, 2 * llm.RATE_LIMIT_DEFAULT_WAIT)


@pytest.mark.parametrize(("header", "expected"), [("7", 7.0), ("0", 1.0), ("9999", llm.RATE_LIMIT_MAX_WAIT),
                                                  ("내일", llm.RATE_LIMIT_DEFAULT_WAIT)])
def test_rate_limit_follows_retry_after_within_bounds(header, expected):
    client = SeqClient([rate_limited(headers={"retry-after": header}), '{"action": "fish", "amount": 1, "reason": "r"}'])
    c, slept = sleepy_caller(client)
    c.ask_json([{"role": "user", "content": "q"}], model="m")
    assert slept == [expected]


def test_rate_limit_gives_up_after_max_waits():
    client = SeqClient([rate_limited()] * (llm.RATE_LIMIT_MAX_TRIES + 1))
    c, slept = sleepy_caller(client)
    with pytest.raises(llm.LLMUnavailable, match="429"):
        c.ask_json([{"role": "user", "content": "q"}], model="m")
    assert len(slept) == llm.RATE_LIMIT_MAX_TRIES
    assert len(client.calls) == llm.RATE_LIMIT_MAX_TRIES + 1


def test_out_of_quota_429_stops_without_waiting():
    client = SeqClient([rate_limited(QUOTA)])
    c, slept = sleepy_caller(client)
    with pytest.raises(llm.LLMUnavailable, match="크레딧"):
        c.ask_json([{"role": "user", "content": "q"}], model="m")
    assert slept == [] and len(client.calls) == 1


def test_rate_limit_waits_do_not_use_up_connection_retry():
    """429 기다림과 연결 끊김 재시도는 따로 센다: 429 뒤 연결이 한 번 끊겨도 아직 멈추지 않는다."""
    client = SeqClient([rate_limited(), conn_error(), '{"action": "fish", "amount": 2, "reason": "r"}'])
    c, _ = sleepy_caller(client)
    assert c.ask_json([{"role": "user", "content": "q"}], model="m").data["amount"] == 2


def test_missing_model_error_is_not_retried():
    response = SimpleNamespace(request=None, status_code=404, headers={})
    client = SeqClient([NotFoundError("model not found", response=response, body=None)])
    with pytest.raises(llm.LLMUnavailable):
        caller(client).ask_json([{"role": "user", "content": "q"}], model="m")
    assert len(client.calls) == 1


# ---------------------------------------------------------------- 비용


def test_local_calls_cost_nothing():
    assert llm.estimate_cost("http://localhost:11434/v1", "qwen2.5:7b", 1000, 1000) == 0.0


def test_cost_meter_stops_when_over_cap():
    meter = llm.CostMeter(1.0)
    meter.add(0.6)
    meter.add(0.4)  # 상한과 같으면 아직 괜찮다
    with pytest.raises(llm.CostCapExceeded):
        meter.add(0.01)


def test_cost_meter_without_cap_never_stops():
    meter = llm.CostMeter(None)
    meter.add(1000.0)
    assert meter.total_usd == 1000.0


# ---------------------------------------------------------------- 시작 전 점검


def test_check_ollama_passes_when_all_models_exist():
    llm.check_ollama("http://localhost:11434/v1", ["qwen2.5:7b", "gemma3:4b", "qwen2.5:7b"],
                     client=SeqClient([], models=("qwen2.5:7b", "gemma3:4b", "x")))


def test_check_ollama_names_missing_model():
    with pytest.raises(llm.LLMUnavailable, match="gemma3:4b"):
        llm.check_ollama("http://localhost:11434/v1", ["qwen2.5:7b", "gemma3:4b"],
                         client=SeqClient([], models=("qwen2.5:7b",)))


def test_check_ollama_explains_server_down():
    with pytest.raises(llm.LLMUnavailable, match="WSL"):
        llm.check_ollama("http://localhost:11434/v1", ["qwen2.5:7b"], client=SeqClient([], models=conn_error()))


# ---------------------------------------------------------------- 유료 관문 (P9 준비 ④)

PAID_URL = "https://openrouter.ai/api/v1"
PAID_MODEL = "openai/gpt-6-luna"
FAKE_KEY = "sk-or-v1-abcdef0123456789"


def test_chat_paid_needs_allow_paid():
    client = FakeClient()
    with pytest.raises(llm.PaidCallNotAllowed, match="--paid"):
        llm.chat([{"role": "user", "content": "hi"}], model=PAID_MODEL, base_url=PAID_URL, client=client)
    assert client.calls == []


def test_chat_paid_refuses_model_not_in_price_table():
    client = FakeClient()
    with pytest.raises(llm.PaidCallNotAllowed, match="가격표"):
        llm.chat([{"role": "user", "content": "hi"}], model="some/unknown-model", base_url=PAID_URL,
                 client=client, allow_paid=True)
    assert client.calls == []


def test_chat_paid_sends_reasoning_off_and_reads_cost():
    usage = SimpleNamespace(
        prompt_tokens=1000, completion_tokens=100,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
        model_extra={"cost": 0.00015},
    )
    client = FakeClient(usage=usage)
    result = llm.chat([{"role": "user", "content": "hi"}], model=PAID_MODEL, base_url=PAID_URL,
                      client=client, allow_paid=True)

    assert client.calls[0]["extra_body"] == {"reasoning": {"effort": "none"}}
    assert result.reasoning_tokens == 0
    assert result.billed_usd == pytest.approx(0.00015)


def test_chat_paid_reports_reasoning_tokens_when_not_turned_off():
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=500,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=420))
    result = llm.chat([{"role": "user", "content": "hi"}], model=PAID_MODEL, base_url=PAID_URL,
                      client=FakeClient(usage=usage), allow_paid=True)
    assert result.reasoning_tokens == 420
    assert result.billed_usd is None


def test_chat_paid_sends_the_reasoning_level_it_is_given():
    """2026-12-21 상황 1 본 판(s1c): Sonnet 5.5·Gemini 3.1 Pro는 끌 수 없어 여섯 모델 모두 "low"."""
    client = FakeClient()
    llm.chat([{"role": "user", "content": "hi"}], model=PAID_MODEL, base_url=PAID_URL,
             client=client, allow_paid=True, reasoning_effort="low")
    assert client.calls[0]["extra_body"] == {"reasoning": {"effort": "low"}}


def test_caller_passes_its_reasoning_level_to_every_call():
    client = FakeClient()
    llm.LLMCaller(PAID_URL, meter=llm.CostMeter(1.0), client=client, allow_paid=True,
                  reasoning_effort="low").ask_json([{"role": "user", "content": "q"}], model=PAID_MODEL)
    assert client.calls[0]["extra_body"] == {"reasoning": {"effort": "low"}}


def test_local_chat_sends_no_reasoning_setting():
    client = FakeClient()
    llm.chat([{"role": "user", "content": "hi"}], client=client)
    assert "extra_body" not in client.calls[0]


def test_price_table_cost():
    # luna: 입력 0.10 · 출력 0.50 USD / 100만 토큰
    assert llm.estimate_cost(PAID_URL, PAID_MODEL, 1_000_000, 0) == pytest.approx(0.10)
    assert llm.estimate_cost(PAID_URL, PAID_MODEL, 2000, 200) == pytest.approx(0.0003)
    assert llm.estimate_cost(PAID_URL, "x-ai/grok-4.3", 1_000_000, 1_000_000) == pytest.approx(3.75)


def test_price_table_has_the_experiment_models():
    assert set(llm.PRICES) == {
        "openai/gpt-6-luna", "anthropic/claude-haiku-5.5", "google/gemini-3.1-flash-lite",
        "x-ai/grok-4.3", "qwen/qwen3.8-flash",
        "anthropic/claude-sonnet-5.5", "openai/gpt-6-sol", "google/gemini-3.1-pro-preview",
    }
    assert llm.PRICES["google/gemini-3.1-pro-preview"] == (2.00, 12.00)


def test_unknown_paid_model_cost_cannot_be_counted():
    with pytest.raises(llm.PaidCallNotAllowed):
        llm.estimate_cost(PAID_URL, "some/unknown-model", 10, 10)


def test_caller_paid_needs_allow_paid_and_cost_cap():
    with pytest.raises(llm.PaidCallNotAllowed, match="--paid"):
        llm.LLMCaller(PAID_URL, meter=llm.CostMeter(3.0), client=FakeClient())
    with pytest.raises(llm.PaidCallNotAllowed, match="상한"):
        llm.LLMCaller(PAID_URL, allow_paid=True, client=FakeClient())
    llm.LLMCaller(PAID_URL, allow_paid=True, meter=llm.CostMeter(3.0), client=FakeClient())  # 세 관문 통과


def test_caller_paid_counts_cost_and_records_extra_fields():
    usage = SimpleNamespace(prompt_tokens=2000, completion_tokens=200,
                            completion_tokens_details=SimpleNamespace(reasoning_tokens=0), model_extra={"cost": 0.0003})
    records = []
    meter = llm.CostMeter(3.0)
    caller = llm.LLMCaller(PAID_URL, allow_paid=True, meter=meter, record=records.append,
                           client=FakeClient(text='{"a": 1}', usage=usage))
    reply = caller.ask_json([{"role": "user", "content": "hi"}], model=PAID_MODEL)

    assert reply.data == {"a": 1}
    assert meter.total_usd == pytest.approx(0.0003)
    assert records[0].cost_usd == pytest.approx(0.0003)
    assert records[0].billed_usd == pytest.approx(0.0003)
    assert records[0].reasoning_tokens == 0


def test_caller_paid_stops_at_cost_cap():
    usage = SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0)
    caller = llm.LLMCaller(PAID_URL, allow_paid=True, meter=llm.CostMeter(0.15),
                           client=FakeClient(text='{"a": 1}', usage=usage))
    caller.ask_json([{"role": "user", "content": "hi"}], model=PAID_MODEL)  # 0.10
    with pytest.raises(llm.CostCapExceeded):
        caller.ask_json([{"role": "user", "content": "hi"}], model=PAID_MODEL)  # 0.20 > 0.15


def test_ping_paid_with_unknown_model_is_refused_before_calling(capsys):
    assert llm.main(["--ping", "--paid", "--model", "some/unknown-model"]) == 2
    assert "가격표" in capsys.readouterr().err


# ---------------------------------------------------------------- 키 읽기


def test_load_api_key_reads_only_that_line(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "# 주석\nOTHER=nope\n\nexport OPENROUTER_API_KEY = \"" + FAKE_KEY + "\"\n", encoding="utf-8"
    )
    assert llm.load_api_key(env) == FAKE_KEY
    assert "OPENROUTER_API_KEY" not in __import__("os").environ  # 환경에 풀지 않는다


def test_load_api_key_prefers_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-from-env-123456")
    assert llm.load_api_key(tmp_path / "없음.env") == "sk-from-env-123456"


def test_load_api_key_missing_says_name_not_value(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=\n", encoding="utf-8")
    with pytest.raises(llm.PaidCallNotAllowed, match="OPENROUTER_API_KEY"):
        llm.load_api_key(env)


def test_redact_hides_key_shapes():
    text = f"Incorrect API key provided: {FAKE_KEY}."
    assert FAKE_KEY not in llm.redact(text)
    assert "sk-***" in llm.redact(text)


def test_caller_error_message_never_contains_key():
    response = SimpleNamespace(request=None, status_code=401, headers={})
    client = SeqClient([NotFoundError(f"bad key {FAKE_KEY}", response=response, body=None)])
    caller = llm.LLMCaller(PAID_URL, allow_paid=True, meter=llm.CostMeter(3.0), client=client)
    with pytest.raises(llm.LLMUnavailable) as info:
        caller.ask_json([{"role": "user", "content": "hi"}], model=PAID_MODEL)
    assert FAKE_KEY not in str(info.value)


# ---------------------------------------------------------------- 답 길이 상한 (2026-12-14)


def test_chat_sends_max_tokens_only_when_given_and_reads_length_stop():
    client = SeqClient([("{", "length"), "{}"])
    cut = llm.chat([{"role": "user", "content": "q"}], model="m", client=client, max_tokens=2048)
    assert client.calls[0]["max_tokens"] == 2048 and cut.truncated
    whole = llm.chat([{"role": "user", "content": "q"}], model="m", client=client)
    assert "max_tokens" not in client.calls[1] and not whole.truncated


def test_caller_passes_its_max_tokens_to_every_call():
    client = SeqClient(['{"a": 1}'])
    llm.LLMCaller(client=client, max_tokens=2048).ask_json([{"role": "user", "content": "q"}], model="m")
    assert client.calls[0]["max_tokens"] == 2048


def test_truncated_answer_is_asked_again_without_the_broken_text():
    """P10 연습 판: luna가 정상 JSON 뒤로 65,536토큰을 이어 씀. 잘린 글을 붙이지 않고 같은 질문만 다시."""
    records = []
    client = SeqClient([('{"action": "say"', "length"), '{"action": "say", "message": "m"}'])
    reply = caller(client, records).ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data == {"action": "say", "message": "m"} and reply.calls == 2
    assert client.calls[1]["messages"] == client.calls[0]["messages"]
    assert records[0].parse_error.startswith(llm.TRUNCATED) and records[1].parse_error is None


def test_truncated_answer_is_not_trusted_even_if_it_reads_as_json():
    """P10 6일째: 정상 JSON 뒤에 빈칸만 6만 토큰 → 읽히긴 했다. 잘린 답은 그래도 쓰지 않는다."""
    client = SeqClient([('{"action": "rest"}' + " " * 50, "length"), '{"action": "fish"}'])
    reply = caller(client).ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data == {"action": "fish"}


def test_truncated_twice_becomes_do_nothing_and_is_countable():
    records = []
    client = SeqClient([("{", "length"), ("{", "length")])
    reply = caller(client, records).ask_json([{"role": "user", "content": "q"}], model="m")
    assert reply.data is None and llm.TRUNCATED in reply.parse_error
    assert all(r.parse_error.startswith(llm.TRUNCATED) for r in records)


def test_max_tokens_is_in_winter_configs_only_not_in_p9():
    """겨울 마을(P10~)만 상한 2048. P9를 같은 조건으로 다시 돌릴 수 있게 base_v1·base에는 없다."""
    from pondvillage.experiment import load_experiment, village_config
    from pondvillage.world import load_config

    assert load_config("configs/winter.yaml").llm.max_tokens == 2048
    assert load_config("configs/base_v1.yaml").llm.max_tokens is None
    assert load_config("configs/base.yaml").llm.max_tokens is None
    for path, expected in (("configs/p10_try.yaml", 2048), ("configs/p9_mixed.yaml", None)):
        exp = load_experiment(path)
        cfg = village_config(exp.base_raw, exp.villages[0], exp.llm)
        assert cfg.llm.max_tokens == expected, path


def test_reasoning_level_is_low_only_in_s1c_and_bad_values_are_refused():
    """s1c만 생각하기 low. 그 전 설정은 모두 끔(none)이라 예전 판을 같은 조건으로 다시 돌릴 수 있다."""
    from pondvillage.experiment import load_experiment, village_config
    from pondvillage.world import ConfigError, config_from_dict, load_config

    assert load_config("configs/s1_mishap.yaml").llm.reasoning_effort == "none"
    for name, effort in (("configs/s1_small.yaml", "none"), ("configs/s1c_main.yaml", "low")):
        exp = load_experiment(name)
        for v in exp.villages:
            assert village_config(exp.base_raw, v, exp.llm).llm.reasoning_effort == effort, name
    raw = dict(load_experiment("configs/s1c_main.yaml").base_raw)
    raw["llm"] = {**raw["llm"], "reasoning_effort": "lots"}
    with pytest.raises(ConfigError):
        config_from_dict(raw)
