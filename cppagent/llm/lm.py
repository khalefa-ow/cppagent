"""LM: the one wrapper over LiteLLM; every model call in the framework goes through it.

Best-of-N (n>1) is n separate requests, since many providers (e.g. Anthropic) have no `n`.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import litellm
from pydantic import BaseModel, ValidationError

from cppagent.llm.signatures import Prediction
from cppagent.llm.structured import parse_structured, schema_instructions
from cppagent.trace.events import (
    CacheHitEvent,
    CacheMissEvent,
    CacheStoreEvent,
    LLMAttempt,
    LLMErrorEvent,
    LLMRequestEvent,
    LLMResponseEvent,
)

if TYPE_CHECKING:
    from cppagent.cache.base import Cache
    from cppagent.llm.gate import LLMGate
    from cppagent.trace.tracer import Tracer

TRANSIENT_RETRIES = 3
"""Extra tries of a completion that failed with a transient provider error."""

TRANSIENT_BACKOFF_S = 2.0
"""Wait before the first retry; doubled for each further one (2, 4, 8 s)."""

MAX_CONTINUATIONS = 3
"""Times a plain-text answer cut off at the output limit is continued (finish_reason "length")."""

CONTINUE_PROMPT = (
    "Your previous reply was cut off at the output limit. Continue it exactly where it stopped: "
    "output only the rest, starting with the next character, without repeating anything and "
    "without any preamble or code fence."
)

TRUNCATED = "length"
"""The finish_reason of an answer cut off at the model's output-token limit."""

_TRANSIENT = ("InternalServerError", "APIConnectionError", "Timeout", "RateLimitError", "ServiceUnavailableError")


def _is_transient(exc: Exception) -> bool:
    """The provider failed or was unreachable; a bad request or bad credentials fail every time."""
    kinds = tuple(k for k in (getattr(litellm, n, None) for n in _TRANSIENT) if isinstance(k, type))
    return isinstance(exc, kinds) and not isinstance(exc, (litellm.BadRequestError, litellm.AuthenticationError))


class LMOutputError(RuntimeError):
    """Structured output still fails to parse after the one repair retry."""


class LMOutputTruncated(LMOutputError):
    """A structured answer was cut off at the model's output limit (finish_reason "length"):
    no repair retry is made, since asking again for the same answer runs into the same limit.
    Callers that can, ask for the output in smaller parts (modules/split_output.py)."""


@dataclass(slots=True)
class _TraceCtx:
    """Where and how one candidate's llm.* events are emitted."""

    tracer: "Tracer | None"
    run_id: str
    task_id: str | None
    role: str
    candidate_index: int = 0


@dataclass(slots=True)
class _Answer:
    text: str
    usage: dict[str, int]
    used_rf: bool = False
    latency_ms: float = 0.0
    cached: bool = False
    tool_calls: list[dict[str, str]] = field(default_factory=list)
    original: str | None = None
    """The model's text when the gate edited it."""
    finish_reason: str | None = None


class CachedCompletion(BaseModel):
    """One stored model answer (see LM's `cache`)."""

    text: str
    usage: dict[str, int] = {}
    tool_calls: list[dict[str, str]] = []
    """Native tool calls of a chat() answer, as {id, name, arguments} (arguments: the raw JSON text)."""
    finish_reason: str | None = None


class ToolCall(BaseModel):
    """One tool call; `arguments` is the model's raw JSON text, which may not parse."""

    id: str
    name: str
    arguments: str = "{}"

    def as_message_part(self) -> dict[str, Any]:
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}}


class ChatTurn(BaseModel):
    """One chat() answer: the text and the tool calls the model made."""

    text: str = ""
    tool_calls: list[ToolCall] = []
    usage: dict[str, int] = {}
    cached: bool = False
    finish_reason: str | None = None
    """"length" when the turn was cut off at the output limit (its tool-call arguments may be partial)."""

    @property
    def truncated(self) -> bool:
        return self.finish_reason == TRUNCATED

    def as_message(self) -> dict[str, Any]:
        """The assistant message to append (content None when there are only tool calls, as OpenAI does)."""
        message: dict[str, Any] = {"role": "assistant", "content": self.text or (None if self.tool_calls else "")}
        if self.tool_calls:
            message["tool_calls"] = [c.as_message_part() for c in self.tool_calls]
        return message


def output_token_limit(model: str) -> int | None:
    """The model's largest allowed output in tokens (LiteLLM's model table: 8192 for
    deepseek/deepseek-chat, whose default without max_tokens is lower), or None when unknown."""
    try:
        limit = litellm.get_model_info(model).get("max_output_tokens")
    except Exception:  # not in LiteLLM's table: leave the provider's default
        return None
    return int(limit) if isinstance(limit, int) and limit > 0 else None


def _merge_usage(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: a.get(k, 0) + b.get(k, 0) for k in {*a, *b}}


def _digest(value: Any, length: int) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:length]


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


class LM:
    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        trace_content: bool = True,
        gate: "LLMGate | None" = None,
        cache: "Cache | None" = None,
        **extra_params: Any,
    ):
        """trace_content=False keeps prompts and output (project source) out of traces.
        gate (llm/gate.py) may edit or abort every request and response; traces record what
        was really sent and used. cache replays an answer for an identical request (model,
        parameters, messages after gate edits, schema, candidate, attempt), traced cached=True."""
        self.model = model
        self.gate = gate
        self.cache = cache
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.trace_content = trace_content
        self.extra_params = extra_params
        self._response_format_rejected = False
        self._temperature_rejected = False

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        response_model: type[BaseModel] | None = None,
        n: int = 1,
        tracer: "Tracer | None" = None,
        run_id: str = "",
        task_id: str | None = None,
        role: str = "",
    ) -> Prediction | list[Prediction]:
        if response_model is not None:
            messages = [*messages, {"role": "user", "content": schema_instructions(response_model)}]
        request_ctx = _TraceCtx(tracer=tracer, run_id=run_id, task_id=task_id, role=role)
        messages, prompt_hash = self._request(messages, request_ctx, "initial", n=n)

        predictions: list[Prediction] = []
        failures: list[LMOutputError] = []
        for i in range(n):
            ctx = replace(request_ctx, candidate_index=i)
            answer = self._answer(messages, response_model, ctx, "initial")
            output: Any = answer.text
            error: Exception | None = None
            if response_model is not None:
                try:
                    output = parse_structured(answer.text, response_model)
                except (ValueError, ValidationError) as exc:
                    error = exc
            self._emit_response(ctx, "initial", answer, error is None)
            usage, text = answer.usage, answer.text
            if response_model is None and answer.finish_reason == TRUNCATED:
                answer = self._continue(messages, answer, ctx, prompt_hash)
                output = text = answer.text
                usage = answer.usage
            elif error is not None and answer.finish_reason == TRUNCATED:
                cut = LMOutputTruncated(f"the answer was cut off at the output limit ({usage.get('completion_tokens', '?')} tokens)")
                self._emit_error(ctx, "initial", "truncated", cut, recovered=False)
                if n == 1:
                    raise cut
                failures.append(cut)  # one cut-off candidate of several is dropped
                continue
            if error is not None:
                self._emit_error(ctx, "initial", "parse", error, recovered=True)
                try:
                    output, text, repair_usage = self._repair(messages, text, response_model, ctx, prompt_hash)
                except LMOutputError as exc:
                    if n == 1:
                        raise
                    failures.append(exc)  # one unparseable candidate of several is dropped
                    continue
                usage = _merge_usage(usage, repair_usage)
            predictions.append(Prediction(output=output, raw_response=text, usage=usage, finish_reason=answer.finish_reason))

        if not predictions:  # every candidate cut off: say so, so the caller can split the output
            raise next((f for f in failures if isinstance(f, LMOutputTruncated)), failures[-1])
        return predictions if n > 1 else predictions[0]

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tracer: "Tracer | None" = None,
        run_id: str = "",
        task_id: str | None = None,
        role: str = "",
    ) -> ChatTurn:
        """One turn of a tool-calling conversation. `tools` are OpenAI-style function schemas;
        messages may hold assistant `tool_calls` and `tool` results (see ChatTurn.as_message).
        Same gate (text only), cache and events as complete(), but no structured output."""
        ctx = _TraceCtx(tracer=tracer, run_id=run_id, task_id=task_id, role=role)
        tool_names = [t["function"]["name"] for t in tools or []] or None
        messages, _ = self._request(messages, ctx, "initial", tool_names=tool_names)
        answer = self._answer(messages, None, ctx, "initial", tools)
        self._emit_response(ctx, "initial", answer, True)
        return ChatTurn(
            text=answer.text,
            tool_calls=[ToolCall(**c) for c in answer.tool_calls],
            usage=answer.usage,
            cached=answer.cached,
            finish_reason=answer.finish_reason,
        )

    def _continue(self, messages: list[dict[str, Any]], answer: _Answer, ctx: _TraceCtx, prompt_hash: str) -> _Answer:
        """A plain-text answer cut off at the output limit, continued up to MAX_CONTINUATIONS
        times: the text so far goes back as the assistant turn and the model is asked for the
        rest. Returns the joined answer (usage summed; finish_reason that of the last piece)."""
        text, usage, reason = answer.text, dict(answer.usage), answer.finish_reason
        for _ in range(MAX_CONTINUATIONS):
            if reason != TRUNCATED:
                break
            appended = [{"role": "assistant", "content": text}, {"role": "user", "content": CONTINUE_PROMPT}]
            full, _ = self._request([*messages, *appended], ctx, "continuation", prompt_hash=prompt_hash, sent_before=messages)
            piece = self._answer(full, None, ctx, "continuation")
            self._emit_response(ctx, "continuation", piece, True)
            text, usage, reason = text + piece.text, _merge_usage(usage, piece.usage), piece.finish_reason
        return _Answer(text, usage, latency_ms=answer.latency_ms, cached=answer.cached, finish_reason=reason)

    def _request(
        self,
        messages: list[dict[str, Any]],
        ctx: _TraceCtx,
        attempt: LLMAttempt,
        *,
        n: int = 1,
        prompt_hash: str | None = None,
        sent_before: list[dict[str, Any]] | None = None,
        tool_names: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        """Gate review of a request, then its llm.request event; returns (messages to send,
        prompt hash). The initial request is shared by all n candidates; a parse_repair keeps
        the initial hash and traces only what it appended to `sent_before`."""
        initial = attempt == "initial"
        edited = False
        if self.gate is not None:
            meta = {"run_id": ctx.run_id, "task_id": ctx.task_id, "role": ctx.role, "model": self.model, "attempt": attempt}
            meta |= {"n": n} if initial else {"candidate_index": ctx.candidate_index}
            reviewed = self.gate.review_request(messages, meta)
            edited, messages = reviewed != messages, reviewed
        prompt_hash = prompt_hash or _digest(messages, 16)
        traced = messages
        if sent_before is not None and messages[: len(sent_before)] == sent_before:
            traced = messages[len(sent_before) :]
        self._emit(
            ctx,
            LLMRequestEvent,
            n=n,
            prompt_hash=prompt_hash,
            attempt=attempt,
            candidate_index=None if initial else ctx.candidate_index,
            edited=edited,
            messages=list(traced) if self.trace_content else None,
            tools=tool_names,
        )
        return messages, prompt_hash

    def _repair(
        self, messages: list[dict[str, str]], raw_text: str, response_model: type[BaseModel], ctx: _TraceCtx, prompt_hash: str
    ) -> tuple[Any, str, dict[str, int]]:
        """One schema-repair retry: shows the model its unparseable reply and asks again."""
        retry = "That response failed schema validation. Reply again with ONLY valid JSON matching the schema — no markdown, no commentary."
        appended = [{"role": "assistant", "content": raw_text}, {"role": "user", "content": retry}]
        full, _ = self._request([*messages, *appended], ctx, "parse_repair", prompt_hash=prompt_hash, sent_before=messages)
        answer = self._answer(full, response_model, ctx, "parse_repair")
        try:
            output = parse_structured(answer.text, response_model)
        except (ValueError, ValidationError) as exc:
            self._emit_response(ctx, "parse_repair", answer, False)
            self._emit_error(ctx, "parse_repair", "parse", exc, recovered=False)
            raise LMOutputError(f"structured output failed to parse after repair retry: {exc}") from exc
        self._emit_response(ctx, "parse_repair", answer, True)
        return output, answer.text, answer.usage

    def _cache_key(
        self,
        messages: list[dict[str, Any]],
        response_model: type[BaseModel] | None,
        ctx: _TraceCtx,
        attempt: LLMAttempt,
        tools: list[dict[str, Any]] | None = None,
    ) -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "params": self.extra_params,
            "messages": messages,
            "schema": response_model.model_json_schema() if response_model is not None else None,
            "candidate": ctx.candidate_index,
            "attempt": attempt,
        }
        if tools:  # only when present, so keys of plain completions stay what they were
            payload["tools"] = tools
        return f"llm:{_digest(payload, 32)}"

    def _answer(self, messages, response_model, ctx: _TraceCtx, attempt: LLMAttempt, tools=None) -> _Answer:
        """One completion through the answer cache, then the gate's review of its text."""
        answer = None
        if self.cache is not None:
            key = self._cache_key(messages, response_model, ctx, attempt, tools)
            hit = self.cache.get(key, CachedCompletion)
            self._emit_cache(ctx, CacheHitEvent if hit else CacheMissEvent, key)
            if hit is not None:
                answer = _Answer(
                    hit.text, dict(hit.usage), cached=True, tool_calls=[dict(c) for c in hit.tool_calls], finish_reason=hit.finish_reason
                )
        if answer is None:
            answer = self._call_once(messages, response_model, ctx, attempt, tools)
            if self.cache is not None:
                self.cache.set(
                    key,
                    CachedCompletion(text=answer.text, usage=answer.usage, tool_calls=answer.tool_calls, finish_reason=answer.finish_reason),
                )
                self._emit_cache(ctx, CacheStoreEvent, key)
        if self.gate is not None:
            meta = {"run_id": ctx.run_id, "task_id": ctx.task_id, "role": ctx.role, "model": self.model}
            meta |= {"candidate_index": ctx.candidate_index, "attempt": attempt, "usage": answer.usage}
            meta |= {"latency_ms": answer.latency_ms, "cached": answer.cached}
            reviewed = self.gate.review_response(messages, answer.text, meta)
            if reviewed != answer.text:
                answer.original, answer.text = answer.text, reviewed
        return answer

    def _emit_cache(self, ctx: _TraceCtx, event_type, key: str) -> None:
        if ctx.tracer is not None:
            ctx.tracer.emit(event_type(task_id=ctx.task_id, scope="llm", key=key))

    def _completion(self, kwargs: dict[str, Any], **extra: Any) -> Any:
        """litellm.completion, dropping `temperature` for good if the model refuses it
        (e.g. reasoning models that only accept temperature=1)."""
        try:
            return litellm.completion(**kwargs, **extra)
        except litellm.UnsupportedParamsError as exc:
            if "temperature" not in kwargs or "temperature" not in str(exc):
                raise
            self._temperature_rejected = True
            kwargs.pop("temperature")
            return litellm.completion(**kwargs, **extra)

    def _call_once(self, messages, response_model, ctx: _TraceCtx, attempt: LLMAttempt, tools=None) -> _Answer:
        """One logical completion. Every HTTP request is visible in the trace: a rejected
        response_format and each failed try are llm.error events."""
        kwargs: dict[str, Any] = dict(model=self.model, messages=messages)
        if not self._temperature_rejected:
            kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        kwargs.update(self.extra_params)
        if tools:
            kwargs["tools"] = tools

        # response_format is a best-effort hint; the schema message plus parse/repair is the portable net.
        used_rf, response = False, None
        if response_model is not None and not self._response_format_rejected:
            start = time.perf_counter()
            try:
                response, used_rf = self._completion(kwargs, response_format=response_model), True
            except Exception as exc:
                # only a definite "invalid request" disables the hint for good, not a transient failure
                if isinstance(exc, (litellm.BadRequestError, litellm.UnsupportedParamsError, TypeError)):
                    self._response_format_rejected = True
                self._emit_error(ctx, attempt, "response_format", exc, recovered=True, latency_ms=_ms_since(start))
        for retry in range(TRANSIENT_RETRIES + 1):
            if response is not None:
                break
            start = time.perf_counter()
            try:
                response = self._completion(kwargs)
            except Exception as exc:
                transient = _is_transient(exc) and retry < TRANSIENT_RETRIES
                self._emit_error(ctx, attempt, "completion", exc, recovered=transient, latency_ms=_ms_since(start))
                if not transient:
                    raise
                time.sleep(TRANSIENT_BACKOFF_S * (2**retry))
        latency_ms = _ms_since(start)

        choice = response.choices[0]
        message = choice.message
        tool_calls = [
            {"id": c.id or f"call_{i}", "name": c.function.name, "arguments": c.function.arguments or "{}"}
            for i, c in enumerate(getattr(message, "tool_calls", None) or [])
        ]
        raw_usage = getattr(response, "usage", None)
        keys = ("prompt_tokens", "completion_tokens", "total_tokens")
        usage = {k: getattr(raw_usage, k, 0) or 0 for k in keys} if raw_usage is not None else {}
        reason = getattr(choice, "finish_reason", None)
        reason = reason if isinstance(reason, str) else None
        return _Answer(message.content or "", usage, used_rf, latency_ms, tool_calls=tool_calls, finish_reason=reason)

    def _emit(self, ctx: _TraceCtx, event_type, **fields: Any) -> None:
        if ctx.tracer is not None:
            ctx.tracer.emit(event_type(task_id=ctx.task_id, model=self.model, role=ctx.role, **fields))

    def _emit_response(self, ctx: _TraceCtx, attempt: LLMAttempt, answer: _Answer, parse_ok: bool) -> None:
        content = self.trace_content
        self._emit(
            ctx,
            LLMResponseEvent,
            candidate_index=ctx.candidate_index,
            attempt=attempt,
            latency_ms=answer.latency_ms,
            usage=answer.usage,
            parse_ok=parse_ok,
            response_format=answer.used_rf,
            response_text=answer.text if content else None,
            edited=answer.original is not None,
            cached=answer.cached,
            original_response_text=answer.original if content else None,
            tool_calls=answer.tool_calls if answer.tool_calls and content else None,
            finish_reason=answer.finish_reason,
        )

    def _emit_error(self, ctx, attempt, stage: str, exc: BaseException, *, recovered: bool, latency_ms=None) -> None:
        self._emit(
            ctx,
            LLMErrorEvent,
            candidate_index=ctx.candidate_index,
            attempt=attempt,
            stage=stage,
            error_type=type(exc).__name__,
            error=str(exc)[:2000],
            recovered=recovered,
            latency_ms=latency_ms,
        )
