"""Ready-made LLM callables.

cetana itself has no provider dependency: an LLM is any callable
``(prompt) -> str``, so any client can be wrapped in three lines. This
module saves you those lines for the Anthropic SDK::

    pip install "cetana[anthropic]"

    from cetana import BDIAgent
    from cetana.llms import anthropic_llm

    agent = BDIAgent("Feed the household dinner", anthropic_llm(), actions)

For any other provider, write the callable yourself (see the README).
"""

from __future__ import annotations

from typing import Any, Callable, Coroutine, Dict, Optional

from .deliberation import DeliberationError

DEFAULT_MODEL = "claude-opus-5-5"
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _request(
    model: str,
    max_tokens: int,
    system: Optional[str],
    refusal_fallback: bool,
    params: Dict[str, Any],
    prompt: str,
) -> Dict[str, Any]:
    request: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        **params,
    }
    if system is not None:
        request["system"] = system
    if refusal_fallback:
        # The fallbacks parameter is rejected without this beta header, so
        # add it to any betas the caller passed rather than only by default.
        betas = list(request.get("betas") or [])
        if _FALLBACK_BETA not in betas:
            betas.append(_FALLBACK_BETA)
        request["betas"] = betas
        request.setdefault("fallbacks", "default")
    return request


def _text(message: Any) -> str:
    """The reply's text, or a DeliberationError saying why there is none."""
    if message.stop_reason == "refusal":
        details = getattr(message, "stop_details", None)
        category = getattr(details, "category", None)
        raise DeliberationError(
            "the model declined the request"
            + (f" (category: {category})" if category else "")
        )
    if message.stop_reason == "max_tokens":
        raise DeliberationError(
            "the model's reply was cut off at max_tokens; raise max_tokens"
        )
    return "".join(block.text for block in message.content if block.type == "text")


def anthropic_llm(
    model: str = DEFAULT_MODEL,
    *,
    client: Any = None,
    max_tokens: int = 16000,
    system: Optional[str] = None,
    refusal_fallback: bool = True,
    **params: Any,
) -> Callable[[str], str]:
    """An LLM callable backed by the Anthropic SDK.

    Args:
        model: The Claude model id.
        client: An ``anthropic.Anthropic`` client. By default one is created,
            which reads its credentials from the environment.
        max_tokens: Ceiling on each reply.
        system: Optional system prompt.
        refusal_fallback: Let the API re-run a request the model declines on
            a fallback model (the ``fallbacks="default"`` beta). Set False on
            platforms without server-side fallbacks, such as Amazon Bedrock,
            Vertex AI and Microsoft Foundry.
        **params: Passed through to ``messages.create`` (for example
            ``output_config={"effort": "low"}``).

    A declined or cut-off reply raises ``DeliberationError``.
    """
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    create = client.beta.messages.create if refusal_fallback else client.messages.create

    def llm(prompt: str) -> str:
        return _text(
            create(
                **_request(model, max_tokens, system, refusal_fallback, params, prompt)
            )
        )

    return llm


def async_anthropic_llm(
    model: str = DEFAULT_MODEL,
    *,
    client: Any = None,
    max_tokens: int = 16000,
    system: Optional[str] = None,
    refusal_fallback: bool = True,
    **params: Any,
) -> Callable[[str], Coroutine[Any, Any, str]]:
    """``anthropic_llm`` for ``anthropic.AsyncAnthropic``; use it with
    ``agent.astep()`` / ``agent.arun()``."""
    if client is None:
        import anthropic

        client = anthropic.AsyncAnthropic()
    create = client.beta.messages.create if refusal_fallback else client.messages.create

    async def llm(prompt: str) -> str:
        return _text(
            await create(
                **_request(model, max_tokens, system, refusal_fallback, params, prompt)
            )
        )

    return llm
