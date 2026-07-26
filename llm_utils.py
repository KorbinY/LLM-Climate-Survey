from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMResult:
    text: str
    completed: bool
    provider: str


def infer_provider(model: str) -> str:
    name = model.lower()
    if "claude" in name:
        return "anthropic"
    if "gemini" in name:
        return "gemini"
    if "deepseek" in name:
        return "deepseek"
    if "baichuan" in name:
        return "baichuan"
    if "gpt" in name and "gpt-oss" not in name:
        return "openai"
    return "local"


def _environment_api_key(provider: str) -> str:
    variable_names = {
        "openai": ("OPENAI_API_KEY", "API_KEY"),
        "anthropic": ("ANTHROPIC_API_KEY", "API_KEY"),
        "gemini": ("GEMINI_API_KEY",),
        "deepseek": ("DEEPSEEK_API_KEY",),
        "baichuan": ("BAICHUAN_API_KEY",),
        "local": ("LOCAL_LLM_API_KEY",),
    }
    for variable_name in variable_names[provider]:
        value = os.getenv(variable_name, "").strip()
        if value:
            return value
    return "EMPTY" if provider == "local" else ""


def _call_openai_compatible(
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    provider: str,
    api_key: str,
    base_url: Optional[str],
) -> LLMResult:
    from openai import OpenAI

    default_urls = {
        "deepseek": "https://api.deepseek.com",
        "baichuan": "https://api.baichuan-ai.com/v1",
        "local": "http://localhost:8100/v1",
    }
    endpoint = base_url or default_urls.get(provider)
    client = (
        OpenAI(api_key=api_key, base_url=endpoint)
        if endpoint
        else OpenAI(api_key=api_key)
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    choice = response.choices[0]
    text = choice.message.content or ""
    finish_reason = str(choice.finish_reason or "").lower()
    return LLMResult(
        text=text.strip(),
        completed=finish_reason in {"stop", "end_turn"},
        provider=provider,
    )


def generate(
    *,
    model: str,
    system: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    provider: str = "auto",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    mock: bool = False,
) -> LLMResult:
    provider = infer_provider(model) if provider == "auto" else provider
    if mock:
        text = json.dumps({"Answer": "MOCK", "Confidence": "Medium"})
        return LLMResult(text=text, completed=True, provider="mock")

    key = api_key or _environment_api_key(provider)
    if not key:
        raise RuntimeError(f"Missing API key for provider '{provider}'.")

    if provider in {"openai", "deepseek", "baichuan", "local"}:
        return _call_openai_compatible(
            model,
            system,
            prompt,
            temperature,
            max_tokens,
            provider,
            key,
            base_url,
        )

    if provider == "anthropic":
        import anthropic

        response = anthropic.Anthropic(api_key=key).messages.create(
            model=model,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = "".join(
            getattr(block, "text", "") for block in response.content
        )
        return LLMResult(
            text=text.strip(),
            completed=response.stop_reason in {"end_turn", "stop_sequence"},
            provider=provider,
        )

    if provider == "gemini":
        from google import genai
        from google.genai import types

        response = genai.Client(api_key=key).models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        return LLMResult(
            text=(response.text or "").strip(),
            completed=True,
            provider=provider,
        )

    raise ValueError(f"Unsupported provider: {provider}")

