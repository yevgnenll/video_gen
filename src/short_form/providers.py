"""
여러 LLM 제공자를 단일 인터페이스로 감싸는 어댑터 모듈입니다.

OpenAI Responses API, ChatGPT(Chat Completions), Google Gemini를 순차적으로
호출하여 어느 한 곳에서라도 JSON 스크립트를 성공적으로 받으면 즉시
결과를 반환하도록 설계했습니다.
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Optional

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - 환경에 따라 openai 미설치 가능
    OpenAI = None  # type: ignore

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - 선택적 의존성
    genai = None  # type: ignore
    genai_types = None  # type: ignore


class ProviderConfigurationError(RuntimeError):
    """필수 키나 라이브러리가 없어 Provider를 초기화할 수 없을 때 발생."""


class ProviderGenerationError(RuntimeError):
    """LLM 호출 자체는 성공했으나 결과가 비어 있거나 JSON이 아닐 때 발생."""


class ScriptLLMProvider(ABC):
    """각 LLM 제공자가 구현해야 하는 최소 인터페이스."""

    name: str = "base"

    @abstractmethod
    def configured(self) -> bool:
        """API 키나 라이브러리가 준비됐는지 여부."""

    @abstractmethod
    def generate(
        self,
        *,
        messages: List[Dict[str, Any]],
        constraints_json: str,
        user_prompt: str,
        temperature: float,
        system_prompt: str,
        response_schema: Optional[dict],
    ) -> str:
        """JSON 스크립트 문자열을 반환."""


def _responses_input(system_prompt: str, constraints_json: str, user_prompt: str) -> List[dict]:
    """Responses API 포맷으로 메시지를 변환."""

    def _chunk(text: str) -> dict:
        return {"type": "input_text", "text": text}

    return [
        {"role": "system", "content": [_chunk(system_prompt)]},
        {"role": "user", "content": [_chunk(constraints_json)]},
        {"role": "user", "content": [_chunk(user_prompt)]},
    ]


class OpenAIResponsesProvider(ScriptLLMProvider):
    """OpenAI Responses API(gpt-4.x 계열)를 위한 어댑터."""

    name = "openai"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._model = model or os.getenv("SHORT_FORM_OPENAI_MODEL", "gpt-4o-mini")
        self._client = OpenAI(api_key=self._api_key) if (OpenAI and self._api_key) else None

    def configured(self) -> bool:
        return self._client is not None

    def generate(
        self,
        *,
        messages: List[Dict[str, Any]],
        constraints_json: str,
        user_prompt: str,
        temperature: float,
        system_prompt: str,
        response_schema: Optional[dict],
    ) -> str:
        if not self.configured():
            raise ProviderConfigurationError("OpenAI API 키가 설정되지 않았습니다.")

        response = self._client.responses.create(  # type: ignore[union-attr]
            model=self._model,
            temperature=temperature,
            input=_responses_input(system_prompt, constraints_json, user_prompt),
        )

        texts: List[str] = []
        for block in getattr(response, "output", []):
            for content in getattr(block, "content", []):
                if getattr(content, "type", None) == "output_text":
                    texts.append(getattr(content, "text", ""))

        output = "\n".join(part for part in texts if part).strip()
        if not output:
            raise ProviderGenerationError("OpenAI Responses API가 빈 응답을 반환했습니다.")
        return output


class ChatGPTProvider(ScriptLLMProvider):
    """전통적인 Chat Completions API를 이용한 ChatGPT 어댑터."""

    name = "chatgpt"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self._api_key = api_key or os.getenv("CHATGPT_API_KEY") or os.getenv("OPENAI_API_KEY")
        fallback_model = os.getenv("SHORT_FORM_CHATGPT_MODEL")
        self._model = model or fallback_model or "gpt-4o-mini"
        self._client = OpenAI(api_key=self._api_key) if (OpenAI and self._api_key) else None

    def configured(self) -> bool:
        return self._client is not None

    def generate(
        self,
        *,
        messages: List[Dict[str, Any]],
        constraints_json: str,
        user_prompt: str,
        temperature: float,
        system_prompt: str,
        response_schema: Optional[dict],
    ) -> str:
        if not self.configured():
            raise ProviderConfigurationError("ChatGPT API 키가 설정되지 않았습니다.")

        response = self._client.chat.completions.create(  # type: ignore[union-attr]
            model=self._model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=messages,
        )

        content = (response.choices[0].message.content or "").strip()  # type: ignore[index]
        if not content:
            raise ProviderGenerationError("ChatGPT가 빈 응답을 반환했습니다.")
        return content


class GeminiProvider(ScriptLLMProvider):
    """Google Gemini(generative-language) 어댑터."""

    name = "gemini"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self._api_key = api_key or os.getenv("GEMINI_API_KEY")
        self._api_version = os.getenv("SHORT_FORM_GEMINI_API_VERSION", "v1")
        self._model_list_tried = False
        primary = model or os.getenv("SHORT_FORM_GEMINI_MODEL") or "gemini-1.5-flash"
        fallback_env = os.getenv("SHORT_FORM_GEMINI_FALLBACKS", "gemini-1.5-pro,gemini-1.5-flash-latest")
        extra_candidates = [
            item.strip() for item in fallback_env.split(",") if item.strip()
        ]
        ordered: List[str] = []
        for model_name in [primary, *extra_candidates]:
            ordered.extend(_expand_gemini_models(model_name))
        self._model_candidates = list(dict.fromkeys(ordered))
        http_options = None
        if genai_types is not None:
            http_options = genai_types.HttpOptions(api_version=self._api_version)
        self._client = (
            genai.Client(api_key=self._api_key, http_options=http_options)
            if (genai and self._api_key and http_options)
            else None
        )
        self._use_grounding = (
            os.getenv("SHORT_FORM_GEMINI_USE_GROUNDING", "").lower()
            in {"1", "true", "yes"}
        )

    def configured(self) -> bool:
        return self._client is not None

    def _grounding_tools(self) -> List[Any]:
        """Grounding with Google Search 툴. RAG(웹 검색 기반 보강) 시 사용."""
        if not self._use_grounding or genai_types is None:
            return []
        try:
            tool = genai_types.Tool(google_search=genai_types.GoogleSearch())
            return [tool]
        except Exception:
            return []

    def _extract_model_names(self, payload: Any) -> List[str]:
        """models.list() 응답에서 generateContent 가능한 모델 이름만 추출."""
        items: List[Any] = []
        if isinstance(payload, dict) and "models" in payload:
            items = payload.get("models") or []
        elif hasattr(payload, "models"):
            items = getattr(payload, "models") or []
        else:
            try:
                items = list(payload)
            except TypeError:
                items = []

        names: List[str] = []
        for item in items:
            if isinstance(item, dict):
                name = item.get("name")
                methods = (
                    item.get("supportedGenerationMethods")
                    or item.get("supported_generation_methods")
                    or item.get("supported_actions")
                )
            else:
                name = getattr(item, "name", None)
                methods = (
                    getattr(item, "supported_generation_methods", None)
                    or getattr(item, "supportedGenerationMethods", None)
                    or getattr(item, "supported_actions", None)
                )

            if not name:
                continue
            name = _normalize_gemini_model(str(name))
            if methods and "generateContent" not in methods:
                continue
            names.append(name)
        return names

    def _list_models(self) -> List[str]:
        """Gemini API에서 모델 리스트를 가져와 후보를 확장."""
        if not self._client:
            return []
        try:
            response = self._client.models.list()
        except Exception:
            return []
        return self._extract_model_names(response)

    def _should_try_model_list(self, errors: List[str]) -> bool:
        if self._model_list_tried:
            return False
        if os.getenv("SHORT_FORM_GEMINI_USE_MODEL_LIST", "").lower() in {"1", "true", "yes"}:
            return True
        joined = " ".join(errors).lower()
        return "not_found" in joined or "not found" in joined

    def _generate_with_model(
        self,
        *,
        model: str,
        prompt_parts: List[str],
        temperature: float,
        response_schema: Optional[dict],
    ) -> str:
        config: Dict[str, Any] = {"temperature": temperature}
        tools = self._grounding_tools()
        if tools:
            config["tools"] = tools

        response = self._client.models.generate_content(  # type: ignore[union-attr]
            model=model,
            contents=prompt_parts,
            config=config,
            response_mime_type="application/json",
            response_json_schema=response_schema,
        )
        output_text = getattr(response, "text", "") or ""

        if not output_text.strip():
            raise ProviderGenerationError(f"Gemini 모델 '{model}'이 빈 응답을 반환했습니다.")
        return output_text.strip()

    def generate(
        self,
        *,
        messages: List[Dict[str, Any]],
        constraints_json: str,
        user_prompt: str,
        temperature: float,
        system_prompt: str,
        response_schema: Optional[dict],
    ) -> str:
        if not self.configured():
            raise ProviderConfigurationError("Gemini API 키가 준비되지 않았습니다.")

        prompt_parts = [
            system_prompt,
            "제약조건 JSON:\n" + constraints_json,
            "지침:\n" + user_prompt,
        ]

        delay_normal = max(
            0,
            int(os.getenv("SHORT_FORM_GEMINI_DELAY_BETWEEN_MODELS_SECONDS", "4")),
        )
        delay_on_rate_limit = max(
            delay_normal,
            int(os.getenv("SHORT_FORM_GEMINI_DELAY_ON_RATE_LIMIT_SECONDS", "5")),
        )

        def _delay_after_error(err_msg: str) -> None:
            if "429" in err_msg or "resource_exhausted" in err_msg.lower():
                if delay_on_rate_limit > 0:
                    time.sleep(delay_on_rate_limit)
            elif delay_normal > 0:
                time.sleep(delay_normal)

        errors: List[str] = []

        if os.getenv("SHORT_FORM_GEMINI_USE_MODEL_LIST", "").lower() in {"1", "true", "yes"}:
            self._model_list_tried = True
            listed_models = self._list_models()
            for model_name in listed_models:
                try:
                    return self._generate_with_model(
                        model=model_name,
                        prompt_parts=prompt_parts,
                        temperature=temperature,
                        response_schema=response_schema,
                    )
                except ProviderGenerationError as exc:
                    errors.append(str(exc))
                    _delay_after_error(str(exc))
                except Exception as exc:  # pragma: no cover - API 예외 다양성
                    errors.append(f"{model_name}: {exc}")
                    _delay_after_error(str(exc))

        for model_name in self._model_candidates:
            try:
                return self._generate_with_model(
                    model=model_name,
                    prompt_parts=prompt_parts,
                    temperature=temperature,
                    response_schema=response_schema,
                )
            except ProviderGenerationError as exc:
                errors.append(str(exc))
                _delay_after_error(str(exc))
            except Exception as exc:  # pragma: no cover - API 예외 다양성
                errors.append(f"{model_name}: {exc}")
                _delay_after_error(str(exc))

        if self._should_try_model_list(errors):
            self._model_list_tried = True
            listed_models = self._list_models()
            for model_name in listed_models:
                if model_name in self._model_candidates:
                    continue
                try:
                    return self._generate_with_model(
                        model=model_name,
                        prompt_parts=prompt_parts,
                        temperature=temperature,
                        response_schema=response_schema,
                    )
                except ProviderGenerationError as exc:
                    errors.append(str(exc))
                    _delay_after_error(str(exc))
                except Exception as exc:  # pragma: no cover - API 예외 다양성
                    errors.append(f"{model_name}: {exc}")
                    _delay_after_error(str(exc))

        raise ProviderGenerationError("; ".join(errors))


def build_providers(order: Optional[Iterable[str]] = None) -> List[ScriptLLMProvider]:
    """
    환경 변수 혹은 기본 순서에 맞춰 Provider 리스트를 생성합니다.

    order 값이 None이면 SHORT_FORM_PROVIDER_ORDER(openai,gemini,chatgpt)을 사용합니다.
    """

    mapping = {
        "openai": OpenAIResponsesProvider(),
        "gemini": GeminiProvider(),
        "chatgpt": ChatGPTProvider(),
    }

    raw_order = order or os.getenv("SHORT_FORM_PROVIDER_ORDER", "openai,gemini,chatgpt").split(",")
    normalized = [item.strip().lower() for item in raw_order if item.strip()]

    providers: List[ScriptLLMProvider] = []
    for key in normalized:
        provider = mapping.get(key)
        if provider:
            providers.append(provider)

    # 지정된 순서에 해당하는 Provider가 하나도 없는 경우, 기본값을 그대로 쓴다.
    return providers or [mapping["openai"], mapping["gemini"], mapping["chatgpt"]]
GEMINI_MODEL_ALIASES = {
    "gemini-1.5-flash": "gemini-1.5-flash-001",
    "gemini-1.5-pro": "gemini-1.5-pro-001",
    "gemini-1.5-flash-latest": "gemini-1.5-flash-latest",
    "gemini-1.5-pro-latest": "gemini-1.5-pro-latest",
}


def _normalize_gemini_model(name: str) -> str:
    """Gemini 모델 이름을 순수 아이디로 정규화."""
    stripped = name.strip()
    if not stripped:
        raise ValueError("Gemini 모델 이름이 비어 있습니다.")
    if stripped.startswith("models/"):
        stripped = stripped[len("models/") :]
    return stripped


def _expand_gemini_models(name: str) -> List[str]:
    """Gemini 모델 후보를 별칭 포함해 확장 (접두사 제외)."""
    base = _normalize_gemini_model(name)
    candidates = [base]
    mapped = GEMINI_MODEL_ALIASES.get(base)
    if mapped and mapped != base:
        candidates.append(mapped)

    # 순서 유지하면서 중복 제거
    seen = set()
    unique: List[str] = []
    for item in candidates:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique
