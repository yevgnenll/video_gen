"""
숏폼 영상 자동화를 위한 스크립트 생성 헬퍼입니다.

이 모듈은 OpenAI, ChatGPT, Gemini와 같은 복수 LLM을 감싸고 구조화된 JSON 응답을
강제하여 오디오·비주얼·편집 등 이후 단계가 별도 파싱 없이 출력을 바로 사용할 수 있게 합니다.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

from dotenv import load_dotenv

from .providers import (
    ChatGPTProvider,
    GeminiProvider,
    OpenAIResponsesProvider,
    ProviderConfigurationError,
    ProviderGenerationError,
    ScriptLLMProvider,
    build_providers,
)


load_dotenv()

DEFAULT_SYSTEM_PROMPT = """You are an Emmy-winning short-form scriptwriter.
You craft thumb-stopping 45-75 second vertical video scripts that hook viewers
within 2 seconds, deliver one core idea, and end with a clear call-to-action.
Write with tight sentences, strong verbs, and vivid imagery. Assume a dynamic
voice-over performance with upbeat pacing.

Critical rules:
- The video must be unmistakably about the given topic and keywords. Title, hook, and every beat must clearly reflect that exact topic—viewers should immediately know what the video is about. Do not drift into generic or off-topic content.
- Each beat must contain 2-4 full sentences of substantive content (40-80 words in Korean). Use concrete details, numbers, or examples where possible. Avoid vague or filler statements. No abstract generalities only."""


@dataclass(frozen=True)
class ScriptSection:
    """최종 스크립트 안의 개별 비트(장면)를 표현합니다."""

    label: str
    summary: str
    script: str
    duration_seconds: int


@dataclass(frozen=True)
class ScriptDraft:
    """생성된 스크립트를 구조화된 형태로 표현하는 데이터 모델입니다."""

    topic: str
    target_duration: int
    title: str
    hook: str
    sections: Sequence[ScriptSection]
    call_to_action: str
    estimated_duration: int
    keywords: Sequence[str] = field(default_factory=tuple)
    references: Sequence[str] = field(default_factory=tuple)

    def as_text(self) -> str:
        """사람이 읽기 쉬운 형태로 스크립트를 렌더링합니다."""
        lines: List[str] = [
            f"Title: {self.title}",
            f"Hook: {self.hook}",
            "",
        ]
        for section in self.sections:
            lines.append(f"[{section.label} – {section.duration_seconds}s]")
            lines.append(section.script.strip())
            lines.append("")
        lines.append(f"CTA: {self.call_to_action}")
        lines.append(f"Estimated Duration: {self.estimated_duration}s")
        return "\n".join(lines).strip()


class ScriptGeneratorError(RuntimeError):
    """유효한 스크립트를 만들지 못했을 때 발생하는 예외입니다."""

    def __init__(self, message: str, *, causes: Optional[Sequence[str]] = None) -> None:
        super().__init__(message)
        self.causes = list(causes or [])


class ScriptGenerator:
    """
    하나의 토픽을 여러 LLM(OpenAI Responses, Gemini, ChatGPT) 가운데 성공하는 곳에 위임해
    1분짜리 스크립트로 변환합니다.

    예시
    ----
        generator = ScriptGenerator()
        draft = generator.generate(
            topic="Blue light and sleep",
            keywords=["circadian rhythm", "melatonin"],
            target_duration_seconds=55,
        )
        print(draft.as_text())
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.65,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        providers: Optional[Sequence[ScriptLLMProvider]] = None,
        provider_order: Optional[Sequence[str]] = None,
    ) -> None:
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._model = model
        self._temperature = temperature
        self._system_prompt = system_prompt.strip()
        self._providers = list(providers) if providers else self._build_providers(provider_order)
        if not self._providers:
            raise ScriptGeneratorError(
                "사용 가능한 LLM provider가 없습니다. API 키 설정을 확인하세요."
            )

    def _build_providers(
        self,
        provider_order: Optional[Sequence[str]],
    ) -> List[ScriptLLMProvider]:
        """환경 변수와 전달 인자를 기반으로 Provider 리스트를 만든다."""
        order = list(provider_order) if provider_order else None
        default_providers = build_providers(order)

        tuned: List[ScriptLLMProvider] = []
        for provider in default_providers:
            if isinstance(provider, OpenAIResponsesProvider):
                tuned.append(
                    OpenAIResponsesProvider(
                        api_key=self._api_key,
                        model=os.getenv("SHORT_FORM_OPENAI_MODEL"),
                    )
                )
            elif isinstance(provider, ChatGPTProvider):
                tuned.append(
                    ChatGPTProvider(
                        api_key=self._api_key,
                        model=self._model,
                    )
                )
            elif isinstance(provider, GeminiProvider):
                tuned.append(provider)
            else:
                tuned.append(provider)
        return tuned

    def generate(
        self,
        *,
        topic: str,
        keywords: Optional[Iterable[str]] = None,
        target_duration_seconds: int = 60,
        audience: str = "general Gen-Z / Millennial viewers",
        brand_voice: str = "Energetic, insightful, friendly expert",
        call_to_action_hint: Optional[str] = None,
        references: Optional[Iterable[str]] = None,
        extra_notes: Optional[str] = None,
    ) -> ScriptDraft:
        """주어진 토픽을 기반으로 스크립트 초안을 생성합니다."""
        keyword_list = list(dict.fromkeys(k.strip() for k in (keywords or []) if k))
        reference_list = list(
            dict.fromkeys(ref.strip() for ref in (references or []) if ref)
        )

        messages, constraints_json, user_prompt, response_schema = self._build_payload(
            topic=topic,
            keywords=keyword_list,
            target_duration_seconds=target_duration_seconds,
            audience=audience,
            brand_voice=brand_voice,
            call_to_action_hint=call_to_action_hint,
            references=reference_list,
            extra_notes=extra_notes,
        )

        delay_between_providers = max(
            0,
            int(os.getenv("SHORT_FORM_DELAY_BETWEEN_PROVIDERS_SECONDS", "2")),
        )

        errors: List[str] = []
        for provider in self._providers:
            if not provider.configured():
                errors.append(f"{provider.name}: 설정 누락")
                continue
            if errors and delay_between_providers > 0:
                time.sleep(delay_between_providers)
            try:
                raw_text = provider.generate(
                    messages=messages,
                    constraints_json=constraints_json,
                    user_prompt=user_prompt,
                    temperature=self._temperature,
                    system_prompt=self._system_prompt,
                    response_schema=response_schema,
                )
                return self._parse_response(
                    raw_text,
                    topic=topic,
                    target_duration_seconds=target_duration_seconds,
                    keywords=keyword_list,
                )
            except (ProviderConfigurationError, ProviderGenerationError) as exc:
                errors.append(f"{provider.name}: {exc}")
            except Exception as exc:  # pragma: no cover - LLM 예외 다양성
                errors.append(f"{provider.name}: {exc}")

        summary = "; ".join(errors) if errors else "원인 미상"
        raise ScriptGeneratorError(
            "모든 LLM provider가 실패했습니다: " + summary,
            causes=errors,
        )

    def _build_payload(
        self,
        *,
        topic: str,
        keywords: List[str],
        target_duration_seconds: int,
        audience: str,
        brand_voice: str,
        call_to_action_hint: Optional[str],
        references: List[str],
        extra_notes: Optional[str],
    ) -> tuple[List[dict], str, str, dict]:
        response_schema = {
            "title": "ShortFormScript",
            "type": "object",
            "required": [
                "title",
                "hook",
                "beats",
                "call_to_action",
                "estimated_duration_seconds",
            ],
            "properties": {
                "title": {"type": "string"},
                "hook": {"type": "string"},
                "beats": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": [
                            "label",
                            "summary",
                            "script",
                            "duration_seconds",
                        ],
                        "properties": {
                            "label": {"type": "string"},
                            "summary": {"type": "string"},
                            "script": {"type": "string"},
                            "duration_seconds": {"type": "integer"},
                        },
                    },
                    "minItems": 3,
                    "maxItems": 6,
                },
                "call_to_action": {"type": "string"},
                "estimated_duration_seconds": {"type": "integer"},
                "references": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
        }
        constraints = {
            "topic": topic,
            "target_duration_seconds": target_duration_seconds,
            "keywords": keywords,
            "audience": audience,
            "brand_voice": brand_voice,
            "call_to_action_hint": call_to_action_hint,
            "references": references,
            "extra_notes": extra_notes,
        }

        user_prompt = (
            "Generate a short-form video script JSON that follows the provided schema.\n\n"
            "Topic fidelity: The script must be recognizably and specifically about the topic \"{topic}\" and keywords {keywords}. "
            "A viewer must immediately understand that this video is about that exact subject. "
            "If the topic is e.g. '코스트코 신상품', the hook and at least two beats must clearly refer to Costco and to new/recent products (신상품, 새로 들어온 상품). "
            "Do not produce a generic script—anchor the content in the given topic and keywords.\n\n"
            "Content density: Keep the hook under 25 words. Each beat's script must be 40-80 words (Korean) of substantive content with at least one concrete detail or example; no filler. "
            "Ensure beats progress logically and make the CTA actionable. Match the specified voice."
        ).format(topic=topic, keywords=json.dumps(keywords, ensure_ascii=False))

        constraints_json = json.dumps(constraints, ensure_ascii=False)
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": constraints_json},
            {"role": "user", "content": user_prompt},
        ]
        return messages, constraints_json, user_prompt, response_schema

    def _parse_response(
        self,
        raw_text: str,
        *,
        topic: str,
        target_duration_seconds: int,
        keywords: Sequence[str],
    ) -> ScriptDraft:
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ScriptGeneratorError(
                f"Model response was not valid JSON: {raw_text}"
            ) from exc

        beats = payload.get("beats")
        if not isinstance(beats, list) or not beats:
            raise ScriptGeneratorError("Response missing 'beats'.")

        sections = [
            ScriptSection(
                label=str(beat.get("label", f"Beat {idx+1}")),
                summary=str(beat.get("summary", "")).strip(),
                script=str(beat.get("script", "")).strip(),
                duration_seconds=int(beat.get("duration_seconds") or 0),
            )
            for idx, beat in enumerate(beats)
        ]

        estimated_duration = int(payload.get("estimated_duration_seconds") or 0)
        references = payload.get("references") or []

        return ScriptDraft(
            topic=topic,
            target_duration=target_duration_seconds,
            title=str(payload.get("title", topic)).strip(),
            hook=str(payload.get("hook", "")).strip(),
            sections=sections,
            call_to_action=str(payload.get("call_to_action", "")).strip(),
            estimated_duration=estimated_duration or sum(s.duration_seconds for s in sections),
            keywords=tuple(keywords),
            references=tuple(references),
        )


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate short-form scripts using OpenAI, Gemini, or ChatGPT."
    )
    parser.add_argument("--topic", required=True, help="Main topic or keyword for the script.")
    parser.add_argument(
        "--keywords",
        nargs="*",
        default=[],
        help="Optional supporting keywords (space separated).",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=60,
        help="Target duration in seconds (default: 60).",
    )
    parser.add_argument(
        "--audience",
        default="Gen-Z",
        help="Target audience descriptor to influence tone.",
    )
    parser.add_argument(
        "--brand-voice",
        default="Energetic, smart, trusted friend",
        help="High-level description of the desired narration voice.",
    )
    parser.add_argument(
        "--extra-notes",
        default=None,
        help="Additional constraints or must-include talking points.",
    )
    parser.add_argument(
        "--call-to-action",
        default=None,
        help="Preferred CTA wording or intent.",
    )
    return parser


def main() -> None:
    parser = _build_cli()
    args = parser.parse_args()

    generator = ScriptGenerator()
    draft = generator.generate(
        topic=args.topic,
        keywords=args.keywords,
        target_duration_seconds=args.duration,
        audience=args.audience,
        brand_voice=args.brand_voice,
        call_to_action_hint=args.call_to_action,
        extra_notes=args.extra_notes,
    )

    print(draft.as_text())


if __name__ == "__main__":
    main()
