"""
숏폼 영상 자동화를 위한 스크립트 생성 헬퍼입니다.

이 모듈은 OpenAI Chat Completions API를 감싸고 구조화된 JSON 응답을 강제하여
오디오·비주얼·편집 등 이후 단계가 별도 파싱 없이 출력을 바로 사용할 수 있게 합니다.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

from dotenv import load_dotenv

try:
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover - import guard의 의도를 명확히 하기 위함
    raise RuntimeError(
        "The 'openai' package is required for short_form.script_generator."
    ) from exc


load_dotenv()

DEFAULT_SYSTEM_PROMPT = """You are an Emmy-winning short-form scriptwriter.
You craft thumb-stopping 45-75 second vertical video scripts that hook viewers
within 2 seconds, deliver one core idea, and end with a clear call-to-action.
Write with tight sentences, strong verbs, and vivid imagery. Assume a dynamic
voice-over performance with upbeat pacing."""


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


class ScriptGenerator:
    """
    하나의 토픽을 OpenAI GPT 모델을 이용해 1분짜리 스크립트로 변환합니다.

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
        client: Optional[OpenAI] = None,
    ) -> None:
        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if client is None:
            if not resolved_key:
                raise ScriptGeneratorError(
                    "Missing OpenAI API key. Set OPENAI_API_KEY or pass api_key."
                )
            client = OpenAI(api_key=resolved_key)
        self._client = client
        self._model = model
        self._temperature = temperature
        self._system_prompt = system_prompt.strip()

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

        payload = self._build_payload(
            topic=topic,
            keywords=keyword_list,
            target_duration_seconds=target_duration_seconds,
            audience=audience,
            brand_voice=brand_voice,
            call_to_action_hint=call_to_action_hint,
            references=reference_list,
            extra_notes=extra_notes,
        )

        response = self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            response_format={"type": "json_object"},
            messages=payload,
        )

        raw_text = (response.choices[0].message.content or "").strip()
        if not raw_text:
            raise ScriptGeneratorError("OpenAI returned an empty response.")

        return self._parse_response(
            raw_text,
            topic=topic,
            target_duration_seconds=target_duration_seconds,
            keywords=keyword_list,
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
    ) -> List[dict]:
        constraints = {
            "topic": topic,
            "target_duration_seconds": target_duration_seconds,
            "keywords": keywords,
            "audience": audience,
            "brand_voice": brand_voice,
            "call_to_action_hint": call_to_action_hint,
            "references": references,
            "extra_notes": extra_notes,
            "json_schema": {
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
            },
        }

        user_prompt = (
            "Generate a tightly written short-form video script JSON that follows the "
            "provided schema. Keep the hook under 25 words, ensure beats progress "
            "logically, and make the CTA actionable. Match the specified voice."
        )

        return [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": json.dumps(constraints)},
            {"role": "user", "content": user_prompt},
        ]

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
    parser = argparse.ArgumentParser(description="Generate short-form scripts with OpenAI.")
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
