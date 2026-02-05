"""
FastAPI 엔드포인트를 통해 ScriptGenerator를 HTTP에서 바로 호출할 수 있도록 구성합니다.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, status
from openai import RateLimitError
from pydantic import BaseModel, Field, validator

from .script_generator import ScriptGenerator, ScriptGeneratorError


class GenerateRequest(BaseModel):
    """curl 등에서 받을 요청 본문 스키마."""

    keywords: list[str] = Field(..., description="각각 스크립트를 만들 키워드 목록")

    @validator("keywords")
    def _ensure_keywords(cls, value: list[str]) -> list[str]:
        """키워드가 비어 있지 않고 공백이 아닌지 검증."""
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("최소 한 개 이상의 키워드를 입력해야 합니다.")
        return cleaned


class ScriptBeat(BaseModel):
    """각 구간 정보를 응답으로 직렬화하기 위한 모델."""

    label: str
    summary: str
    script: str
    duration_seconds: int


class ScriptItem(BaseModel):
    """단일 키워드에 대한 전체 스크립트 응답."""

    topic: str
    title: str
    hook: str
    call_to_action: str
    estimated_duration: int
    sections: list[ScriptBeat]


class GenerateResponse(BaseModel):
    """복수 키워드 결과를 감싸는 응답."""

    scripts: list[ScriptItem] = Field(..., description="요청된 각 키워드에 대한 스크립트")


app = FastAPI(title="Short Form Script API", version="0.1.0")

# 싱글톤 ScriptGenerator를 생성해 매 요청마다 재사용하여 초기화 비용을 줄임.
generator = ScriptGenerator()


@app.post("/generate", response_model=GenerateResponse)
async def generate_scripts(payload: GenerateRequest) -> GenerateResponse:
    """키워드 배열을 받아 각 항목에 대해 1분 내외의 스크립트를 생성."""
    scripts: list[ScriptItem] = []
    for keyword in payload.keywords:
        try:
            draft = generator.generate(topic=keyword, keywords=[keyword])
        except RateLimitError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    "OpenAI 쿼터를 초과했습니다. 결제 수단을 추가하거나 사용량을 줄인 뒤 재시도하세요."
                ),
            ) from exc
        except ScriptGeneratorError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"'{keyword}' 주제 스크립트 생성 중 오류: {exc}",
            ) from exc

        scripts.append(
            ScriptItem(
                topic=draft.topic,
                title=draft.title,
                hook=draft.hook,
                call_to_action=draft.call_to_action,
                estimated_duration=draft.estimated_duration,
                sections=[
                    ScriptBeat(
                        label=section.label,
                        summary=section.summary,
                        script=section.script,
                        duration_seconds=section.duration_seconds,
                    )
                    for section in draft.sections
                ],
            )
        )

    return GenerateResponse(scripts=scripts)
