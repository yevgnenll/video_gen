import json

from short_form.providers import ScriptLLMProvider
from short_form.script_generator import ScriptGenerator


class DummyProvider(ScriptLLMProvider):
    name = "dummy"

    def configured(self) -> bool:  # pragma: no cover - 테스트 헬퍼
        return True

    def generate(  # pragma: no cover - 테스트에서 호출하지 않음
        self,
        *,
        messages,
        constraints_json,
        user_prompt,
        temperature,
        system_prompt,
        response_schema=None,
    ) -> str:
        return "{}"


def test_build_payload_separates_schema():
    generator = ScriptGenerator(providers=[DummyProvider()])
    messages, constraints_json, user_prompt, response_schema = generator._build_payload(
        topic="테스트 토픽",
        keywords=["키워드"],
        target_duration_seconds=60,
        audience="테스트",
        brand_voice="테스트",
        call_to_action_hint=None,
        references=[],
        extra_notes=None,
    )

    constraints = json.loads(constraints_json)
    assert "json_schema" not in constraints
    assert response_schema["type"] == "object"
    assert "beats" in response_schema["properties"]
    assert len(messages) == 3
    assert isinstance(user_prompt, str)
