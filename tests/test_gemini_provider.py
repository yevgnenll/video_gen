from types import SimpleNamespace

from short_form import providers


class StubModels:
    def __init__(self) -> None:
        self.last_call = None

    def generate_content(self, *, model, contents, config, **kwargs):
        self.last_call = {
            "model": model,
            "contents": contents,
            "config": config,
            "response_mime_type": kwargs.get("response_mime_type"),
            "response_json_schema": kwargs.get("response_json_schema"),
        }
        return SimpleNamespace(text='{"ok": true}')


class StubClient:
    def __init__(self, api_key=None, **_kwargs) -> None:  # pragma: no cover - 테스트 헬퍼
        self.api_key = api_key
        self.models = StubModels()


def test_gemini_provider_uses_response_schema(monkeypatch):
    monkeypatch.setattr(providers, "genai", SimpleNamespace(Client=StubClient))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    provider = providers.GeminiProvider(model="gemini-1.5-flash")
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
    }

    result = provider.generate(
        messages=[],
        constraints_json="{}",
        user_prompt="테스트",
        temperature=0.1,
        system_prompt="시스템",
        response_schema=schema,
    )

    assert result == '{"ok": true}'
    call = provider._client.models.last_call
    assert call is not None
    assert call["config"] == {"temperature": 0.1}
    assert call["response_mime_type"] == "application/json"
    assert call["response_json_schema"] == schema


def test_gemini_provider_sets_default_api_version(monkeypatch):
    class CapturingClient:
        def __init__(self, api_key=None, http_options=None, **_kwargs):
            self.api_key = api_key
            self.http_options = http_options
            self.models = StubModels()

    monkeypatch.setattr(providers, "genai", SimpleNamespace(Client=CapturingClient))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    provider = providers.GeminiProvider(model="gemini-1.5-flash")

    assert provider._client.http_options.api_version == "v1"


def test_gemini_provider_uses_model_list_when_enabled(monkeypatch):
    class ListModelsStub:
        def __init__(self) -> None:
            self.last_call = None

        def generate_content(self, *, model, contents, config, **kwargs):
            self.last_call = {
                "model": model,
                "contents": contents,
                "config": config,
                "response_mime_type": kwargs.get("response_mime_type"),
                "response_json_schema": kwargs.get("response_json_schema"),
            }
            return SimpleNamespace(text='{"ok": true}')

        def list(self):
            return SimpleNamespace(
                models=[
                    SimpleNamespace(
                        name="models/gemini-2.5-flash",
                        supported_actions=["generateContent"],
                    )
                ]
            )

    class ListClient:
        def __init__(self, api_key=None, http_options=None, **_kwargs):
            self.api_key = api_key
            self.http_options = http_options
            self.models = ListModelsStub()

    monkeypatch.setattr(providers, "genai", SimpleNamespace(Client=ListClient))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("SHORT_FORM_GEMINI_USE_MODEL_LIST", "1")

    provider = providers.GeminiProvider(model="gemini-1.5-flash")
    result = provider.generate(
        messages=[],
        constraints_json="{}",
        user_prompt="테스트",
        temperature=0.1,
        system_prompt="시스템",
        response_schema=None,
    )

    assert result == '{"ok": true}'
    assert provider._client.models.last_call["model"] == "gemini-2.5-flash"
