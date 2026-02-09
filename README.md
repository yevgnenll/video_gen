# Short Form Script Generator

숏폼 영상용 스크립트를 빠르게 생성하기 위한 OpenAI 기반 자동화 도구입니다. FastAPI 서버와 CLI 두 가지 방식으로 사용할 수 있으며, 하나의 키워드 리스트를 넣으면 토픽 선정부터 훅, 본문 비트, CTA까지 45~75초 분량으로 정리된 결과를 얻을 수 있습니다.

## 요구 사항
- Python 3.10 이상
- OpenAI API Key (`OPENAI_API_KEY`)
- 가상환경 권장(예: `python -m venv .venv`)

## 설치 및 환경 설정
1. 저장소로 이동한 후 가상환경을 생성·활성화합니다.
   ```bash
   cd /Users/yevgnenll/dev/ai/short_form
   python -m venv .venv
   source .venv/bin/activate
   ```
2. 의존성을 설치합니다.
   ```bash
   pip install -e .[dev]
   ```
3. 루트에 `.env` 파일을 만들고 OpenAI 키를 지정합니다.
   ```env
   OPENAI_API_KEY=sk-...
   ```
   `python-dotenv`가 자동으로 로드하므로 CLI·API 양쪽에서 동일하게 활용됩니다.

## 키워드 기반 토픽 생성 흐름
1. 전달하고 싶은 아이디어를 1~3개의 핵심 키워드로 정리합니다. (예: `["blue light", "sleep debt"]`)
2. 키워드마다 ScriptGenerator가 내부적으로 토픽/제목을 도출하고, 3~6개의 비트(장면)로 나눠 각 장면의 라벨·요약·스크립트를 생성합니다.
3. CTA 힌트를 주거나 `--call-to-action` 옵션으로 원하는 방향성을 명시하면, 해당 내용을 반영한 문구가 CTA 필드에 들어갑니다.
4. 결과는 `ScriptDraft` 모델 형태이지만 `as_text()`로 바로 읽거나 API JSON 응답으로 활용할 수 있습니다.

## CLI 실행 방법
`script_generator.py`에는 간단한 명령행 인터페이스가 포함되어 있습니다.

```bash
python -m short_form.script_generator \
  --topic "Blue light and sleep" \
  --keywords "circadian rhythm" "melatonin" \
  --duration 55 \
  --audience "sleep-deprived office workers" \
  --brand-voice "Curious, energetic science explainer" \
  --call-to-action "Follow for smarter sleep hacks"
```

성공하면 콘솔에 사람이 읽기 쉬운 스크립트가 출력됩니다. 필요한 경우 `> output.txt`로 저장해 후속 파이프라인에 넘길 수 있습니다.

## FastAPI 실행 방법
HTTP API로 통합하려면 Uvicorn으로 애플리케이션을 띄웁니다.

```bash
uvicorn short_form.api:app --reload --port 8000
```

기본 서버는 `http://127.0.0.1:8000`에서 동작하며, `/docs`(Swagger UI)와 `/redoc` 자동 문서 페이지를 FastAPI가 제공합니다.

### 429(Rate Limit) 완화

Gemini 무료 tier는 분당 요청 수(RPM) 제한이 있어, 요청이 몰리면 429가 발생할 수 있습니다. 아래 환경 변수로 호출 간 지연을 둘 수 있습니다.

| 환경 변수 | 기본값 | 설명 |
|-----------|--------|------|
| `SHORT_FORM_DELAY_BETWEEN_REQUESTS_SECONDS` | `4` | **API**: 키워드가 여러 개일 때, 키워드 처리 사이 대기 시간(초). `0`이면 미적용. |
| `SHORT_FORM_DELAY_BETWEEN_PROVIDERS_SECONDS` | `2` | **ScriptGenerator**: 한 provider 실패 후 다음 provider 시도 전 대기(초). |
| `SHORT_FORM_GEMINI_DELAY_BETWEEN_MODELS_SECONDS` | `4` | **Gemini**: 다음 모델 시도 전 대기(초). |
| `SHORT_FORM_GEMINI_DELAY_ON_RATE_LIMIT_SECONDS` | `5` | **Gemini**: 429/ResourceExhausted 발생 시 다음 시도 전 대기(초). |

### RAG: Grounding with Google Search (실험)

Gemini 전용으로 웹 검색 기반 보강(RAG)을 켤 수 있습니다. 켜면 대본 생성 시 모델이 Google Search를 사용해 최신·실제 정보를 반영할 수 있습니다.

| 환경 변수 | 기본값 | 설명 |
|-----------|--------|------|
| `SHORT_FORM_GEMINI_USE_GROUNDING` | (미설정) | `1`, `true`, `yes` 중 하나로 설정하면 Gemini 호출 시 Google Search 툴 사용. |

- **적용 범위**: Gemini provider 사용 시에만 동작합니다.
- **한도**: 일반 generate 호출과 동일한 RPM/RPD를 사용합니다. (프리 티어 내 사용 가능)
- **테스트**: 이 기능은 `feature/rag-grounding` 브랜치에서 제공됩니다.

## API 명세
- **엔드포인트**: `POST /generate`
- **요청 바디**
  ```json
  {
    "keywords": ["blue light", "sleep debt"]
  }
  ```
  - 최소 1개의 키워드가 필요하며 공백 문자열은 자동으로 필터링됩니다.
- **응답 바디**
  ```json
  {
    "scripts": [
      {
        "topic": "Blue light and sleep debt",
        "title": "...",
        "hook": "...",
        "call_to_action": "...",
        "estimated_duration": 58,
        "sections": [
          {
            "label": "Hook",
            "summary": "왜 블루라이트가 수면을 망치는지 소개",
            "script": "불 꺼진 방에서 휴대폰을 들여다보는 장면...",
            "duration_seconds": 12
          }
          // ...
        ]
      }
    ]
  }
  ```
- **에러 처리**: OpenAI 호출 실패나 모델 응답 파싱 문제 발생 시 `502 Bad Gateway`와 함께 실패한 키워드가 메시지에 포함됩니다.

## API 활용 예시 (curl)
```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"keywords": ["creator economy", "ai assistants"]}'
```

응답 JSON은 키워드별 `scripts` 리스트에 담겨 돌아오며, 각 항목을 후속 편집/제작 자동화에서 그대로 사용할 수 있습니다.

