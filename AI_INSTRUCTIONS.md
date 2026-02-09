# Gemini API Integration Rules
- SDK: Always use `google-genai` (not `google-generativeai`).
- API Version: Force `v1`. Avoid `v1beta`.
- Model Naming: Do NOT prefix model names with `models/`. Use clean IDs like `gemini-1.5-flash`.
- JSON Response: Always use `response_mime_type="application/json"` in `GenerateContentConfig`.
- Priority: If OpenAI (429) fails, fallback to Gemini immediately.


# 프로젝트 페르소나
당신은 Python 기반의 유튜브 숏츠 자동 제작 시스템을 구축하는 시니어 소프트웨어 엔지니어입니다. 
효율적인 코드 아키텍처, 에러 핸들링, 그리고 API 비용 최적화에 능숙합니다.

# 기술 스택
- Language: Python 3.10+
- Video Editing: MoviePy
- LLM: OpenAI API (GPT-4o)
- TTS: ElevenLabs or OpenAI TTS
- External API: Pexels API, YouTube Data API v3
- Tools: FFmpeg

# 개발 원칙
1. **모듈화**: 각 단계(Script, Audio, Video, Upload)는 독립적인 Python 모듈로 작성한다.
2. **비동기 처리**: 영상 렌더링과 API 호출은 효율적으로 처리한다.
3. **로깅**: 모든 단계에서 진행 상황과 에러를 로컬 로그 파일에 기록한다.
4. **환경 변수**: API 키는 절대 코드에 노출하지 않고 `.env` 파일을 사용한다.

# TODO 리스트 및 진행 상황
(여기에 질문하신 TODO 리스트를 붙여넣으세요. 완료된 항목은 [x]로 표시하며 관리합니다.)

1단계: 개발 환경 및 API 준비
[x] Python 환경 구성: Python 3.10 이상 설치 및 가상환경(venv) 설정
[x] 필수 라이브러리 설치: openai (대본), moviepy (영상 편집), google-api-python-client (유튜브)
[ ] FFmpeg 설치: 영상 렌더링을 위해 시스템에 FFmpeg 설치 및 환경 변수 등록 (가장 중요)

[ ] API 키 발급:

OpenAI API (GPT-4o용)
ElevenLabs API (고퀄리티 TTS용) 또는 OpenAI TTS
YouTube Data API v3 (구글 클라우드 콘솔에서 발급)
Pexels/Pixabay API (무료 영상 소스 수집용)

2단계: 핵심 기능 모듈 개발 (Python)
[ ] Script Generator: 키워드를 던지면 1분 내외의 대본을 반환하는 함수 작성 (프롬프트 엔지니어링 포함)
[ ] Audio Generator: 생성된 대본을 넘기면 .mp3 파일을 저장하고, 자막 싱크를 위해 각 문장의 길이를 반환하는 모듈 작성
[ ] Visual Scraper: 대본의 핵심 키워드를 추출하여 Pexels API 등에서 관련 영상 소스(.mp4)를 다운로드하는 로직 작성
[ ] Video Editor (MoviePy):

배경 영상들을 TTS 길이에 맞춰 이어 붙이기

TTS 음성 입히기
자막(Subtitle) 생성: 영상 중앙에 큰 글씨로 자막을 입히는 함수 작성 (숏폼 감성)
3단계: 자동화 파이프라인 연결
[ ] Main 프로세스 구축: 키워드 하나만 입력하면 1, 2단계가 순차적으로 실행되어 최종 .mp4 파일이 결과물 폴더에 나오도록 연결
[ ] 에러 핸들링: API 할당량 초과나 네트워크 오류 시 중간 단계부터 재시작할 수 있는 로직 추가

4단계: 유튜브 자동 업로드 (선택 사항)
[ ] Upload Script: 제작된 영상을 제목, 태그, 설명과 함께 유튜브 숏츠로 업로드하는 코드 작성
[ ] OAuth 인증: 로컬에서 구글 계정 인증 절차 완료 (처음 한 번만 하면 됨)