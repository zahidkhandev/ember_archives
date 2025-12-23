import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).parent.parent
REFERENCE_TRANSCRIPT = BASE_DIR / "reference" / "transcript.txt"
OUTPUT_DIR = BASE_DIR / "output"
OVERLAYS_DIR = BASE_DIR / "overlays"
PROMPTS_DIR = BASE_DIR / "prompts"

# Create directories
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "images").mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "audio").mkdir(parents=True, exist_ok=True)
OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)

# Video configuration
TOPIC = os.getenv("TOPIC", "Untitled History Video").strip()
USE_REFERENCE = os.getenv("USE_REFERENCE", "false").lower() == "true"

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LEONARDO_API_KEY = os.getenv("LEONARDO_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file!")

LEONARDO_REQUIRED = os.getenv("IMAGE_PROVIDER", "gemini").lower() == "leonardo"
if LEONARDO_REQUIRED and not LEONARDO_API_KEY:
    raise ValueError("LEONARDO_API_KEY required when IMAGE_PROVIDER=leonardo")

# Gemini models
GEMINI_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
GEMINI_IMAGE_PROMPT_MODEL = os.getenv("GEMINI_IMAGE_PROMPT_MODEL", GEMINI_TEXT_MODEL)
GEMINI_IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "imagen-3.0-generate-002")

# Video settings
VIDEO_DURATION_MINUTES = int(os.getenv("VIDEO_DURATION_MINUTES", "30"))
IMAGES_COUNT = int(os.getenv("IMAGES_COUNT", "15"))
SECONDS_PER_IMAGE = int(os.getenv("SECONDS_PER_IMAGE", "120"))
WORDS_PER_AUDIO_CHUNK = int(os.getenv("WORDS_PER_AUDIO_CHUNK", "600"))
LEONARDO_RATE_LIMIT_SECONDS = float(os.getenv("LEONARDO_RATE_LIMIT_SECONDS", "3"))

# Image provider
IMAGE_PROVIDER = os.getenv("IMAGE_PROVIDER", "gemini").lower()
BASE_STYLE_PATH = PROMPTS_DIR / "base_style.txt"
if not BASE_STYLE_PATH.exists():
    raise FileNotFoundError(f"Base style prompt missing: {BASE_STYLE_PATH}")
IMAGE_STYLE = BASE_STYLE_PATH.read_text(encoding="utf-8").strip()

# TTS Settings
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT")
GOOGLE_CLOUD_REGION = os.getenv("GOOGLE_CLOUD_REGION", "asia-south1")  # India region
TTS_ENGINE = os.getenv("TTS_ENGINE", "neural2").lower()
TTS_MODEL = os.getenv("TTS_MODEL", "")
TTS_VOICE = os.getenv("TTS_VOICE", "en-IN-Neural2-B")  # Indian English
TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "en-IN")
TTS_SSML_GENDER = os.getenv("TTS_SSML_GENDER", "MALE")
TTS_SPEAKING_RATE=os.getenv("TTS_SPEAKING_RATE", 1.25)
TTS_STYLE_PROMPT = os.getenv(
    "TTS_STYLE_PROMPT",
    "Narrate like a warm, calm male storyteller with cinematic emotion—immersive, no bedtime framing or sleep reminders."
)
TTS_RATE_LIMIT_SECONDS = float(os.getenv("TTS_RATE_LIMIT_SECONDS", "3"))

# Output paths
SCRIPT_FILE = OUTPUT_DIR / "script.txt"
IMAGES_DIR = OUTPUT_DIR / "images"
AUDIO_DIR = OUTPUT_DIR / "audio"
INSTRUCTIONS_FILE = OUTPUT_DIR / "CAPCUT_INSTRUCTIONS.txt"
