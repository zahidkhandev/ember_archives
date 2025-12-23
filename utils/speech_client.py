import time
from pathlib import Path
from typing import Optional

from google.api_core.client_options import ClientOptions
from google.cloud import texttospeech

from config import settings


class SpeechClient:
    """
    Hardened Gemini-TTS client.
    Designed to SURVIVE 504s.
    """

    def __init__(self) -> None:
        if settings.TTS_ENGINE != "cloud":
            raise RuntimeError("Set TTS_ENGINE=cloud")

        endpoint = (
            f"{settings.GOOGLE_CLOUD_REGION}-texttospeech.googleapis.com"
            if settings.GOOGLE_CLOUD_REGION != "global"
            else "texttospeech.googleapis.com"
        )

        self.client = texttospeech.TextToSpeechClient(
            client_options=ClientOptions(api_endpoint=endpoint)
        )

        self.speaking_rate = float(settings.TTS_SPEAKING_RATE)
        self.retry_wait = float(settings.TTS_RATE_LIMIT_SECONDS)

    # ---------------------------------------------------------
    # INTERNAL
    # ---------------------------------------------------------

    def _request(
        self,
        text: str,
        output_path: Path,
        prompt: Optional[str],
    ) -> None:
        synthesis_input = texttospeech.SynthesisInput(
            text=text,
            prompt=prompt,
        )

        voice = texttospeech.VoiceSelectionParams(
            language_code=settings.TTS_LANGUAGE,
            name=settings.TTS_VOICE,
            model_name=settings.TTS_MODEL,
        )

        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.LINEAR16,  # 🔥 faster
            speaking_rate=self.speaking_rate,
        )

        response = self.client.synthesize_speech(
            request=texttospeech.SynthesizeSpeechRequest(
                input=synthesis_input,
                voice=voice,
                audio_config=audio_config,
            ),
            timeout=120,  # 🔥 CRITICAL
        )

        output_path = output_path.with_suffix(".wav")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(response.audio_content)

        if output_path.stat().st_size == 0:
            raise RuntimeError("Empty audio output")

    # ---------------------------------------------------------
    # PUBLIC (EXPECTED BY run.py)
    # ---------------------------------------------------------

    def synthesize(self, text: str, output_path: Path) -> None:
        """
        Called once per chunk.
        """
        max_retries = 4

        for attempt in range(max_retries):
            try:
                # 🔥 FIRST TRY: NO PROMPT (FASTEST)
                self._request(
                    text=text,
                    output_path=output_path,
                    prompt=None,
                )
                return

            except Exception as exc:
                msg = str(exc)

                # Retry with prompt only if needed
                if "prompt" in msg.lower():
                    self._request(
                        text=text,
                        output_path=output_path,
                        prompt=settings.TTS_STYLE_PROMPT,
                    )
                    return

                if attempt < max_retries - 1:
                    wait = (attempt + 1) * self.retry_wait
                    print(f"⏳ Retry {attempt+1}/{max_retries} in {wait}s: {exc}")
                    time.sleep(wait)
                else:
                    raise RuntimeError(f"TTS failed: {exc}") from exc
