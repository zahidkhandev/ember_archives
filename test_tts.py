from pathlib import Path
from utils.speech_client import SpeechClient

client = SpeechClient()

audio = client.synthesize(
    "Why you wouldn't survive a single day in Ancient Rome. [short pause] "
    "The streets were brutal, loud, and unforgiving.",
    Path("rome_test.mp3")
)

print("Saved:", audio, audio.stat().st_size)
