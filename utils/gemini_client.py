import json
import re
from typing import List, Optional

import google.genai as genai

from config import settings


class GeminiClient:
    """Wrapper for Gemini text models (script + image prompts)."""

    def __init__(self) -> None:
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self.script_model = settings.GEMINI_TEXT_MODEL
        self.prompt_model = settings.GEMINI_IMAGE_PROMPT_MODEL

    def generate_script(self, topic: str, reference_transcript: Optional[str] = None) -> str:
        """Generate a 30-minute calming history script with inline TTS markup."""

        reference_context = ""
        if reference_transcript:
            reference_context = (
                "\nReference this video's pacing, warmth, and structure (do not copy wording):\n\n"
                f"{reference_transcript[:3000]}...\n"
            )

        prompt = f"""
Create a 30-minute first-person historical narration that leans into authentic emotion and immersive sensory detail. Skip any bedtime framing or sleep coaching—just tell the story.

Topic: {topic}
{reference_context}

Requirements:
- 6,200-6,800 words (reads ~30 minutes at calm pace)
- Warm, reassuring male narrator; first-person immersive descriptions with felt reactions (awe, dread, resolve, relief, wonder, melancholy, gratitude) and occasional physical cues (slower breath, tight grip, soft smile)
- Educational but vivid; avoid jump scares or harsh language
- No bedtime/sleep reminders, no "drift off," no "tonight," no "as you rest"—stay inside the moment
- Use smooth transitions and paragraph breaks every 4-6 sentences to keep momentum
- Sprinkle helpful markup tags to guide TTS (no more than 1 tag per short paragraph):
  [short pause], [medium pause], [long pause], [uhm], [laughing] (soft chuckle), [sigh], [soft smile], [whisper], [voice breaks], [deep breath]
- Do not include titles, metadata, or section labels - just the narration text

Structure:
1) Brief hook only (<= 30 seconds) that drops the listener into the first scene (no greetings)
2) Dive immediately into the chronological/thematic journey with sensory and emotional beats
3) Minimal close (<= 20 seconds), just ease out of the moment without mentioning sleep

Write the full narration now. Keep language simple and soothing, with occasional natural breaths/pauses via the tags above."""

        response = self.client.models.generate_content(
            model=self.script_model,
            contents=prompt,
        )
        return (response.text or "").strip()

    def generate_image_prompts(self, script: str, base_style: str, num_images: int) -> List[str]:
        """Generate evenly spaced image prompts for image generation."""

        prompt = f"""
Analyze this history script and generate {num_images} image prompts for Gemini (or Leonardo).

Script excerpt (truncate if long):
{script[:5000]}...

Constraints:
- One prompt per ~2 minutes of content; march chronologically to cover the full timeline in order
- Explicitly anchor each prompt to time/place/era when clear (e.g., "1889 Paris", "Mughal court, 1650s")
- Enforce a constant channel style: warm ember palette (amber #b36b2f, muted gold #c8a46a, deep charcoal #1f1a17), soft side lighting, painterly cinematic look, parchment texture feel
- Surroundings first: richly describe environment, props, atmosphere; keep faces lower-detail with subtle/neutral emotion
- Allow human faces and groups; keep expressions restrained; favor wide shots, with only a few medium portraits for key figures
- Maintain character continuity: reuse visible traits (age, attire, props) for recurring figures inferred from the script/topic
- Keep 16:9 framing; avoid modern objects or anachronisms; never crop out key subjects—ensure full figures or complete scenes fit naturally
- Style direction: low-poly-inspired painterly look with clear shapes and soft gradients, staying within the ember palette
- Each prompt must end with this exact style tail: {base_style}

Output ONLY a valid JSON array of {num_images} strings, nothing else.
Example:
[
  "First scene description, {base_style}",
  "Second scene description, {base_style}"
]
"""

        response = self.client.models.generate_content(
            model=self.prompt_model,
            contents=prompt,
        )
        text = (response.text or "").strip()

        cleaned = text.strip("` \n")
        json_candidate = cleaned
        bracket_match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if bracket_match:
            json_candidate = bracket_match.group(0)

        prompts: List[str] = []
        try:
            parsed = json.loads(json_candidate)
            if isinstance(parsed, list):
                prompts = [str(p).strip() for p in parsed if str(p).strip()]
        except json.JSONDecodeError:
            prompts = [m.strip() for m in re.findall(r'"([^"]+)"', cleaned)]

        prompts = prompts[:num_images]
        if len(prompts) < num_images and prompts:
            prompts.extend([prompts[-1]] * (num_images - len(prompts)))
        if not prompts:
            prompts = [
                f"Calm historical wide shot, {base_style}"
                for _ in range(num_images)
            ]

        return prompts
