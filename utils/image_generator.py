import time
from pathlib import Path
from typing import Optional

import base64
import google.genai as genai
from google.genai import types
import requests
from tqdm import tqdm

from config import settings


class ImageGenerator:
    def __init__(self) -> None:
        self.leonardo_key = settings.LEONARDO_API_KEY
        self.leonardo_url = "https://cloud.leonardo.ai/api/rest/v1/generations"
        self.gemini_client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self.gemini_image_model = settings.GEMINI_IMAGE_MODEL

    def generate_image(self, prompt: str, output_path: Path):
        """Generate single image using configured provider."""
        if settings.IMAGE_PROVIDER == "gemini":
            return self._generate_image_gemini(prompt, output_path)
        return self._generate_image_leonardo(prompt, output_path)

    def _generate_image_leonardo(self, prompt: str, output_path: Path):
        if not self.leonardo_key:
            raise RuntimeError("LEONARDO_API_KEY missing but IMAGE_PROVIDER=leonardo")
        headers = {
            "accept": "application/json",
            "authorization": f"Bearer {self.leonardo_key}",
            "content-type": "application/json",
        }

        payload = {
            "prompt": prompt,
            "modelId": "6bef9f1b-29cb-40c7-b9df-32b51c1f67d3",
            "width": 1920,
            "height": 1080,  # Full HD 16:9
            "num_images": 1,
            "photoReal": False,
            "alchemy": False,
            "presetStyle": "CINEMATIC",
        }

        response = requests.post(self.leonardo_url, json=payload, headers=headers, timeout=30)
        if response.status_code != 200:
            raise RuntimeError(f"Leonardo API error: {response.text}")

        generation_id = response.json()["sdGenerationJob"]["generationId"]
        image_data = self._wait_for_image(generation_id)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(image_data)
        return output_path

    def _wait_for_image(self, generation_id: str) -> bytes:
        url = f"https://cloud.leonardo.ai/api/rest/v1/generations/{generation_id}"
        headers = {
            "accept": "application/json",
            "authorization": f"Bearer {self.leonardo_key}",
        }

        for _ in range(60):
            time.sleep(2)
            response = requests.get(url, headers=headers, timeout=30)
            if response.status_code != 200:
                continue

            data = response.json()
            status = data["generations_by_pk"]["status"]
            if status == "COMPLETE":
                image_url = data["generations_by_pk"]["generated_images"][0]["url"]
                img_response = requests.get(image_url, timeout=30)
                return img_response.content
            if status == "FAILED":
                raise RuntimeError("Image generation failed")

        raise RuntimeError("Image generation timeout (2 minutes)")

    def _safe_prompt_variant(self, prompt: str) -> str:
        """Softens a prompt to avoid policy/copyright blocks."""
        return (
            f"{prompt}. Public-domain friendly historical depiction, no trademarks, no logos, no copyrighted characters, "
            "generic unbranded setting, respectful and educational tone"
        )

    def _generate_image_gemini(self, prompt: str, output_path: Path):
        """Generate image using Imagen 4 with native 16:9 aspect ratio."""

        # Enhanced prompt for woodblock style + no text
        style_enhanced = (
            f"{prompt}. Traditional woodblock print aesthetic, no text overlays, "
            "no typography, no captions, pure visual art, wide horizontal composition"
        )
        fallback_prompt = self._safe_prompt_variant(prompt)

        # Use generate_images method (not generate_content) for Imagen
        config = types.GenerateImagesConfig(
            number_of_images=1,
            aspect_ratio="16:9",  # Native 16:9 support!
            person_generation="allow_adult",  # Allow people in images
        )

        attempts = [
            ("primary", style_enhanced),
            ("safe-fallback", fallback_prompt),
        ]

        for attempt_name, effective_prompt in attempts:
            try:
                response = self.gemini_client.models.generate_images(
                    model=self.gemini_image_model,
                    prompt=effective_prompt,
                    config=config,
                )

                if not response.generated_images or len(response.generated_images) == 0:
                    raise RuntimeError("No images in response")

                # Get the first (and only) generated image
                generated_image = response.generated_images[0]

                # Access image bytes directly
                if hasattr(generated_image, 'image') and hasattr(generated_image.image, 'image_bytes'):
                    image_bytes = generated_image.image.image_bytes
                else:
                    raise RuntimeError("Image data not found in response")

                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(image_bytes)
                return output_path

            except Exception as exc:
                if attempt_name == "primary":
                    print(f"\n  Primary prompt blocked/failed ({exc}); retrying once with safer variant...")
                    continue
                raise RuntimeError(f"Image generation failed after fallback: {exc}") from exc

    def generate_all(self, prompts, output_dir: Path):
        """Generate all images for the video."""
        provider = settings.IMAGE_PROVIDER
        print(f"\nGenerating {len(prompts)} images with provider: {provider}")
        if provider == "leonardo":
            print("Estimated time: ~5-7 minutes (Leonardo)\n")
        else:
            print(f"Using {self.gemini_image_model} with native 16:9 aspect ratio.\n")

        successful = 0

        for i, prompt in enumerate(tqdm(prompts, desc="Generating images", unit="img")):
            output_path = output_dir / f"img_{i+1:02d}.png"

            try:
                self.generate_image(prompt, output_path)
                successful += 1

                # Rate limiting
                if i < len(prompts) - 1:
                    if provider == "leonardo":
                        time.sleep(settings.LEONARDO_RATE_LIMIT_SECONDS)
                    else:
                        time.sleep(2)

            except Exception as exc:
                print(f"\n! Failed to generate image {i+1}: {exc}")
                print(f"  Prompt was: {prompt[:120]}...")

        print(f"\nOK Successfully generated {successful}/{len(prompts)} images")
        return successful
