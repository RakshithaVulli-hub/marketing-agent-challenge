"""On-demand, cached multimodal creative media inspector."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from code.models import AdCreative

from .llm_provider import LLMError, LLMProvider, LLMUsage


class MediaInspector:
    """Inspects ad images, carousels, and videos via LLMProvider with disk/memory caching."""

    def __init__(
        self,
        *,
        dataset_dir: Path,
        provider: LLMProvider | None,
        cache_path: Path | None = None,
    ) -> None:
        self.dataset_dir = dataset_dir.resolve()
        self.provider = provider
        self.cache_path = cache_path
        self._cache: dict[str, dict[str, Any]] = {}
        if self.cache_path and self.cache_path.is_file():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._cache = loaded
            except Exception:
                self._cache = {}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _cache_key(ad: AdCreative, focus_question: str) -> str:
        norm_q = " ".join(focus_question.strip().lower().split())
        raw = f"{ad.ad_id}|{','.join(ad.existing_media_files)}|{norm_q}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def inspect_ad(
        self,
        ad: AdCreative,
        focus_question: str = "Describe key visual elements, product/cup/item count, on-screen text, timestamps of key scenes if video, and any bundled offer details.",
    ) -> tuple[dict[str, Any], LLMUsage | None]:
        """Inspect creative media files for an ad; return observation dict and optional usage."""
        if ad.media_type == "text_only" or not ad.existing_media_files:
            return {
                "ad_id": ad.ad_id,
                "media_type": ad.media_type,
                "status": "no_media",
                "observation": "Text-only ad or no existing media files on disk.",
                "missing_files": ad.missing_media_files,
            }, None

        key = self._cache_key(ad, focus_question)
        if key in self._cache:
            cached = dict(self._cache[key])
            cached["cached"] = True
            return cached, None

        if self.provider is None:
            return {
                "ad_id": ad.ad_id,
                "media_type": ad.media_type,
                "status": "unavailable",
                "limitation": "No LLM provider configured for multimodal media inspection; rely on ad_copy, cta, and video_segment_metrics.",
                "media_files": ad.existing_media_files,
            }, None

        resolved_paths = [
            (self.dataset_dir / rel).resolve() for rel in ad.existing_media_files
        ]
        prompt = (
            f"Inspect the creative media for ad {ad.ad_id} (brand={ad.brand}, media_type={ad.media_type}).\n"
            f"Ad copy: {ad.ad_copy or '(none)'}\n"
            f"CTA: {ad.cta or '(none)'}\n"
            f"Question: {focus_question}\n"
            "Report only directly observable facts (visual layout, objects, counts, on-screen text, "
            "offer details, or approximate video scene timestamps). Do not invent metrics or unseen details."
        )
        try:
            resp = self.provider.inspect_media(prompt, resolved_paths)
            result = {
                "ad_id": ad.ad_id,
                "media_type": ad.media_type,
                "status": "inspected",
                "cached": False,
                "media_files": ad.existing_media_files,
                "observation": (resp.text or "").strip(),
            }
            self._cache[key] = result
            self._save_cache()
            return result, resp.usage
        except (LLMError, FileNotFoundError, OSError) as exc:
            return {
                "ad_id": ad.ad_id,
                "media_type": ad.media_type,
                "status": "unavailable",
                "limitation": f"Media inspection unavailable ({exc}); continue using ad_copy, cta, and structured metrics.",
                "media_files": ad.existing_media_files,
            }, None
