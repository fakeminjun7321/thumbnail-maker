from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps


ROOT = Path("/Users/minjun/coding/thumbnail-output")
AI_RAW = ROOT / "intermediate" / "ai_raw"
OUTPUT = ROOT / "output"
CONTACT = ROOT / "intermediate" / "contact"
CANVAS = (1280, 720)

TITLE = "산술회전"
SUBTITLE = "소수"
TITLE_FONT = Path("/System/Library/Fonts/Supplemental/AppleMyungjo.ttf")
SUBTITLE_FONT = Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")


@dataclass
class Spec:
    file: str
    bg: Path
    title_xy: tuple[int, int]
    subtitle_xy: tuple[int, int]
    title_size: int
    subtitle_size: int
    crop_bias: tuple[float, float]
    accent: tuple[int, int, int]
    title_fill: tuple[int, int, int]
    shade: tuple[int, int, int]


def fit_cover(img: Image.Image, bias: tuple[float, float]) -> Image.Image:
    src_w, src_h = img.size
    target_w, target_h = CANVAS
    scale = max(target_w / src_w, target_h / src_h)
    resized = img.resize((math.ceil(src_w * scale), math.ceil(src_h * scale)), Image.Resampling.LANCZOS)
    over_x = resized.width - target_w
    over_y = resized.height - target_h
    left = int(max(over_x, 0) * bias[0])
    top = int(max(over_y, 0) * bias[1])
    return resized.crop((left, top, left + target_w, top + target_h))


def f(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size=size, index=0)


def add_left_readability_field(img: Image.Image, x_stop: int = 720) -> Image.Image:
    overlay = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    px = overlay.load()
    for x in range(x_stop):
        alpha = int(170 * (1 - x / x_stop) ** 1.7)
        for y in range(CANVAS[1]):
            px[x, y] = (0, 0, 0, alpha)
    return Image.alpha_composite(img, overlay)


def add_film_finish(img: Image.Image, seed: int) -> Image.Image:
    img = ImageOps.autocontrast(img.convert("RGB"), cutoff=1)
    img = ImageEnhance.Color(img).enhance(0.92)
    img = ImageEnhance.Contrast(img).enhance(1.12)
    img = img.convert("RGBA")

    rng = np.random.default_rng(seed)
    noise = rng.normal(128, 18, (CANVAS[1], CANVAS[0])).clip(0, 255).astype(np.uint8)
    alpha = Image.fromarray(np.abs(noise.astype(np.int16) - 128).astype(np.uint8), "L").point(lambda p: int(p * 0.55))
    texture = Image.new("RGBA", CANVAS, (255, 255, 255, 14))
    texture.putalpha(alpha)
    img = Image.alpha_composite(img, texture)

    yy, xx = np.mgrid[0 : CANVAS[1], 0 : CANVAS[0]]
    dist = np.sqrt(((xx - 640) / 640) ** 2 + ((yy - 360) / 360) ** 2)
    vig_alpha = (np.clip((dist - 0.34) / 0.78, 0, 1) ** 1.6 * 135).astype(np.uint8)
    vig = np.zeros((CANVAS[1], CANVAS[0], 4), dtype=np.uint8)
    vig[:, :, 3] = vig_alpha
    return Image.alpha_composite(img, Image.fromarray(vig, "RGBA"))


def draw_spaced_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    spacing: int,
    stroke_width: int = 0,
    stroke_fill: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    x, y = xy
    left = x
    top = y
    right = x
    bottom = y
    for char in text:
        draw.text((x, y), char, font=font, fill=fill, stroke_width=stroke_width, stroke_fill=stroke_fill)
        bbox = draw.textbbox((x, y), char, font=font, stroke_width=stroke_width)
        right = max(right, bbox[2])
        bottom = max(bottom, bbox[3])
        top = min(top, bbox[1])
        x = bbox[2] + spacing
    return (left, top, right, bottom)


def compose(spec: Spec, index: int) -> dict[str, object]:
    img = Image.open(spec.bg).convert("RGB")
    img = fit_cover(img, spec.crop_bias).convert("RGBA")
    img = add_film_finish(img, 2900 + index)
    img = add_left_readability_field(img)

    draw = ImageDraw.Draw(img)
    title_font = f(TITLE_FONT if TITLE_FONT.exists() else SUBTITLE_FONT, spec.title_size)
    subtitle_font = f(SUBTITLE_FONT, spec.subtitle_size)

    x, y = spec.title_xy
    accent = spec.accent

    # Thin editorial framing, not a cartoon badge.
    draw.line((x - 4, y - 30, x - 4, y + 148), fill=accent + (220,), width=4)
    draw.line((x - 4, y + 165, x + 420, y + 165), fill=accent + (128,), width=2)
    draw.line((x + 6, y - 44, x + 268, y - 44), fill=(220, 181, 92, 150), width=1)

    shadow_fill = spec.shade + (210,)
    title_fill = spec.title_fill + (255,)
    # Layered but restrained: shadow, narrow stroke, then brass text.
    draw_spaced_text(draw, (x + 5, y + 7), TITLE, title_font, shadow_fill, spacing=2, stroke_width=3, stroke_fill=(0, 0, 0, 190))
    title_box = draw_spaced_text(
        draw,
        (x, y),
        TITLE,
        title_font,
        title_fill,
        spacing=2,
        stroke_width=2,
        stroke_fill=(11, 16, 18, 230),
    )
    draw_spaced_text(draw, (x, y), TITLE, title_font, (255, 238, 181, 95), spacing=2, stroke_width=0)

    sx, sy = spec.subtitle_xy
    sub_text = SUBTITLE
    sub_bbox = draw.textbbox((sx, sy), sub_text, font=subtitle_font, stroke_width=1)
    draw.rectangle((sx - 16, sy - 8, sub_bbox[2] + 16, sub_bbox[3] + 10), fill=(2, 7, 12, 172))
    draw.text((sx, sy), sub_text, font=subtitle_font, fill=(232, 241, 241, 245), stroke_width=1, stroke_fill=(0, 0, 0, 220))

    out = OUTPUT / spec.file
    img.convert("RGB").save(out, "PNG", optimize=True)
    warnings: list[str] = []
    if out.stat().st_size >= 2_000_000:
        warnings.append("file_size_over_2mb")
    return {
        "file": out.name,
        "source": "gpt_image_generated_background",
        "background_source": str(spec.bg.relative_to(ROOT)),
        "text_position": "left",
        "text_color": "#D8B15C muted_brass",
        "style_note": "mature dark supernatural anime poster; restrained typography; original non-franchise imagery",
        "warnings": warnings,
        "title_bounds": title_box,
        "subtitle_bounds": sub_bbox,
    }


def contact_sheet(paths: list[Path]) -> Path:
    thumbs = [Image.open(path).convert("RGB").resize((426, 240), Image.Resampling.LANCZOS) for path in paths]
    sheet = Image.new("RGB", (1278, 240), (4, 7, 10))
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, (i * 426, 0))
    out = CONTACT / "mature_contact_sheet.jpg"
    sheet.save(out, "JPEG", quality=94, optimize=True)
    return out


def main() -> None:
    specs = [
        Spec(
            "mature_thumbnail_01.png",
            AI_RAW / "mature_poster_01.png",
            (92, 280),
            (102, 470),
            112,
            40,
            (0.50, 0.50),
            (58, 217, 232),
            (214, 177, 92),
            (0, 0, 0),
        ),
        Spec(
            "mature_thumbnail_02.png",
            AI_RAW / "mature_poster_02.png",
            (92, 278),
            (102, 468),
            112,
            40,
            (0.50, 0.50),
            (189, 139, 73),
            (220, 186, 108),
            (0, 0, 0),
        ),
        Spec(
            "mature_thumbnail_03.png",
            AI_RAW / "mature_poster_03.png",
            (92, 280),
            (102, 470),
            112,
            40,
            (0.50, 0.50),
            (69, 214, 222),
            (212, 181, 105),
            (0, 0, 0),
        ),
    ]
    candidates = [compose(spec, i + 1) for i, spec in enumerate(specs)]
    sheet = contact_sheet([OUTPUT / spec.file for spec in specs])
    meta = {
        "generated_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "brief": {
            "title": TITLE,
            "subtitle": SUBTITLE,
            "topic": "산술회전과 소수",
            "tone": "mature dark supernatural anime poster",
            "style": "gpt-image generated background + restrained Korean title overlay",
        },
        "candidates": candidates,
        "font_used": {
            "title": str(TITLE_FONT),
            "subtitle": str(SUBTITLE_FONT),
        },
        "api_used": True,
        "gpt_image_mode": "built-in image_gen",
        "contact_sheet": str(sheet.relative_to(ROOT)),
    }
    (OUTPUT / "mature_thumbnail_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Generated mature thumbnails:")
    for spec in specs:
        print(OUTPUT / spec.file)
    print(sheet)
    print(OUTPUT / "mature_thumbnail_meta.json")


if __name__ == "__main__":
    main()
