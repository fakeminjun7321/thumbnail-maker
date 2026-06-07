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

FONT_CANDIDATES = [
    Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
    Path("/Library/Fonts/AppleGothic.ttf"),
    Path("/System/Library/Fonts/Supplemental/AppleGothic.ttf"),
]


@dataclass
class Spec:
    name: str
    background: Path
    title_xy: tuple[int, int]
    subtitle_xy: tuple[int, int]
    title_size: int
    subtitle_size: int
    title_fill: tuple[int, int, int]
    subtitle_fill: tuple[int, int, int]
    stroke_fill: tuple[int, int, int]
    glow_fill: tuple[int, int, int]
    crop_bias: tuple[float, float]


def font_path() -> Path:
    for candidate in FONT_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Korean font not found.")


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path()), size=size, index=0)


def fit_cover(img: Image.Image, bias: tuple[float, float]) -> Image.Image:
    src_w, src_h = img.size
    target_w, target_h = CANVAS
    scale = max(target_w / src_w, target_h / src_h)
    resized = img.resize((math.ceil(src_w * scale), math.ceil(src_h * scale)), Image.Resampling.LANCZOS)
    over_x = max(resized.width - target_w, 0)
    over_y = max(resized.height - target_h, 0)
    left = int(over_x * bias[0])
    top = int(over_y * bias[1])
    return resized.crop((left, top, left + target_w, top + target_h))


def title_background(img: Image.Image, center: tuple[int, int], size: tuple[int, int]) -> Image.Image:
    overlay = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    cx, cy = center
    w, h = size
    for i in range(34):
        pad = i * 3
        alpha = max(0, 128 - i * 4)
        draw.rounded_rectangle(
            (cx - w // 2 - pad, cy - h // 2 - pad, cx + w // 2 + pad, cy + h // 2 + pad),
            radius=22 + pad // 2,
            fill=(0, 4, 16, alpha),
        )
    return Image.alpha_composite(img, overlay)


def add_logo_like_strokes(img: Image.Image, spec: Spec) -> Image.Image:
    layer = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    rng = np.random.default_rng(abs(hash(spec.name)) % (2**32))
    x, y = spec.title_xy
    for _ in range(20):
        sx = x + int(rng.integers(-42, 510))
        sy = y + int(rng.integers(-20, 150))
        ex = sx + int(rng.integers(-75, 110))
        ey = sy + int(rng.integers(-30, 44))
        color = spec.glow_fill + (int(rng.integers(65, 140)),)
        draw.line((sx, sy, ex, ey), fill=color, width=int(rng.integers(2, 5)))
    layer = layer.filter(ImageFilter.GaussianBlur(0.25))
    return Image.alpha_composite(img, layer)


def draw_text_with_glow(
    img: Image.Image,
    xy: tuple[int, int],
    text: str,
    text_font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    stroke: tuple[int, int, int],
    glow: tuple[int, int, int],
    stroke_width: int,
    glow_width: int,
) -> tuple[int, int, int, int]:
    glow_layer = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    gd.text(xy, text, font=text_font, fill=glow + (230,), stroke_width=glow_width, stroke_fill=glow + (215,))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(8))
    img.alpha_composite(glow_layer)

    draw = ImageDraw.Draw(img)
    shadow_offset = (xy[0] + 6, xy[1] + 8)
    draw.text(shadow_offset, text, font=text_font, fill=(0, 0, 0, 175), stroke_width=stroke_width + 2, stroke_fill=(0, 0, 0, 180))
    draw.text(xy, text, font=text_font, fill=fill, stroke_width=stroke_width, stroke_fill=stroke)
    return draw.textbbox(xy, text, font=text_font, stroke_width=stroke_width)


def gold_gradient_text(
    img: Image.Image,
    xy: tuple[int, int],
    text: str,
    text_font: ImageFont.FreeTypeFont,
    stroke: tuple[int, int, int],
    glow: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    mask = Image.new("L", CANVAS, 0)
    md = ImageDraw.Draw(mask)
    stroke_w = 10
    md.text(xy, text, font=text_font, fill=255, stroke_width=stroke_w, stroke_fill=255)
    bbox = md.textbbox(xy, text, font=text_font, stroke_width=stroke_w)

    glow_layer = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    gd.text(xy, text, font=text_font, fill=glow + (245,), stroke_width=20, stroke_fill=glow + (230,))
    img.alpha_composite(glow_layer.filter(ImageFilter.GaussianBlur(8)))

    draw = ImageDraw.Draw(img)
    draw.text((xy[0] + 7, xy[1] + 9), text, font=text_font, fill=(0, 0, 0, 210), stroke_width=15, stroke_fill=(0, 0, 0, 220))
    draw.text(xy, text, font=text_font, fill=(246, 213, 104), stroke_width=stroke_w + 4, stroke_fill=stroke)

    grad = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    arr = np.zeros((CANVAS[1], CANVAS[0], 4), dtype=np.uint8)
    top = np.array([255, 241, 162], dtype=np.float32)
    mid = np.array([205, 149, 46], dtype=np.float32)
    bottom = np.array([91, 63, 28], dtype=np.float32)
    y0, y1 = bbox[1], max(bbox[3], bbox[1] + 1)
    for y in range(max(0, y0), min(CANVAS[1], y1)):
        t = (y - y0) / (y1 - y0)
        if t < 0.48:
            color = top * (1 - t / 0.48) + mid * (t / 0.48)
        else:
            color = mid * (1 - (t - 0.48) / 0.52) + bottom * ((t - 0.48) / 0.52)
        arr[y, :, :3] = color.astype(np.uint8)
        arr[y, :, 3] = 255
    grad = Image.fromarray(arr, "RGBA")
    text_only = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    text_only.paste(grad, (0, 0), mask)
    img.alpha_composite(text_only)
    draw = ImageDraw.Draw(img)
    draw.text(xy, text, font=text_font, fill=(255, 236, 150, 255), stroke_width=3, stroke_fill=(42, 28, 12, 255))
    return bbox


def compose(spec: Spec) -> dict[str, object]:
    img = Image.open(spec.background).convert("RGB")
    img = fit_cover(img, spec.crop_bias).convert("RGBA")
    img = ImageEnhance.Contrast(img).enhance(1.10)
    img = ImageEnhance.Color(img).enhance(1.08)
    img = ImageOps.autocontrast(img.convert("RGB"), cutoff=1).convert("RGBA")
    img = title_background(img, (spec.title_xy[0] + 245, spec.title_xy[1] + 82), (610, 250))
    img = add_logo_like_strokes(img, spec)

    title_box = gold_gradient_text(img, spec.title_xy, "산술회전", font(spec.title_size), spec.stroke_fill, spec.glow_fill)
    sub_box = draw_text_with_glow(
        img,
        spec.subtitle_xy,
        "소수",
        font(spec.subtitle_size),
        spec.subtitle_fill,
        spec.stroke_fill,
        spec.glow_fill,
        6,
        10,
    )

    out = OUTPUT / spec.name
    out.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out, "PNG", optimize=True)
    warnings = []
    if out.stat().st_size >= 2_000_000:
        warnings.append("file_size_over_2mb")
    return {
        "file": out.name,
        "source": "gpt_image_generated_background",
        "background_source": str(spec.background.relative_to(ROOT)),
        "text_color": "#D6A23A_gold_gradient",
        "subtitle_color": "#FFFFFF",
        "text_position": "center-left",
        "style_note": "dark supernatural anime-poster tone from user references; original characters/background only",
        "warnings": warnings,
        "title_bounds": title_box,
        "subtitle_bounds": sub_box,
    }


def contact_sheet(paths: list[Path]) -> Path:
    thumbs = [Image.open(path).convert("RGB").resize((426, 240), Image.Resampling.LANCZOS) for path in paths]
    sheet = Image.new("RGB", (1278, 240), (5, 7, 14))
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, (i * 426, 0))
    out = CONTACT / "ai_poster_contact_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "JPEG", quality=92, optimize=True)
    return out


def main() -> None:
    specs = [
        Spec(
            "thumbnail_01.png",
            AI_RAW / "ai_poster_01.png",
            (136, 282),
            (420, 445),
            128,
            58,
            (236, 190, 72),
            (255, 255, 255),
            (17, 15, 15),
            (77, 236, 255),
            (0.55, 0.50),
        ),
        Spec(
            "thumbnail_02.png",
            AI_RAW / "ai_poster_02.png",
            (120, 286),
            (404, 450),
            126,
            58,
            (236, 190, 72),
            (255, 255, 255),
            (19, 14, 10),
            (164, 83, 255),
            (0.48, 0.50),
        ),
        Spec(
            "thumbnail_03.png",
            AI_RAW / "ai_poster_03.png",
            (126, 288),
            (410, 452),
            124,
            58,
            (236, 190, 72),
            (255, 255, 255),
            (16, 16, 18),
            (66, 245, 229),
            (0.52, 0.50),
        ),
    ]
    candidates = [compose(spec) for spec in specs]
    sheet = contact_sheet([OUTPUT / spec.name for spec in specs])
    meta = {
        "generated_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "brief": {
            "title": "산술회전",
            "subtitle": "소수",
            "topic": "산술회전과 소수",
            "tone": "dark supernatural anime poster",
            "style": "gpt-image generated background + local Korean title overlay",
        },
        "candidates": candidates,
        "font_used": str(font_path()),
        "api_used": True,
        "gpt_image_mode": "built-in image_gen",
        "contact_sheet": str(sheet.relative_to(ROOT)),
    }
    (OUTPUT / "thumbnail_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== THUMBNAIL GENERATION COMPLETE ===")
    print(f"Generated: {len(candidates)} candidates")
    print("  - 3 from GPT image backgrounds + local Korean title overlay")
    print(f"Font: {font_path()}")
    print(f"Contact sheet: {sheet}")
    for candidate in candidates:
        print(f"  {OUTPUT / candidate['file']} warnings={candidate['warnings']}")
    print(f"  {OUTPUT / 'thumbnail_meta.json'}")


if __name__ == "__main__":
    main()
