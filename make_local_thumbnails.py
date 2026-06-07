from __future__ import annotations

import json
import math
import os
import subprocess
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps


VIDEO_PATH = Path("/Users/minjun/Movies/CapCut/산술회전-소수.mov")
INSTRUCTIONS_PATH = Path("/Users/minjun/Downloads/THUMBNAIL_INSTRUCTIONS.md")
ROOT = Path("/Users/minjun/coding/thumbnail-output")
OUTPUT = ROOT / "output"
INTERMEDIATE = ROOT / "intermediate"
BEST_FRAMES = INTERMEDIATE / "best_frames"
CONTACT = INTERMEDIATE / "contact"
AI_RAW = INTERMEDIATE / "ai_raw"
RUN_LOG = INTERMEDIATE / "run.log"

CANVAS = (1280, 720)
SAFE = 60
FONT_CANDIDATES = [
    Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
    Path("/Library/Fonts/AppleGothic.ttf"),
    Path("/System/Library/Fonts/Supplemental/AppleGothic.ttf"),
    Path("/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"),
    Path("C:/Windows/Fonts/malgun.ttf"),
]


@dataclass
class FrameScore:
    path: Path
    score: float
    faces: int
    face_area: int
    sharpness: float
    brightness: float


@dataclass
class CandidateSpec:
    index: int
    position: str
    title_fill: tuple[int, int, int]
    subtitle_fill: tuple[int, int, int]
    stroke_fill: tuple[int, int, int]
    accent_fill: tuple[int, int, int]
    energy_fill: tuple[int, int, int]
    secondary_energy_fill: tuple[int, int, int]
    zoom: float
    crop_bias_x: float
    crop_bias_y: float


def log(message: str) -> None:
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with RUN_LOG.open("a", encoding="utf-8") as f:
        f.write(message + "\n")
    print(message)


def run(cmd: list[str]) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def ensure_dirs() -> None:
    for path in (OUTPUT, BEST_FRAMES, CONTACT, AI_RAW):
        path.mkdir(parents=True, exist_ok=True)
    RUN_LOG.write_text("", encoding="utf-8")


def ffprobe_duration(path: Path) -> float:
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    )
    return float(result.strip())


def extract_frames(video: Path, duration: float) -> None:
    existing = sorted(BEST_FRAMES.glob("frame_*.jpg"))
    if len(existing) >= 9:
        log(f"Reusing {len(existing)} extracted frames.")
        return

    interval = max(duration / 9.0, 1.0)
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-vf",
            f"fps=1/{interval:.3f},scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
            "-frames:v",
            "10",
            "-q:v",
            "2",
            str(BEST_FRAMES / "frame_%02d.jpg"),
        ]
    )


def choose_font() -> Path:
    for font in FONT_CANDIDATES:
        if font.exists():
            log(f"Font selected: {font}")
            return font
    raise FileNotFoundError("No Korean font found.")


def parse_brief(video: Path) -> dict[str, str]:
    stem = unicodedata.normalize("NFC", video.stem)
    parts = [part.strip() for part in stem.replace("_", "-").split("-") if part.strip()]
    title = parts[0] if parts else stem
    subtitle = parts[1] if len(parts) > 1 else ""
    topic = "과 ".join(parts) if len(parts) > 1 else title
    return {
        "title": title,
        "subtitle": subtitle,
        "topic": topic,
        "tone": "bright",
        "style": "mixed",
        "source": "video_filename",
    }


def score_frames() -> list[FrameScore]:
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    scores: list[FrameScore] = []

    for frame in sorted(BEST_FRAMES.glob("frame_*.jpg")):
        img = cv2.imread(str(frame))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        face_area = int(sum(w * h for (_, _, w, h) in faces))
        score = sharpness * 0.4 + face_area * 0.5 + brightness * 0.1
        scores.append(
            FrameScore(
                path=frame,
                score=score,
                faces=len(faces),
                face_area=face_area,
                sharpness=sharpness,
                brightness=brightness,
            )
        )

    scores.sort(key=lambda item: item.score, reverse=True)
    for rank, item in enumerate(scores, 1):
        log(
            f"Frame rank {rank}: {item.path.name}, score={item.score:.1f}, "
            f"faces={item.faces}, face_area={item.face_area}, sharpness={item.sharpness:.1f}, "
            f"brightness={item.brightness:.1f}"
        )
    return scores


def fit_cover(img: Image.Image, size: tuple[int, int], zoom: float, bias_x: float, bias_y: float) -> Image.Image:
    target_w, target_h = size
    src_w, src_h = img.size
    scale = max(target_w / src_w, target_h / src_h) * zoom
    resized = img.resize((math.ceil(src_w * scale), math.ceil(src_h * scale)), Image.Resampling.LANCZOS)
    over_x = max(resized.width - target_w, 0)
    over_y = max(resized.height - target_h, 0)
    left = int(over_x * bias_x)
    top = int(over_y * bias_y)
    return resized.crop((left, top, left + target_w, top + target_h))


def add_gradient(img: Image.Image, position: str) -> Image.Image:
    overlay = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    px = overlay.load()
    width, height = CANVAS

    for x in range(width):
        for y in range(height):
            if position == "left":
                alpha = int(max(0, 210 * (1 - x / 760)))
            elif position == "right":
                alpha = int(max(0, 210 * (x - 520) / 760))
            else:
                cx = abs(x - width / 2) / (width / 2)
                cy = abs(y - height / 2) / (height / 2)
                alpha = int(max(0, 150 * (1 - max(cx * 0.85, cy * 0.55))))
            if alpha:
                px[x, y] = (0, 0, 0, min(alpha, 210))

    return Image.alpha_composite(img.convert("RGBA"), overlay)


def add_anime_poster_grade(img: Image.Image, spec: CandidateSpec) -> Image.Image:
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    lum = arr.mean(axis=2, keepdims=True)
    shadow_mask = np.clip((170 - lum) / 170, 0, 1)
    highlight_mask = np.clip((lum - 120) / 135, 0, 1)
    shadow_tint = np.array(spec.energy_fill, dtype=np.float32).reshape(1, 1, 3)
    highlight_tint = np.array(spec.secondary_energy_fill, dtype=np.float32).reshape(1, 1, 3)
    arr = arr * (1 - shadow_mask * 0.32) + shadow_tint * (shadow_mask * 0.32)
    arr = arr * (1 - highlight_mask * 0.10) + highlight_tint * (highlight_mask * 0.10)
    arr = np.clip(arr * 0.84 + 8, 0, 255)
    graded = Image.fromarray(arr.astype(np.uint8), "RGB")
    graded = ImageEnhance.Contrast(graded).enhance(1.38)
    graded = ImageEnhance.Color(graded).enhance(1.34)
    graded = ImageEnhance.Sharpness(graded).enhance(1.28)
    return ImageOps.posterize(graded, 6).convert("RGBA")


def add_vignette(img: Image.Image, strength: int = 155) -> Image.Image:
    width, height = CANVAS
    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width / 2) / (width / 2)
    ny = (yy - height / 2) / (height / 2)
    dist = np.sqrt(nx * nx + ny * ny)
    alpha = np.clip((dist - 0.28) / 0.72, 0, 1) ** 1.7
    alpha = (alpha * strength).astype(np.uint8)
    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    overlay[:, :, 3] = alpha
    return Image.alpha_composite(img.convert("RGBA"), Image.fromarray(overlay, "RGBA"))


def add_noise_texture(img: Image.Image, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    width, height = CANVAS
    noise = rng.normal(128, 34, (height, width)).clip(0, 255).astype(np.uint8)
    noise_img = Image.fromarray(noise, "L").filter(ImageFilter.GaussianBlur(0.35))
    overlay = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    overlay.putalpha(noise_img.point(lambda p: int(abs(p - 128) * 0.9)))
    dark = Image.new("RGBA", CANVAS, (0, 0, 0, 34))
    light = Image.new("RGBA", CANVAS, (255, 255, 255, 18))
    textured = Image.alpha_composite(img.convert("RGBA"), Image.composite(light, dark, noise_img))
    return Image.alpha_composite(textured, overlay)


def add_poster_graphics(img: Image.Image, spec: CandidateSpec) -> Image.Image:
    layer = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    width, height = CANVAS
    rng = np.random.default_rng(1000 + spec.index)

    if spec.position == "left":
        focus = (int(width * 0.74), int(height * 0.47))
        text_side = "left"
    elif spec.position == "right":
        focus = (int(width * 0.30), int(height * 0.47))
        text_side = "right"
    else:
        focus = (int(width * 0.50), int(height * 0.47))
        text_side = "center"

    slash_color = spec.energy_fill + (100,)
    if text_side == "left":
        draw.polygon([(0, 0), (255, 0), (90, height), (0, height)], fill=slash_color)
    elif text_side == "right":
        draw.polygon([(width - 255, 0), (width, 0), (width, height), (width - 90, height)], fill=slash_color)
    else:
        draw.polygon([(365, 0), (485, 0), (900, height), (780, height)], fill=slash_color)

    ring_color = spec.secondary_energy_fill + (120,)
    for radius, alpha in ((210, 72), (145, 92), (86, 116)):
        box = (focus[0] - radius, focus[1] - radius, focus[0] + radius, focus[1] + radius)
        draw.ellipse(box, outline=spec.secondary_energy_fill + (alpha,), width=4)

    for _ in range(28):
        angle = rng.uniform(-0.7, 0.7)
        length = rng.uniform(260, 760)
        side = rng.choice([-1, 1])
        start_x = focus[0] + side * rng.uniform(20, 120)
        start_y = focus[1] + rng.uniform(-180, 180)
        end_x = start_x + math.cos(angle) * length * side
        end_y = start_y + math.sin(angle) * length + rng.uniform(-80, 80)
        color = spec.energy_fill if rng.random() > 0.42 else spec.secondary_energy_fill
        alpha = int(rng.uniform(65, 145))
        width_line = int(rng.integers(2, 7))
        draw.line((start_x, start_y, end_x, end_y), fill=color + (alpha,), width=width_line)

    for _ in range(22):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        dx = int(rng.integers(-80, 80))
        dy = int(rng.integers(-40, 40))
        draw.line((x, y, x + dx, y + dy), fill=(255, 255, 255, int(rng.integers(18, 56))), width=1)

    layer = layer.filter(ImageFilter.GaussianBlur(0.28))
    return Image.alpha_composite(img.convert("RGBA"), layer)


def text_bbox(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, stroke: int = 0) -> tuple[int, int, int, int]:
    return draw.textbbox((0, 0), text, font=font, stroke_width=stroke)


def split_korean_text(text: str) -> list[str]:
    if " " in text.strip():
        return text.strip().split()
    midpoint = len(text) // 2
    return [text[:midpoint], text[midpoint:]] if len(text) > 7 else [text]


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int, stroke: int) -> list[str]:
    words = split_korean_text(text)
    lines: list[str] = []
    current = ""
    for word in words:
        test = word if not current else current + " " + word
        if text_bbox(draw, test, font, stroke)[2] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def make_font(font_path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path), size=size, index=0)


def draw_thumbnail(
    frame: Path,
    out_path: Path,
    brief: dict[str, str],
    font_path: Path,
    spec: CandidateSpec,
) -> dict[str, object]:
    img = Image.open(frame).convert("RGB")
    img = fit_cover(img, CANVAS, zoom=spec.zoom, bias_x=spec.crop_bias_x, bias_y=spec.crop_bias_y)
    img = add_anime_poster_grade(img, spec)
    img = add_gradient(img, spec.position)
    img = add_poster_graphics(img, spec)
    img = add_vignette(img)
    img = add_noise_texture(img, seed=spec.index)

    draw = ImageDraw.Draw(img)
    title = brief["title"]
    subtitle = brief["subtitle"]

    max_width = 560 if spec.position in {"left", "right"} else 780
    title_size = 154 if len(title) <= 5 else 128 if len(title) <= 10 else 96
    stroke = 10
    title_font = make_font(font_path, title_size)
    lines = wrap_text(draw, title, title_font, max_width=max_width, stroke=stroke)
    while any(text_bbox(draw, line, title_font, stroke)[2] > max_width for line in lines) and title_size > 74:
        title_size -= 6
        title_font = make_font(font_path, title_size)
        lines = wrap_text(draw, title, title_font, max_width=max_width, stroke=stroke)

    sub_font = make_font(font_path, 72 if len(subtitle) <= 5 else 58)
    line_gap = 8
    title_height = sum(text_bbox(draw, line, title_font, stroke)[3] - text_bbox(draw, line, title_font, stroke)[1] for line in lines)
    sub_h = text_bbox(draw, subtitle, sub_font, 7)[3] if subtitle else 0
    total_h = title_height + line_gap * (len(lines) - 1) + (34 + sub_h if subtitle else 0)
    y = int((CANVAS[1] - total_h) / 2) - 12

    if spec.position == "left":
        x_anchor = SAFE + 10
        align = "left"
        accent_x = SAFE
    elif spec.position == "right":
        x_anchor = CANVAS[0] - SAFE - 10
        align = "right"
        accent_x = CANVAS[0] - SAFE - 14
    else:
        x_anchor = CANVAS[0] // 2
        align = "center"
        accent_x = CANVAS[0] // 2 - 120

    if spec.position in {"left", "right"}:
        draw.rounded_rectangle(
            (accent_x, y - 20, accent_x + (12 if spec.position == "left" else 14), y + total_h + 18),
            radius=6,
            fill=spec.accent_fill + (230,),
        )
    else:
        draw.rounded_rectangle((accent_x, y - 18, accent_x + 240, y - 6), radius=6, fill=spec.accent_fill + (235,))

    text_bounds: list[tuple[int, int, int, int]] = []
    cursor_y = y
    for line in lines:
        bbox = text_bbox(draw, line, title_font, stroke)
        line_w = bbox[2] - bbox[0]
        line_h = bbox[3] - bbox[1]
        if align == "left":
            x = x_anchor
        elif align == "right":
            x = x_anchor - line_w
        else:
            x = x_anchor - line_w // 2
        glow = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
        glow_draw = ImageDraw.Draw(glow)
        glow_draw.text(
            (x, cursor_y),
            line,
            font=title_font,
            fill=spec.title_fill + (230,),
            stroke_width=18,
            stroke_fill=spec.energy_fill + (210,),
        )
        glow = glow.filter(ImageFilter.GaussianBlur(9))
        img.alpha_composite(glow)
        draw = ImageDraw.Draw(img)
        draw.text(
            (x, cursor_y),
            line,
            font=title_font,
            fill=spec.title_fill,
            stroke_width=stroke,
            stroke_fill=spec.stroke_fill,
        )
        text_bounds.append((x, cursor_y, x + line_w, cursor_y + line_h))
        cursor_y += line_h + line_gap

    if subtitle:
        cursor_y += 28
        bbox = text_bbox(draw, subtitle, sub_font, 7)
        sub_w = bbox[2] - bbox[0]
        sub_h = bbox[3] - bbox[1]
        if align == "left":
            x = x_anchor + 8
        elif align == "right":
            x = x_anchor - sub_w - 8
        else:
            x = x_anchor - sub_w // 2
        glow = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
        glow_draw = ImageDraw.Draw(glow)
        glow_draw.text(
            (x, cursor_y),
            subtitle,
            font=sub_font,
            fill=spec.subtitle_fill + (220,),
            stroke_width=12,
            stroke_fill=spec.secondary_energy_fill + (190,),
        )
        glow = glow.filter(ImageFilter.GaussianBlur(6))
        img.alpha_composite(glow)
        draw = ImageDraw.Draw(img)
        draw.text(
            (x, cursor_y),
            subtitle,
            font=sub_font,
            fill=spec.subtitle_fill,
            stroke_width=7,
            stroke_fill=spec.stroke_fill,
        )
        text_bounds.append((x, cursor_y, x + sub_w, cursor_y + sub_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out_path, "PNG", optimize=True)
    return {
        "file": out_path.name,
        "source": "local_composite",
        "frame_source": str(frame.relative_to(ROOT)),
        "text_color": rgb_to_hex(spec.title_fill),
        "subtitle_color": rgb_to_hex(spec.subtitle_fill),
        "stroke_color": rgb_to_hex(spec.stroke_fill),
        "text_position": spec.position,
        "crop_zoom": spec.zoom,
        "style_note": "dark supernatural anime-poster inspired; no copyrighted characters, logos, or franchise marks used",
        "text_bounds": text_bounds,
    }


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#" + "".join(f"{v:02X}" for v in rgb)


def validate(path: Path, text_bounds: list[tuple[int, int, int, int]]) -> list[str]:
    warnings: list[str] = []
    with Image.open(path) as img:
        if img.size != CANVAS:
            warnings.append("wrong_resolution")
    if path.stat().st_size >= 2_000_000:
        warnings.append("file_size_over_2mb")
    for left, top, right, bottom in text_bounds:
        if left < 30 or top < 30 or right > CANVAS[0] - 30 or bottom > CANVAS[1] - 30:
            warnings.append("safe_zone")
            break
    return warnings


def make_contact_sheet(paths: list[Path]) -> Path:
    thumbs = [Image.open(path).convert("RGB").resize((320, 180), Image.Resampling.LANCZOS) for path in paths]
    sheet = Image.new("RGB", (960, 360), (18, 18, 18))
    for idx, thumb in enumerate(thumbs[:6]):
        x = (idx % 3) * 320
        y = (idx // 3) * 180
        sheet.paste(thumb, (x, y))
    out = CONTACT / "thumbnail_contact_sheet.jpg"
    sheet.save(out, "JPEG", quality=92, optimize=True)
    return out


def main() -> None:
    ensure_dirs()
    start = datetime.now(ZoneInfo("Asia/Seoul"))
    log("=== THUMBNAIL GENERATION START ===")
    log(f"Instructions: {INSTRUCTIONS_PATH}")
    log(f"Video: {VIDEO_PATH}")
    api_used = bool(os.environ.get("OPENAI_API_KEY"))
    if not api_used:
        log("OPENAI_API_KEY not found; using local-composite fallback only.")

    duration = ffprobe_duration(VIDEO_PATH)
    log(f"Duration: {duration:.1f}s")
    extract_frames(VIDEO_PATH, duration)
    font_path = choose_font()
    brief = parse_brief(VIDEO_PATH)
    (INTERMEDIATE / "brief_final.json").write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")

    scores = score_frames()
    selected = scores[:6] if len(scores) >= 6 else scores
    specs = [
        CandidateSpec(1, "left", (255, 255, 255), (255, 214, 10), (0, 0, 0), (160, 64, 255), (95, 255, 236), 1.08, 0.50, 0.45),
        CandidateSpec(2, "right", (255, 214, 10), (255, 255, 255), (0, 0, 0), (65, 235, 255), (180, 78, 255), 1.14, 0.42, 0.48),
        CandidateSpec(3, "center", (255, 255, 255), (255, 214, 10), (10, 10, 10), (240, 54, 255), (63, 255, 194), 1.03, 0.50, 0.50),
        CandidateSpec(4, "left", (255, 255, 255), (255, 230, 110), (84, 0, 0), (255, 44, 120), (87, 221, 255), 1.16, 0.36, 0.50),
        CandidateSpec(5, "right", (255, 255, 255), (255, 214, 10), (0, 0, 0), (116, 79, 255), (255, 69, 158), 1.12, 0.62, 0.44),
        CandidateSpec(6, "left", (255, 214, 10), (255, 255, 255), (0, 0, 0), (40, 255, 210), (175, 82, 222), 1.02, 0.50, 0.50),
    ]

    candidates: list[dict[str, object]] = []
    output_paths: list[Path] = []
    for i, frame_score in enumerate(selected, 1):
        spec = specs[i - 1]
        out_path = OUTPUT / f"thumbnail_{i:02d}.png"
        info = draw_thumbnail(frame_score.path, out_path, brief, font_path, spec)
        info["frame_score"] = {
            "score": round(frame_score.score, 2),
            "faces": frame_score.faces,
            "face_area": frame_score.face_area,
            "sharpness": round(frame_score.sharpness, 2),
            "brightness": round(frame_score.brightness, 2),
        }
        info["warnings"] = validate(out_path, info["text_bounds"])
        candidates.append(info)
        output_paths.append(out_path)
        log(f"Wrote {out_path} warnings={info['warnings']}")

    contact_sheet = make_contact_sheet(output_paths)
    log(f"Wrote contact sheet: {contact_sheet}")

    meta = {
        "generated_at": start.isoformat(),
        "brief": brief,
        "candidates": candidates,
        "font_used": str(font_path),
        "api_used": False,
        "video": str(VIDEO_PATH),
        "instructions": str(INSTRUCTIONS_PATH),
        "contact_sheet": str(contact_sheet.relative_to(ROOT)),
    }
    (OUTPUT / "thumbnail_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    generated = len(candidates)
    warnings = [(item["file"], item["warnings"]) for item in candidates if item["warnings"]]
    elapsed = (datetime.now(ZoneInfo("Asia/Seoul")) - start).total_seconds()
    log("=== THUMBNAIL GENERATION COMPLETE ===")
    log(f"Generated: {generated} candidates")
    log(f"  - {generated} from video frames + local composite")
    log(f"Best frames extracted: {len(list(BEST_FRAMES.glob('frame_*.jpg')))} (from {duration / 60:.1f} min video)")
    log(f"Font: {font_path}")
    log(f"Warnings: {warnings if warnings else 'none'}")
    log(f"Total time: {elapsed:.1f}s")
    log("Output:")
    for out_path in output_paths:
        log(f"  {out_path}")
    log(f"  {OUTPUT / 'thumbnail_meta.json'}")


if __name__ == "__main__":
    main()
