#!/usr/bin/env python3
"""Generate 1200x630 (2x supersampled) Open Graph social preview PNGs for skills.renaissancelabs.eu.

Matches the Renaissance Labs Skills visual system:
  - Warm paper (#fdfaf3), soft card (#f7f1e4), deep ink (#1c1a17)
  - Editorial gold (#9a7a48), Renaissance green (#1f6f43), dark code bar (#211e1a)
  - Serif display title (Georgia / New York), clean sans body, Menlo monospace install bar
"""
from __future__ import annotations

import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

SERIF_BOLD = [
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    "/System/Library/Fonts/NewYork.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
]
SERIF_ITALIC = [
    "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
    "/System/Library/Fonts/NewYorkItalic.ttf",
]
SANS_BOLD = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
SANS_REG = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
MONO_REG = [
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]

# Palette matching tools/build.py CSS
PAPER = (253, 250, 243)       # #fdfaf3
CARD = (247, 241, 228)        # #f7f1e4
INK = (28, 26, 23)            # #1c1a17
INK_SOFT = (98, 91, 82)       # #625b52
INK_FAINT = (149, 140, 128)   # #958c80
RULE = (230, 223, 209)        # #e6dfd1
RULE_STRONG = (213, 203, 184) # #d5cbb8
GOLD = (154, 122, 72)         # #9a7a48
GREEN = (31, 111, 67)         # #1f6f43
GREEN_BG = (231, 243, 236)
CODE_BG = (33, 30, 26)        # #211e1a
CODE_INK = (239, 232, 218)    # #efe8da
CODE_DIM = (167, 157, 140)    # #a79d8c

CAT_ACCENT = {
    "trust": ((31, 111, 67), (231, 243, 236)),       # Renaissance green
    "data": ((35, 86, 134), (231, 240, 248)),        # Nordic slate blue
    "compute": ((154, 122, 72), (247, 239, 223)),    # Editorial gold
    "media": ((142, 68, 92), (246, 233, 238)),       # Warm plum
    "other": ((98, 91, 82), (240, 235, 226)),        # Warm ink
}


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: int, max_lines: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip()
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines - 1:
                break
    if cur:
        # Handle remaining words if we hit max_lines - 1
        consumed = sum(len(l.split()) for l in lines)
        rem = " ".join(words[consumed:])
        if rem:
            # Ellipsize if too wide
            while rem:
                bbox = draw.textbbox((0, 0), rem, font=font)
                if (bbox[2] - bbox[0]) <= max_w:
                    break
                parts = rem.split()
                if len(parts) <= 1:
                    rem = rem[:-2] + "…"
                    break
                rem = " ".join(parts[:-1]) + "…"
            lines.append(rem)
    return lines[:max_lines]


def _draw_pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, bg, fg, font, pad_x=28, pad_y=12, outline=None) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    w, h = tw + pad_x * 2, th + pad_y * 2
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=bg, outline=outline, width=2 if outline else 0)
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, fill=fg, font=font)
    return w


def _rounded_mark(mark_path: Path, size: int) -> Image.Image | None:
    if not mark_path or not mark_path.is_file():
        return None
    im = Image.open(mark_path).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    return im


def _fit_font(draw: ImageDraw.ImageDraw, text: str, candidates: list[str], max_w: int, start: int, minimum: int):
    size = start
    while size >= minimum:
        f = _load_font(candidates, size)
        bbox = draw.textbbox((0, 0), text, font=f)
        if (bbox[2] - bbox[0]) <= max_w:
            return f
        size -= 6
    return _load_font(candidates, minimum)


def _draw_subtle_grid(img: Image.Image):
    """Very light editorial dot/rule texture on the right margin."""
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for gx in range(1820, 2320, 48):
        for gy in range(120, 960, 48):
            od.ellipse((gx - 3, gy - 3, gx + 3, gy + 3), fill=(154, 122, 72, 34))
    img.alpha_composite(overlay)


def render_skill_card(skill: dict, mark_path: Path | None, out_path: Path) -> None:
    W, H = 2400, 1260
    img = Image.new("RGBA", (W, H), PAPER + (255,))
    _draw_subtle_grid(img)
    draw = ImageDraw.Draw(img)

    cat_fg, cat_bg = CAT_ACCENT.get(skill.get("category_slug", "other"), CAT_ACCENT["other"])

    # Top editorial gold + category accent bar
    draw.rectangle((0, 0, W, 22), fill=GOLD)
    draw.rectangle((0, 0, 560, 22), fill=cat_fg)

    # Outer warm paper frame card
    draw.rounded_rectangle((68, 76, W - 68, H - 68), radius=36, fill=CARD, outline=RULE_STRONG, width=3)

    # Header: mark + brand eyebrow + category pill on right
    mark = _rounded_mark(mark_path, 88)
    hx = 136
    if mark:
        img.alpha_composite(mark, (hx, 132))
        hx += 114
    f_brand = _load_font(MONO_REG, 32)
    f_subbrand = _load_font(SANS_REG, 28)
    draw.text((hx, 140), "RENAISSANCE LABS  ·  OPEN AGENT SKILLS", fill=GOLD, font=f_brand)
    draw.text((hx, 184), "skills.renaissancelabs.eu", fill=INK_FAINT, font=f_subbrand)

    f_pill = _load_font(SANS_BOLD, 30)
    cat_label = skill.get("category", "Agent Skill")
    bbox_c = draw.textbbox((0, 0), cat_label, font=f_pill)
    pill_w = (bbox_c[2] - bbox_c[0]) + 60
    _draw_pill(draw, W - 136 - pill_w, 146, cat_label, cat_bg, cat_fg, f_pill, pad_x=30, pad_y=14, outline=cat_fg)

    # Divider
    draw.line((136, 256, W - 136, 256), fill=RULE_STRONG, width=2)

    # Skill slug / title in editorial serif
    name = skill["name"]
    f_title = _fit_font(draw, name, SERIF_BOLD, W - 320, start=132, minimum=76)
    draw.text((136, 304), name, fill=INK, font=f_title)

    # Tagline (up to 3 crisp wrapped lines)
    f_desc = _load_font(SANS_REG, 44)
    tagline = skill.get("tagline") or skill.get("description") or ""
    lines = _wrap_text(draw, tagline, f_desc, W - 320, max_lines=3)
    ty = 486
    for ln in lines:
        draw.text((136, ty), ln, fill=INK_SOFT, font=f_desc)
        ty += 62

    # Metadata pills row
    f_meta = _load_font(MONO_REG, 28)
    px = 136
    py = 720
    px += _draw_pill(draw, px, py, "SKILL.md", PAPER, INK, f_meta, pad_x=26, pad_y=12, outline=RULE_STRONG) + 18
    px += _draw_pill(draw, px, py, skill.get("license_label", "MIT"), GREEN_BG, GREEN, f_meta, pad_x=26, pad_y=12) + 18
    n_scripts = len(skill.get("scripts") or [])
    if n_scripts:
        s_lbl = f"{n_scripts} script" if n_scripts == 1 else f"{n_scripts} scripts"
        px += _draw_pill(draw, px, py, s_lbl, PAPER, INK_SOFT, f_meta, pad_x=26, pad_y=12, outline=RULE_STRONG) + 18
    px += _draw_pill(draw, px, py, "Claude Code · Codex · Antigravity", PAPER, INK_SOFT, f_meta, pad_x=26, pad_y=12, outline=RULE_STRONG) + 18

    # Bottom dark terminal install strip
    bar_y0, bar_y1 = 860, 1020
    draw.rounded_rectangle((136, bar_y0, W - 136, bar_y1), radius=24, fill=CODE_BG)
    # Traffic-light subtle dots
    for idx, col in enumerate(((154, 122, 72), (115, 105, 92), (82, 75, 66))):
        cx = 182 + idx * 28
        cy = bar_y0 + 36
        draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=col)

    cmd = f"$ npx skills add RenaissanceLabs-EU/skills --skill {skill['folder']}"
    f_cmd = _fit_font(draw, cmd, MONO_REG, W - 380, start=36, minimum=26)
    draw.text((178, bar_y0 + 76), cmd, fill=CODE_INK, font=f_cmd)

    # Footer line inside frame
    f_foot = _load_font(MONO_REG, 28)
    draw.text((136, 1084), f"skills.renaissancelabs.eu/skill/{name}/", fill=INK_FAINT, font=f_foot)
    draw.text((W - 136, 1084), "github.com/RenaissanceLabs-EU/skills", fill=INK_FAINT, font=f_foot, anchor="ra")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").resize((1200, 630), Image.Resampling.LANCZOS).save(out_path, format="PNG", optimize=True)


def render_home_card(skills: list[dict], mark_path: Path | None, out_path: Path) -> None:
    W, H = 2400, 1260
    img = Image.new("RGBA", (W, H), PAPER + (255,))
    _draw_subtle_grid(img)
    draw = ImageDraw.Draw(img)

    draw.rectangle((0, 0, W, 22), fill=GOLD)
    draw.rectangle((0, 0, 560, 22), fill=GREEN)
    draw.rounded_rectangle((68, 76, W - 68, H - 68), radius=36, fill=CARD, outline=RULE_STRONG, width=3)

    mark = _rounded_mark(mark_path, 96)
    hx = 136
    if mark:
        img.alpha_composite(mark, (hx, 132))
        hx += 122
    draw.text((hx, 144), "RENAISSANCE LABS  ·  OPEN AGENT SKILLS", fill=GOLD, font=_load_font(MONO_REG, 34))
    draw.text((hx, 192), "skills.renaissancelabs.eu", fill=INK_FAINT, font=_load_font(SANS_REG, 30))

    draw.line((136, 268, W - 136, 268), fill=RULE_STRONG, width=2)

    f_title = _load_font(SERIF_BOLD, 118)
    draw.text((136, 312), "Skills for agents that", fill=INK, font=f_title)
    draw.text((136, 444), "build intelligence.", fill=GOLD, font=_load_font(SERIF_ITALIC, 118))

    f_lede = _load_font(SANS_REG, 42)
    lede = (
        f"{len(skills)} self-contained SKILL.md packages and zero-dependency Python CLIs for "
        "evaluation, dataset quality, Swedish open data, volunteer GPU compute, and AI research."
    )
    ty = 612
    for ln in _wrap_text(draw, lede, f_lede, W - 320, max_lines=2):
        draw.text((136, ty), ln, fill=INK_SOFT, font=f_lede)
        ty += 58

    # Four stat tiles
    stats = [
        (str(len(skills)), "open skills"),
        ("0", "core dependencies"),
        ("MIT", "code licence"),
        ("Local", "auditable SKILL.md"),
    ]
    tile_w = (W - 272 - 3 * 28) // 4
    for idx, (val, lbl) in enumerate(stats):
        tx0 = 136 + idx * (tile_w + 28)
        draw.rounded_rectangle((tx0, 770, tx0 + tile_w, 968), radius=24, fill=PAPER, outline=RULE_STRONG, width=2)
        draw.text((tx0 + 36, 800), val, fill=INK, font=_load_font(SERIF_BOLD, 64))
        draw.text((tx0 + 36, 892), lbl, fill=INK_SOFT, font=_load_font(MONO_REG, 28))

    f_foot = _load_font(MONO_REG, 28)
    draw.text((136, 1068), "npx skills add RenaissanceLabs-EU/skills", fill=INK_SOFT, font=f_foot)
    draw.text((W - 136, 1068), "github.com/RenaissanceLabs-EU/skills", fill=INK_FAINT, font=f_foot, anchor="ra")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").resize((1200, 630), Image.Resampling.LANCZOS).save(out_path, format="PNG", optimize=True)


def generate_all(skills: list[dict], out_dir: str | Path, mark_path: str | Path | None = None) -> dict[str, str]:
    """Generate home + per-skill OG PNGs under <out_dir>/assets/og/ and return relative paths."""
    out = Path(out_dir) / "assets" / "og"
    mp = Path(mark_path) if mark_path else None
    paths: dict[str, str] = {}

    home_out = out / "home.png"
    render_home_card(skills, mp, home_out)
    paths["home"] = "/assets/og/home.png"

    for s in skills:
        slug = s["name"]
        card_out = out / f"{slug}.png"
        render_skill_card(s, mp, card_out)
        paths[slug] = f"/assets/og/{slug}.png"

    return paths
