"""Generate clean, distinct SVG portrait avatars for students."""

from __future__ import annotations

import hashlib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AVATARS_DIR = os.path.join(BASE_DIR, "static", "avatars")

BG_PALETTES = [
    ("#dbeafe", "#bfdbfe"),
    ("#e0e7ff", "#c7d2fe"),
    ("#dcfce7", "#bbf7d0"),
    ("#fef3c7", "#fde68a"),
    ("#fce7f3", "#fbcfe8"),
    ("#f3e8ff", "#e9d5ff"),
    ("#cffafe", "#a5f3fc"),
    ("#ffedd5", "#fed7aa"),
]

SKIN_TONES = [
    ("#f5cba7", "#e5b28a"),
    ("#e8b892", "#d49e76"),
    ("#d49a6a", "#bc8153"),
    ("#c68652", "#ad6e3d"),
    ("#a66a3f", "#8c542c"),
    ("#f7d7c4", "#e3baa2"),
]

HAIR_COLORS = ["#1e1b18", "#2c221e", "#3b2f2f", "#18181b", "#4a3728", "#2d2420"]

SHIRT_COLORS = ["#1d4ed8", "#0f766e", "#4338ca", "#be123c", "#1e293b", "#0369a1", "#6d28d9", "#047857"]


def _idx(seed_str: str, salt: int, mod: int) -> int:
    digest = hashlib.sha256(f"{seed_str}:{salt}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % mod


def generate_student_avatar_svg(roll_no: str, name: str, gender: str = "M") -> str:
    """Create a deterministic SVG portrait file in static/avatars/ and return its URL path."""
    os.makedirs(AVATARS_DIR, exist_ok=True)
    safe_roll = "".join(c for c in roll_no if c.isalnum() or c in ("-", "_")) or "student"
    filename = f"{safe_roll}.svg"
    out_path = os.path.join(AVATARS_DIR, filename)

    bg1, bg2 = BG_PALETTES[_idx(roll_no, 1, len(BG_PALETTES))]
    skin, skin_shadow = SKIN_TONES[_idx(roll_no, 2, len(SKIN_TONES))]
    hair = HAIR_COLORS[_idx(roll_no, 3, len(HAIR_COLORS))]
    shirt = SHIRT_COLORS[_idx(roll_no, 4, len(SHIRT_COLORS))]
    has_glasses = _idx(roll_no, 5, 4) == 0
    hair_style = _idx(roll_no, 6, 3)

    is_female = str(gender).strip().upper().startswith("F")

    if is_female:
        if hair_style == 0:
            hair_back = f'<path d="M24 52 C24 20 96 20 96 52 L99 95 C88 102 32 102 21 95 Z" fill="{hair}"/>'
            hair_front = f'<path d="M29 45 C32 24 88 24 91 45 C82 35 68 33 60 39 C50 33 37 35 29 45 Z" fill="{hair}"/>'
        elif hair_style == 1:
            hair_back = f'<path d="M25 50 C25 18 95 18 95 50 L93 84 C80 90 40 90 27 84 Z" fill="{hair}"/>'
            hair_front = f'<path d="M30 44 C35 24 85 24 90 44 C78 30 44 30 30 44 Z" fill="{hair}"/>'
        else:
            hair_back = (
                f'<circle cx="60" cy="22" r="13" fill="{hair}"/>'
                f'<path d="M27 50 C27 20 93 20 93 50 L91 74 L29 74 Z" fill="{hair}"/>'
            )
            hair_front = f'<path d="M30 46 C34 25 86 25 90 46 C76 32 44 32 30 46 Z" fill="{hair}"/>'
    else:
        hair_back = ""
        if hair_style == 0:
            hair_front = f'<path d="M29 48 C28 21 92 21 91 48 C84 34 72 30 60 31 C48 30 36 34 29 48 Z" fill="{hair}"/>'
        elif hair_style == 1:
            hair_front = f'<path d="M28 50 C27 23 48 16 66 20 C84 23 93 33 91 50 C81 36 69 32 54 34 C41 35 34 40 28 50 Z" fill="{hair}"/>'
        else:
            hair_front = f'<path d="M30 47 C30 22 90 22 90 47 C84 38 72 35 60 35 C48 35 36 38 30 47 Z" fill="{hair}"/>'

    glasses_svg = ""
    if has_glasses:
        glasses_svg = (
            '<g stroke="#1e293b" stroke-width="2.1" fill="none">'
            '<rect x="39" y="49" width="17" height="12" rx="4" fill="#ffffff" fill-opacity="0.18"/>'
            '<rect x="64" y="49" width="17" height="12" rx="4" fill="#ffffff" fill-opacity="0.18"/>'
            '<line x1="56" y1="54" x2="64" y2="54"/>'
            '</g>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="120" height="120">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{bg1}"/>
      <stop offset="100%" stop-color="{bg2}"/>
    </linearGradient>
    <clipPath id="circleClip">
      <circle cx="60" cy="60" r="60"/>
    </clipPath>
  </defs>
  <g clip-path="url(#circleClip)">
    <rect width="120" height="120" fill="url(#bg)"/>
    {hair_back}
    <!-- Shoulders & Collar -->
    <path d="M18 122 C20 92 38 84 60 84 C82 84 100 92 102 122 Z" fill="{shirt}"/>
    <path d="M47 84 L60 100 L73 84 Z" fill="#ffffff" fill-opacity="0.92"/>
    <!-- Neck -->
    <rect x="51" y="70" width="18" height="18" rx="7" fill="{skin_shadow}"/>
    <!-- Ears -->
    <circle cx="31" cy="56" r="5.5" fill="{skin_shadow}"/>
    <circle cx="89" cy="56" r="5.5" fill="{skin_shadow}"/>
    <!-- Face -->
    <rect x="32" y="28" width="56" height="50" rx="26" fill="{skin}"/>
    <!-- Eyes & Brows -->
    <path d="M42 46 Q47 43 52 46" stroke="{hair}" stroke-width="2.1" fill="none" stroke-linecap="round"/>
    <path d="M68 46 Q73 43 78 46" stroke="{hair}" stroke-width="2.1" fill="none" stroke-linecap="round"/>
    <circle cx="47.5" cy="54.5" r="2.7" fill="#1e293b"/>
    <circle cx="72.5" cy="54.5" r="2.7" fill="#1e293b"/>
    <circle cx="48.4" cy="53.6" r="0.9" fill="#ffffff"/>
    <circle cx="73.4" cy="53.6" r="0.9" fill="#ffffff"/>
    {glasses_svg}
    <!-- Nose & Smile -->
    <path d="M60 54 L58.5 62 L61.5 62.5" stroke="{skin_shadow}" stroke-width="1.8" fill="none" stroke-linecap="round"/>
    <path d="M51 67 Q60 73.5 69 67" stroke="#9f4a3c" stroke-width="2.2" fill="none" stroke-linecap="round"/>
    {hair_front}
  </g>
</svg>'''

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)

    return f"/static/avatars/{filename}"
