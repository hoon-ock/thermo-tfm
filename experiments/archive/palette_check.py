"""Measure colour separation in `thermotfm.reports.figures.METHOD_COLORS`.

    python experiments/archive/palette_check.py                    # the whole palette
    python experiments/archive/palette_check.py tabicl_thermo tabicl_general constant
    python experiments/archive/palette_check.py constant cand=#1a6b8a   # try a new hue

The palette's comments quote dE values under simulated colour-vision
deficiency, but nothing in the repository could reproduce them, so adding a
method meant choosing a hue by eye and asserting it was fine. This computes
them.

**Validate the subset, not the whole set.** Which pairs sit next to each other
in a legend depends on which methods a figure contains, and a palette that
separates for ten can fail for six -- the `unifac` note in `figures.py` records
exactly that case. Pass the methods a figure actually draws.

Method: sRGB -> linear -> CIEXYZ (D65) -> CIELAB, pairwise CIEDE2000. Dichromat
simulation is Vienot, Brettel & Mollon (1999): project in LMS, then back. That
model is an approximation of dichromacy, not of anomalous trichromacy, so read
it as a screen rather than as a guarantee.

The rule `figures.py` states and this reports against: a pair separating by
less than ~20 under normal vision needs a secondary channel (line style or
marker) to carry its identity, and a pair in the 6-8 band is permitted *only*
with that channel. Below 6 under any simulation means the two are one colour
for some readers.

**A tight pair is a defect only if the two can share a figure.** Run over the
whole palette and this will flag pairs that never co-occur -- an S3.3 toy
ablation arm against an S3.4 production arm, say -- which is noise, not a
finding. Pass the methods one figure draws and the verdicts mean something.
"""

from __future__ import annotations

import sys
from itertools import combinations
from math import atan2, cos, degrees, exp, radians, sin, sqrt

from thermotfm.reports.figures import METHOD_COLORS, METHOD_STYLES

#: Below this, two series are the same colour for some readers.
FAIL = 6.0
#: Below this, identity must not rest on hue alone.
NEEDS_SECONDARY = 20.0

_WHITE = (0.95047, 1.0, 1.08883)

#: Vienot, Brettel & Mollon (1999), via the Hunt-Pointer-Estevez LMS basis.
_RGB_TO_LMS = (
    (17.8824, 43.5161, 4.11935),
    (3.45565, 27.1554, 3.86714),
    (0.0299566, 0.184309, 1.46709),
)
_LMS_TO_RGB = (
    (0.0809444479, -0.1305044090, 0.1167721067),
    (-0.0102485335, 0.0540193266, -0.1136147080),
    (-0.0003652969, -0.0041216147, 0.6935180165),
)


def _hex_to_rgb(value: str) -> tuple[float, float, float]:
    v = value.lstrip("#")
    return tuple(int(v[i : i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _matmul(m, v):
    return tuple(sum(row[i] * v[i] for i in range(3)) for row in m)


def _lab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    r, g, b = (_linear(c) for c in rgb)
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    def f(t: float) -> float:
        return t ** (1 / 3) if t > 216 / 24389 else (841 / 108) * t + 4 / 29
    fx, fy, fz = (f(c / w) for c, w in zip((x, y, z), _WHITE, strict=True))
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def _simulate(rgb: tuple[float, float, float], kind: str) -> tuple[float, float, float]:
    """Dichromat simulation in linear-RGB-derived LMS."""
    if kind == "normal":
        return rgb
    lin = tuple(_linear(c) for c in rgb)
    long_, med, short = _matmul(_RGB_TO_LMS, lin)
    if kind == "protan":
        long_ = 2.02344 * med - 2.52581 * short
    elif kind == "deutan":
        med = 0.494207 * long_ + 1.24827 * short
    else:
        raise KeyError(kind)
    out = _matmul(_LMS_TO_RGB, (long_, med, short))
    # Back through the transfer function, clamped: an out-of-gamut result is a
    # screen artefact, not a colour anyone sees.
    def encode(c: float) -> float:
        c = min(max(c, 0.0), 1.0)
        return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return tuple(encode(c) for c in out)  # type: ignore[return-value]


def ciede2000(lab1, lab2) -> float:
    l1, a1, b1 = lab1
    l2, a2, b2 = lab2
    c1, c2 = sqrt(a1 * a1 + b1 * b1), sqrt(a2 * a2 + b2 * b2)
    cbar = (c1 + c2) / 2
    g = 0.5 * (1 - sqrt(cbar**7 / (cbar**7 + 25.0**7))) if cbar else 0.0
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = sqrt(a1p * a1p + b1 * b1), sqrt(a2p * a2p + b2 * b2)
    h1p = degrees(atan2(b1, a1p)) % 360 if (a1p or b1) else 0.0
    h2p = degrees(atan2(b2, a2p)) % 360 if (a2p or b2) else 0.0
    dlp, dcp = l2 - l1, c2p - c1p
    if c1p * c2p == 0:
        dhp = 0.0
    elif abs(h2p - h1p) <= 180:
        dhp = h2p - h1p
    else:
        dhp = h2p - h1p - 360 if h2p > h1p else h2p - h1p + 360
    dHp = 2 * sqrt(c1p * c2p) * sin(radians(dhp) / 2)
    lbar, cbarp = (l1 + l2) / 2, (c1p + c2p) / 2
    if c1p * c2p == 0:
        hbarp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbarp = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        hbarp = (h1p + h2p + 360) / 2
    else:
        hbarp = (h1p + h2p - 360) / 2
    t = (
        1
        - 0.17 * cos(radians(hbarp - 30))
        + 0.24 * cos(radians(2 * hbarp))
        + 0.32 * cos(radians(3 * hbarp + 6))
        - 0.20 * cos(radians(4 * hbarp - 63))
    )
    dtheta = 30 * exp(-(((hbarp - 275) / 25) ** 2))
    rc = 2 * sqrt(cbarp**7 / (cbarp**7 + 25.0**7))
    sl = 1 + (0.015 * (lbar - 50) ** 2) / sqrt(20 + (lbar - 50) ** 2)
    sc = 1 + 0.045 * cbarp
    sh = 1 + 0.015 * cbarp * t
    rt = -sin(radians(2 * dtheta)) * rc
    return sqrt(
        (dlp / sl) ** 2
        + (dcp / sc) ** 2
        + (dHp / sh) ** 2
        + rt * (dcp / sc) * (dHp / sh)
    )


def separation(methods: list[str]) -> list[tuple[float, str, str, str]]:
    """``(dE, kind, method_a, method_b)`` for every pair under every simulation."""
    rows = []
    for a, b in combinations(methods, 2):
        for kind in ("normal", "protan", "deutan"):
            lab_a = _lab(_simulate(_hex_to_rgb(METHOD_COLORS[a]), kind))
            lab_b = _lab(_simulate(_hex_to_rgb(METHOD_COLORS[b]), kind))
            rows.append((ciede2000(lab_a, lab_b), kind, a, b))
    return sorted(rows)


def main() -> None:
    # `name=#hex` proposes a colour that is not in the palette yet, which is
    # the case this script exists for: choosing one by measurement instead of
    # by eye, before it is committed.
    args = sys.argv[1:]
    methods = []
    for arg in args:
        if "=" in arg:
            name, _, value = arg.partition("=")
            METHOD_COLORS[name] = value if value.startswith("#") else f"#{value}"
            methods.append(name)
        else:
            methods.append(arg)
    methods = methods or sorted(METHOD_COLORS)
    missing = [m for m in methods if m not in METHOD_COLORS]
    if missing:
        raise SystemExit(f"no colour for: {', '.join(missing)}")

    rows = separation(methods)
    print(f"{len(methods)} methods, {len(rows) // 3} pairs x 3 simulations\n")
    print("worst 12 pairs:")
    print(f"  {'dE':>6}  {'vision':8}  pair")
    for de, kind, a, b in rows[:12]:
        same_channel = METHOD_STYLES.get(a, ("-", "o")) == METHOD_STYLES.get(b, ("-", "o"))
        flag = ""
        if de < FAIL:
            flag = "  <- one colour for some readers"
        elif de < NEEDS_SECONDARY and same_channel:
            flag = "  <- nothing but hue separates these"
        elif de < NEEDS_SECONDARY:
            flag = "  (relies on style/marker)"
        print(f"  {de:6.1f}  {kind:8}  {a} / {b}{flag}")

    worst = rows[0]
    print(f"\nworst overall: dE {worst[0]:.1f} under {worst[1]} "
          f"({worst[2]} / {worst[3]})")
    bad = [r for r in rows if r[0] < FAIL]
    print(f"pairs below the dE {FAIL} floor: {len(bad)}")
    if bad and len(methods) == len(METHOD_COLORS):
        print("  (whole-palette run: a pair here matters only if the two can "
              "appear in one figure)")


if __name__ == "__main__":
    main()
