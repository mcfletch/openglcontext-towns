"""Woven hangings: four tapestries drawn in faded plant dyes, with warp and weft, a fringe and a dusty top."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.heroes.artwork_beasts import BEASTS, Beast, render_beast
from openglcontext_towns.heroes.artwork_core import Picture, blur, fbm, seeded, smoothstep
from openglcontext_towns.heroes.artwork_figures import FIGURES

__all__ = ['tapestry_hunt', 'tapestry_dragon', 'tapestry_arms', 'tapestry_meadow']

Array = np.ndarray
Rgb = tuple[int, int, int]

ASPECT = 7.0 / 11.0

DYE: dict[str, Rgb] = {
    'madder': (156, 54, 46), 'woad': (52, 84, 132), 'weld': (214, 174, 64), 'walnut': (84, 58, 40),
    'wool': (216, 202, 170), 'green': (84, 112, 70), 'deep': (40, 64, 56), 'dark': (36, 29, 26),
    'rose': (192, 112, 102), 'sky': (112, 142, 170), 'violet': (110, 72, 122), 'moss': (110, 128, 70),
    'forest': (58, 86, 62), 'grass': (100, 124, 74),
}

#: What each kind of part is dyed, for the figures and beasts that stand in tapestries.
_FIGURE_DYES: dict[str, str] = {
    'body': 'walnut', 'tail': 'walnut', 'leg': 'walnut', 'neck': 'walnut', 'head': 'walnut', 'belly': 'wool',
    'ear': 'walnut', 'eye': 'dark', 'antler': 'wool', 'mane': 'dark', 'cloak': 'madder', 'clothes': 'woad',
    'arm': 'rose', 'horn': 'wool', 'hat': 'green', 'drape': 'madder', 'armour': 'sky', 'shield': 'madder',
    'lance': 'walnut', 'plume': 'wool', 'wing': 'madder', 'bone': 'walnut', 'claw': 'wool', 'tooth': 'wool',
    'fire': 'weld', 'spine': 'madder', 'tongue': 'madder', 'beak': 'weld', 'cask': 'walnut', 'hoop': 'dark',
    'crest': 'weld', 'eyelid': 'dark',
}


def _dye(name: str) -> Rgb:
    return DYE[name]


class _Cloth:
    """A hanging being drawn: a 2x canvas of flat dye colours on which designs are stamped."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.width = round(size * ASPECT)
        self.image = Image.new('RGB', (self.width * 2, size * 2), _dye('wool'))
        self.draw = ImageDraw.Draw(self.image)
        self.unit = size * 2

    def px(self, x: float, y: float) -> tuple[float, float]:
        return x * self.unit, y * self.unit

    def poly(self, points: Sequence[tuple[float, float]], dye: str | Rgb) -> None:
        colour = _dye(dye) if isinstance(dye, str) else dye
        self.draw.polygon([self.px(x, y) for x, y in points], fill=colour)

    def disc(self, x: float, y: float, r: float, dye: str | Rgb) -> None:
        colour = _dye(dye) if isinstance(dye, str) else dye
        cx, cy = self.px(x, y)
        self.draw.ellipse([cx - r * self.unit, cy - r * self.unit, cx + r * self.unit, cy + r * self.unit], fill=colour)

    def line(self, points: Sequence[tuple[float, float]], width: float, dye: str | Rgb) -> None:
        colour = _dye(dye) if isinstance(dye, str) else dye
        pts = [self.px(x, y) for x, y in points]
        self.draw.line(pts, fill=colour, width=max(1, round(width * self.unit)), joint='curve')
        r = width * self.unit / 2
        for x, y in (pts[0], pts[-1]):
            self.draw.ellipse([x - r, y - r, x + r, y + r], fill=colour)

    def stamp(self, beast: Beast, centre: tuple[float, float], span: float, dyes: dict[str, str] | None = None,
              flip: bool = False, outline: str = 'dark', stroke: str = 'walnut', seed: int = 1) -> None:
        """Draw ``beast`` with the middle of its sheet at ``centre``; its 150 sheet units are ``span`` picture heights."""
        pixels = max(16, round(span * self.size))
        layers = render_beast(beast, pixels, 2.0 / 3.0, ss=2, mark_width=0.55, seed=seed)
        label = layers.label
        marks = layers.marks > 0
        if flip:
            label = label[:, ::-1]
            marks = marks[:, ::-1]
        table = {**_FIGURE_DYES, **(dyes or {})}
        palette = np.array([_dye(table.get(p.kind, 'walnut')) for p in beast.parts] + [(0, 0, 0)], dtype='u1')
        rgb = palette[label]
        covered = label >= 0
        edge = np.zeros(label.shape, dtype=bool)
        edge[:, :-1] |= label[:, :-1] != label[:, 1:]
        edge[:-1, :] |= label[:-1, :] != label[1:, :]
        rgb[edge & covered] = np.array(_dye(outline), dtype='u1')
        rgb[marks & ~edge] = np.array(_dye(stroke), dtype='u1')
        # darkened outline round the silhouette
        outer = np.zeros(label.shape, dtype=bool)
        outer[:, 1:] |= covered[:, :-1] & ~covered[:, 1:]
        outer[:, :-1] |= covered[:, 1:] & ~covered[:, :-1]
        outer[1:, :] |= covered[:-1, :] & ~covered[1:, :]
        outer[:-1, :] |= covered[1:, :] & ~covered[:-1, :]
        rgb[outer & ~covered] = np.array(_dye(outline), dtype='u1')
        mask = Image.fromarray(((covered | outer) * 255).astype('u1'))
        left = round(centre[0] * self.unit - label.shape[1] / 2)
        top = round(centre[1] * self.unit - label.shape[0] / 2)
        self.image.paste(Image.fromarray(rgb), (left, top), mask)

    def border(self, dye: str, accent: str, accent2: str, thickness: float = 0.052) -> None:
        """A band round the edge with a row of diamonds, and a plain line inside it."""
        w, h = self.width / self.size, 1.0
        t = thickness
        for strip in (((0, 0), (w, 0), (w, t), (0, t)), ((0, h - t), (w, h - t), (w, h), (0, h)),
                      ((0, 0), (t, 0), (t, h), (0, h)), ((w - t, 0), (w, 0), (w, h), (w - t, h))):
            self.poly(strip, dye)
        step = 0.052
        count_x = int(w / step)
        count_y = int(h / step)
        for i in range(count_x):
            x = (i + 0.5) * w / count_x
            for y in (t / 2, h - t / 2):
                self._diamond(x, y, t * 0.3, accent if i % 2 == 0 else accent2)
        for j in range(count_y):
            y = (j + 0.5) * h / count_y
            for x in (t / 2, w - t / 2):
                self._diamond(x, y, t * 0.3, accent if j % 2 == 0 else accent2)
        self.line([(t, t), (w - t, t), (w - t, h - t), (t, h - t), (t, t)], 0.006, 'wool')

    def _diamond(self, x: float, y: float, r: float, dye: str) -> None:
        self.poly([(x - r, y), (x, y - r), (x + r, y), (x, y + r)], dye)

    def star(self, x: float, y: float, r: float, dye: str, points: int = 8) -> None:
        pts = []
        for i in range(points * 2):
            a = np.pi * i / points
            rr = r if i % 2 == 0 else r * 0.38
            pts.append((x + rr * np.cos(a), y + rr * np.sin(a)))
        self.poly(pts, dye)

    def flower(self, x: float, y: float, r: float, species: int, stem: float = 0.0) -> None:
        """A blossom of one of five kinds on an optional stem hanging below it, with two leaves."""
        if stem:
            self.line([(x, y), (x + 0.004, y + stem * 0.5), (x, y + stem)], r * 0.18, 'green')
            for side in (-1, 1):
                self.poly([(x, y + stem * 0.6), (x + side * r * 1.1, y + stem * 0.45), (x + side * r * 1.5, y + stem * 0.55),
                           (x + side * r * 0.7, y + stem * 0.75)], 'moss')
        kinds = (('madder', 'weld', 5, 0.42), ('woad', 'wool', 8, 0.3), ('wool', 'weld', 8, 0.3), ('weld', 'madder', 5, 0.45),
                 ('violet', 'weld', 3, 0.5))
        petal, centre, count, width = kinds[species % 5]
        for k in range(count):
            a = 2 * np.pi * k / count + (np.pi / 2 if count == 3 else 0.3)
            px, py = x + r * 0.62 * np.cos(a), y + r * 0.62 * np.sin(a)
            self.disc(px, py, r * width, petal)
        self.disc(x, y, r * 0.28, centre)

    def tree(self, x: float, base: float, height: float, rng: np.random.Generator) -> None:
        self.poly([(x - height * 0.035, base), (x - height * 0.02, base - height * 0.5), (x + height * 0.02, base - height * 0.5),
                   (x + height * 0.035, base)], 'walnut')
        for _ in range(9):
            cx = x + rng.normal(0, height * 0.12)
            cy = base - height * rng.uniform(0.5, 1.0)
            self.disc(cx, cy, height * rng.uniform(0.07, 0.11), ('green', 'moss', 'deep')[int(rng.integers(0, 3))])
        for _ in range(7):
            self.disc(x + rng.normal(0, height * 0.1), base - height * rng.uniform(0.55, 0.95), height * 0.012,
                      ('weld', 'madder')[int(rng.integers(0, 2))])


def _weave(cloth: _Cloth, rng: np.random.Generator) -> Picture:
    """Warp and weft over the drawing, faded dyes, a fringe along the foot and dust gathered along the head."""
    size = cloth.size
    flat = cloth.image.resize((cloth.width, size), Image.Resampling.BOX).resize((size, size), Image.Resampling.BILINEAR)
    colour = np.asarray(flat, dtype='f4') / 255.0
    y, x = np.mgrid[0:size, 0:size].astype('f4')
    pitch_y = max(2.0, 4.0 * size / 1024)
    pitch_x = pitch_y / ASPECT
    weft = 0.5 + 0.5 * np.cos(2 * np.pi * y / pitch_y)
    warp = 0.5 + 0.5 * np.cos(2 * np.pi * x / pitch_x)
    row = np.floor(y / pitch_y).astype('i4')
    thread = rng.normal(0, 0.035, int(row.max()) + 2).astype('f4')[row]
    # the weft hides the warp, which shows between rows where a dye changes
    luminance = colour @ np.array([0.3, 0.59, 0.11], dtype='f4')
    faded = colour * 0.78 + luminance[..., None] * 0.22
    faded = faded * 0.94 + np.array([0.05, 0.045, 0.035], dtype='f4')
    shade = 0.86 + 0.14 * weft + 0.04 * warp * (1.0 - weft) + thread
    shade = shade * (0.97 + 0.06 * fbm(size, rng, 3, 60, 1.0))
    worn = smoothstep(0.55, 0.85, 0.5 + 0.3 * fbm(size, rng, 4, 30, 1.0))
    faded = faded * (1.0 - 0.16 * worn[..., None]) + 0.12 * worn[..., None] * np.array([0.8, 0.74, 0.62], dtype='f4')
    colour = faded * shade[..., None]
    # dust darkens the top
    v = y / size
    dust = (1.0 - smoothstep(0.0, 0.3, v + 0.04 * fbm(size, rng, 3, 20, 1.0))) * (0.7 + 0.3 * fbm(size, rng, 6, 50, 0.7))
    colour = colour * (1.0 - 0.4 * np.clip(dust, 0, 1)[..., None])
    # fringe: bare warp threads below the weaving
    fringe_top = 0.955
    in_fringe = v > fringe_top
    threads = 0.5 + 0.5 * np.cos(2 * np.pi * x / pitch_x * 0.5)
    fringe_colour = np.array([0.80, 0.74, 0.60], dtype='f4')[None, None] * (0.62 + 0.38 * threads[..., None])
    fringe_colour = fringe_colour * (0.9 + 0.1 * thread[..., None] * 8)
    gaps = smoothstep(0.1, 0.35, threads)
    colour = np.where(in_fringe[..., None], fringe_colour * (0.5 + 0.5 * gaps[..., None]), colour)
    height = 0.55 * weft + 0.25 * warp * (1.0 - 0.6 * weft) + 0.12 * luminance + 0.4 * thread
    height = np.where(in_fringe, 0.5 * threads, height)
    ao = np.clip(0.78 + 0.22 * weft - 0.1 * worn, 0, 1)
    ao = np.where(in_fringe, 0.6 + 0.4 * threads, ao)
    return Picture(np.clip(colour, 0, 1), blur(height, 0.5, False), strength=1.0, ao=ao, roughness=1.0, wrap=False)


Scene = Callable[[_Cloth, np.random.Generator], None]


def _hunt(cloth: _Cloth, rng: np.random.Generator) -> None:
    w = cloth.width / cloth.size
    cloth.poly([(0, 0), (w, 0), (w, 1), (0, 1)], 'forest')
    for k in range(7):
        y = 0.4 + k * 0.09
        pts = [(0, y)] + [(w * i / 8, y + 0.015 * np.sin(i * 1.7 + k)) for i in range(1, 8)] + [(w, y), (w, 1), (0, 1)]
        cloth.poly(pts, ('grass', 'green')[k % 2])
    for xx in (0.12, 0.27, 0.43, 0.56):
        cloth.tree(xx + rng.normal(0, 0.01), 0.42 + rng.uniform(-0.03, 0.05), rng.uniform(0.3, 0.4), rng)
    for _ in range(90):
        cloth.flower(rng.uniform(0.08, w - 0.08), rng.uniform(0.45, 0.93), 0.012, int(rng.integers(0, 5)), 0.0)
    cloth.stamp(FIGURES['stag'], (0.38, 0.34), 0.44, seed=2)
    cloth.stamp(FIGURES['hound'], (0.2, 0.52), 0.34, {'body': 'wool', 'leg': 'wool', 'neck': 'wool', 'head': 'wool', 'ear': 'walnut',
                                                        'tail': 'wool'}, seed=3)
    cloth.stamp(FIGURES['hound'], (0.36, 0.6), 0.3, {'body': 'rose', 'leg': 'rose', 'neck': 'rose', 'head': 'rose', 'ear': 'walnut',
                                                        'tail': 'rose'}, seed=4)
    cloth.stamp(FIGURES['huntsman'], (0.3, 0.8), 0.5, {'body': 'wool', 'leg': 'wool', 'neck': 'wool', 'head': 'wool', 'tail': 'wool',
                                                         'mane': 'walnut'}, seed=5)
    cloth.border('woad', 'weld', 'madder')


def _dragon(cloth: _Cloth, rng: np.random.Generator) -> None:
    w = cloth.width / cloth.size
    cloth.poly([(0, 0), (w, 0), (w, 1), (0, 1)], 'woad')
    for _ in range(46):
        cloth.star(rng.uniform(0.08, w - 0.08), rng.uniform(0.07, 0.7), rng.uniform(0.012, 0.026), ('weld', 'wool')[int(rng.integers(0, 2))])
    cloth.disc(0.12, 0.13, 0.05, 'weld')
    cloth.disc(0.14, 0.12, 0.045, 'woad')
    for k in range(4):
        y = 0.8 + k * 0.05
        pts = [(0, y)] + [(w * i / 8, y + 0.02 * np.sin(i * 1.3 + k * 2)) for i in range(1, 8)] + [(w, y), (w, 1), (0, 1)]
        cloth.poly(pts, ('green', 'grass', 'moss', 'walnut')[k])
    cloth.stamp(BEASTS['dragon'], (0.38, 0.36), 0.64, {'body': 'green', 'tail': 'green', 'leg': 'green', 'head': 'green',
                                                        'belly': 'weld', 'wing': 'madder', 'bone': 'walnut', 'fire': 'weld'}, seed=6)
    cloth.stamp(FIGURES['knight'], (0.22, 0.8), 0.46, {'body': 'wool', 'leg': 'wool', 'neck': 'wool', 'head': 'wool', 'tail': 'wool',
                                                         'mane': 'walnut', 'armour': 'sky', 'plume': 'madder'}, seed=7)
    cloth.border('deep', 'weld', 'wool')


def _arms(cloth: _Cloth, rng: np.random.Generator) -> None:
    w = cloth.width / cloth.size
    cloth.poly([(0, 0), (w, 0), (w, 1), (0, 1)], 'wool')
    # damask: a lattice of small diamonds
    for i in range(-2, 16):
        for j in range(-2, 24):
            x = i * 0.06 + (j % 2) * 0.03
            y = j * 0.045
            cloth._diamond(x, y, 0.014, 'rose' if (i + j) % 3 else 'sky')
    cx = w / 2
    # mantling flowing from the helm
    for side in (-1, 1):
        cloth.poly([(cx + side * 0.06, 0.14), (cx + side * 0.15, 0.1), (cx + side * 0.21, 0.16), (cx + side * 0.19, 0.28),
                    (cx + side * 0.14, 0.22), (cx + side * 0.1, 0.24)], 'madder')
        cloth.poly([(cx + side * 0.15, 0.1), (cx + side * 0.21, 0.16), (cx + side * 0.19, 0.28), (cx + side * 0.17, 0.18)], 'wool')
    # helm and plume
    cloth.poly([(cx - 0.08, 0.255), (cx - 0.075, 0.12), (cx - 0.04, 0.08), (cx + 0.04, 0.08), (cx + 0.075, 0.12), (cx + 0.08, 0.255)], 'sky')
    cloth.line([(cx - 0.07, 0.17), (cx + 0.07, 0.17)], 0.012, 'dark')
    cloth.line([(cx, 0.17), (cx, 0.255)], 0.008, 'dark')
    cloth.line([(cx, 0.08), (cx - 0.03, 0.03), (cx + 0.02, 0.01), (cx + 0.06, 0.04), (cx + 0.04, 0.09)], 0.022, 'madder')
    # the shield
    top, mid, bottom = 0.27, 0.5, 0.76
    half = 0.17
    outline = [(cx - half, top), (cx + half, top), (cx + half, mid), (cx + 0.12, mid + 0.14), (cx, bottom), (cx - 0.12, mid + 0.14),
               (cx - half, mid)]
    cloth.poly(outline, 'dark')
    inset = 0.012
    upper = [(cx - half + inset, top + inset), (cx + half - inset, top + inset), (cx + half - inset, mid), (cx - half + inset, mid)]
    cloth.poly(upper, 'woad')
    lower = [(cx - half + inset, mid), (cx + half - inset, mid), (cx + 0.115, mid + 0.14), (cx, bottom - inset * 1.5),
             (cx - 0.115, mid + 0.14)]
    cloth.poly(lower, 'madder')
    cloth.line([(cx - half, mid), (cx + half, mid)], 0.012, 'weld')
    wyrm = Beast('wyrm', tuple(p for p in FIGURES['wyrm_cask'].parts if p.kind not in ('cask', 'hoop')))
    cloth.stamp(wyrm, (cx, 0.385), 0.26, {'body': 'weld', 'tail': 'weld', 'neck': 'weld', 'head': 'weld', 'crest': 'madder'},
                outline='dark', seed=8)
    # a flagon on the lower field: body, neck, lid and handle
    fx, fy = cx, 0.62
    cloth.poly([(fx - 0.045, fy - 0.03), (fx + 0.045, fy - 0.03), (fx + 0.06, fy + 0.07), (fx - 0.06, fy + 0.07)], 'wool')
    cloth.poly([(fx - 0.02, fy - 0.065), (fx + 0.02, fy - 0.065), (fx + 0.045, fy - 0.03), (fx - 0.045, fy - 0.03)], 'wool')
    cloth.poly([(fx - 0.026, fy - 0.085), (fx + 0.03, fy - 0.075), (fx + 0.02, fy - 0.062), (fx - 0.022, fy - 0.062)], 'weld')
    cloth.line([(fx + 0.05, fy - 0.01), (fx + 0.095, fy + 0.0), (fx + 0.085, fy + 0.04), (fx + 0.055, fy + 0.05)], 0.012, 'wool')
    cloth.line([(fx - 0.05, fy + 0.02), (fx + 0.05, fy + 0.02)], 0.008, 'dark')
    cloth.line([(fx - 0.055, fy + 0.05), (fx + 0.058, fy + 0.05)], 0.008, 'dark')
    # a scroll under the shield with marks that are not letters
    cloth.poly([(cx - 0.22, 0.84), (cx + 0.22, 0.84), (cx + 0.25, 0.9), (cx + 0.22, 0.95), (cx - 0.22, 0.95), (cx - 0.25, 0.9)], 'wool')
    cloth.line([(cx - 0.22, 0.84), (cx + 0.22, 0.84), (cx + 0.25, 0.9), (cx + 0.22, 0.95), (cx - 0.22, 0.95), (cx - 0.25, 0.9),
                (cx - 0.22, 0.84)], 0.006, 'dark')
    x = cx - 0.18
    while x < cx + 0.17:
        word = rng.uniform(0.03, 0.07)
        cloth.line([(x + k * word / 6, 0.895 + 0.012 * np.sin(k * 2.1 + x * 40)) for k in range(7)], 0.006, 'dark')
        x += word + 0.018
    cloth.border('madder', 'weld', 'wool')


def _meadow(cloth: _Cloth, rng: np.random.Generator) -> None:
    w = cloth.width / cloth.size
    cloth.poly([(0, 0), (w, 0), (w, 1), (0, 1)], 'forest')
    species = 0
    for row in range(10):
        y0 = 0.12 + row * 0.082
        count = 6 if row % 2 == 0 else 5
        for i in range(count):
            x = (i + 0.5 + (0.0 if row % 2 == 0 else 0.5)) * (w - 0.1) / 6 + 0.06 + rng.normal(0, 0.008)
            cloth.flower(x, y0 + rng.normal(0, 0.006), 0.021, species, 0.07)
            species += 1
    for k, (bx, by) in enumerate(((0.2, 0.2), (0.43, 0.46), (0.17, 0.68), (0.44, 0.84))):
        body = ('woad', 'madder', 'weld', 'violet')[k]
        cloth.stamp(FIGURES['songbird'], (bx, by), 0.24, {'body': body, 'wing': 'wool', 'head': body, 'tail': body, 'beak': 'weld',
                                                            'leg': 'walnut', 'eye': 'dark'}, flip=bool(k % 2), seed=10 + k)
    cloth.border('woad', 'weld', 'madder')


_SCENES: dict[str, Scene] = {'hunt': _hunt, 'dragon': _dragon, 'arms': _arms, 'meadow': _meadow}


def _tapestry(size: int, subject: str) -> Picture:
    rng = seeded('tapestry_' + subject)
    cloth = _Cloth(size)
    _SCENES[subject](cloth, rng)
    return _weave(cloth, rng)


def tapestry_hunt(size: int) -> Picture:
    """Riders and hounds after a stag in a wood."""
    return _tapestry(size, 'hunt')


def tapestry_dragon(size: int) -> Picture:
    """A knight charging a dragon under stars."""
    return _tapestry(size, 'dragon')


def tapestry_arms(size: int) -> Picture:
    """A heraldic shield of a wyrm over a flagon, helmed, on a damask ground."""
    return _tapestry(size, 'arms')


def tapestry_meadow(size: int) -> Picture:
    """Flowers and songbirds on a dark ground."""
    return _tapestry(size, 'meadow')
