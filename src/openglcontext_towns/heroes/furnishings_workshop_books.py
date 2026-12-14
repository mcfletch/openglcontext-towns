"""Old books for the workshop: one builder for a bound book in any pose, twelve forms of it as models of their own, stacks, and runs of books for the openings of the bookcases.

A book is drawn in its own frame: ``x`` across its thickness, ``y`` from its tail (0) to its head, and ``z`` from the fore-edge (``-depth``) to the spine (0), so a book stood on a shelf
has its spine toward +z. :class:`Pose` puts that frame in the model's, standing, leaning, or lying with its front cover up. The spine and the covers take their pictures from
the atlases of :mod:`~openglcontext_towns.heroes.artwork_workshop_books`, so every binding shares two textures. The pages show their leaves on the fore-edge, the head and the tail.

A run (:func:`shelf_name`) is the contents of one opening of a bookcase, built once for a width and a clear height and placed in every opening of that size: books standing close and leaning,
a stack lying flat, a volume wedged crosswise on the row, one pulled half out, gaps with a skull, a jar or a candle in them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.artwork_workshop_books import cover_cell, spine_cell
from openglcontext_towns.heroes.furnishings_base import box, chain, massing, obox
from openglcontext_towns.heroes.furnishings_shop_glass import vessel
from openglcontext_towns.heroes.furnishings_workshop_curios import skull, witch_candle
from openglcontext_towns.heroes.furnishings_workshop_shapes import (
    ellipsoid,
    glass_jar,
    lathe,
    ring,
    skin,
    tube,
    workshop,
)
from openglcontext_towns.vecmath import cross

__all__ = ['Form', 'FORMS', 'Pose', 'Spec', 'book', 'standing', 'flat', 'lying', 'stack', 'random_spec', 'shelf_name', 'SHELF_WIDTHS', 'SHELF_CLEARS', 'SHELF_STYLES', 'fill_opening',
           'form_name', 'flat_name']

Array = np.ndarray
SPINE, COVER, EDGE = 'ws_book_spines', 'ws_book_covers', 'ws_page_edge'
COVER_BOARD = 0.0035
#: The plain materials a book's single box is drawn in at the coarsest level, by spine.
PLAIN = ('ws_book_tan', 'ws_book_oxblood', 'ws_book_green', 'ws_book_blue', 'ws_book_black', 'ws_book_dun', 'ws_book_plum', 'ws_book_ochre')
#: The widths (centimetres, between the sides of a bay) and the clear heights (centimetres) of the openings the runs are built for, and the styles of run for each.
SHELF_WIDTHS = (41, 71, 83, 98, 116, 91)
SHELF_CLEARS = (31, 37, 43)
#: The styles of run built for each width: the widths a wall repeats most (the five bays of 89 cm, the three of 104 cm, the low bays) have two so neighbours differ, the others one.
SHELF_STYLES = {41: 'a', 71: 'a', 83: 'ab', 98: 'ab', 116: 'a', 91: 'ab'}


@dataclass(frozen=True)
class Form:
    """One form of book: where its spine and cover are in the atlases, the ranges of its size in metres (``thick``, ``height``) and what it carries."""

    name: str
    spine: int
    cover: int
    thick: tuple[float, float]
    height: tuple[float, float]
    #: ``'corners'``, ``'clasp'``, ``'hasp'``, ``'straps'``, ``'ribbon'``, ``'swollen'``, ``'sheets'``, ``'eye'``, ``'stitch'``, ``'chain'``.
    extras: tuple[str, ...] = ()
    #: How often the shelves pick it, in tenths.
    weight: int = 1
    notes: str = ''


#: The twelve forms. The atlas numbers are those of the spines and covers in the artwork's design lists.
FORMS: tuple[Form, ...] = (
    Form('calf', 0, 0, (0.025, 0.06), (0.2, 0.32), ('ribbon',), 3, 'a tall calf-bound volume with five raised bands, a gilt title in a red panel and a ribbon hanging from the tail'),
    Form('oxblood', 1, 1, (0.03, 0.07), (0.22, 0.34), ('corners',), 2, 'an oxblood volume with gilt framing and a ringed sigil on its cover, brass corner pieces'),
    Form('green', 2, 3, (0.025, 0.055), (0.18, 0.3), (), 2, 'a green leather volume with a gilt eye in rays on the cover and a ringed star on its spine'),
    Form('grimoire', 14, 13, (0.04, 0.09), (0.24, 0.36), ('clasp', 'hasp', 'corners', 'chain'), 1, 'a black grimoire with a tarnished silver star, two brass clasps, a locking hasp and a short chain from a ring on its spine'),
    Form('iron', 11, 5, (0.035, 0.08), (0.22, 0.32), ('straps', 'hasp'), 1, 'a book bound in plates of iron, riveted, with two iron straps and a hasp'),
    Form('scaled', 10, 6, (0.03, 0.065), (0.2, 0.3), ('clasp',), 1, 'a volume bound in green scales with one brass clasp'),
    Form('swollen', 7, 10, (0.06, 0.09), (0.24, 0.34), ('swollen', 'ribbon'), 1, 'a fat vellum tome whose damp pages have swollen and bowed the covers apart, a ribbon hanging out'),
    Form('pamphlet', 13, 11, (0.008, 0.016), (0.14, 0.2), ('stitch',), 2, 'a stitched pamphlet in grey paper, a thread through the spine'),
    Form('notebook', 15, 12, (0.02, 0.04), (0.16, 0.24), ('sheets', 'stitch'), 1, 'a hand-made notebook tied with a cord, loose sheets sticking out of its fore-edge'),
    Form('eye', 3, 4, (0.03, 0.06), (0.26, 0.38), ('eye',), 1, 'a black volume with a great gilt eye on its cover and a glass eye set in its middle'),
    Form('cloth', 8, 8, (0.03, 0.06), (0.2, 0.3), (), 2, 'a worn blue cloth volume with a stamped title'),
    Form('skin', 12, 14, (0.025, 0.05), (0.18, 0.28), ('stitch',), 1, 'a book bound in pale skin with a stitched seam down the spine'),
)
BY_NAME = {form.name: form for form in FORMS}


def form_name(form: str) -> str:
    """The model name of the book of form ``form`` standing."""
    return 'ws_tome_' + form


def flat_name(form: str) -> str:
    """The model name of the book of form ``form`` lying with its front cover up."""
    return 'ws_tome_%s_flat' % form


@dataclass
class Spec:
    """One book: its form, size in metres and what it carries."""

    form: Form
    thick: float
    height: float
    depth: float
    extras: tuple[str, ...] = field(default_factory=tuple)
    #: Which of the spines and covers of the atlas dress it (the form's by default).
    spine: int = -1
    cover: int = -1

    def __post_init__(self) -> None:
        self.spine = self.form.spine if self.spine < 0 else self.spine
        self.cover = self.form.cover if self.cover < 0 else self.cover
        if not self.extras:
            self.extras = self.form.extras


class Pose:
    """Where a book's own frame (see the module) is in the model: ``origin`` is the middle of its spine's tail end, ``axes`` the model's directions of the book's x, y and z as its rows."""

    def __init__(self, origin: Array | tuple[float, float, float], axes: Array | None = None) -> None:
        self.origin = np.asarray(origin, dtype='f8')
        self.axes = np.eye(3) if axes is None else np.asarray(axes, dtype='f8')

    def p(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """The model's point for the book's ``(x, y, z)``."""
        q = self.origin + self.axes.T @ np.array([x, y, z])
        return (float(q[0]), float(q[1]), float(q[2]))

    def turned(self, angle: float) -> Pose:
        """This pose turned ``angle`` radians about the model's +y through its origin."""
        c, s = math.cos(angle), math.sin(angle)
        spin = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
        return Pose(self.origin, self.axes @ spin.T)


def standing(x: float, y: float, z: float, *, lean: float = 0.0, yaw: float = 0.0) -> Pose:
    """A book on its tail at ``(x, y)`` with its spine at ``z``, leaning ``lean`` radians (the top toward -x when positive) and turned ``yaw``."""
    c, s = math.cos(lean), math.sin(lean)
    pose = Pose((x, y, z), np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]))
    return pose.turned(yaw) if yaw else pose


def flat(x: float, y: float, z: float, *, yaw: float = 0.0) -> Pose:
    """A book lying with its front cover up, spine toward -x and head toward -z, its tail end's middle at ``(x, y, z)`` and its back cover's outside at ``y``."""
    pose = Pose((x, y, z), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]))
    return pose.turned(yaw) if yaw else pose


def lying(spec: Spec, centre: Array | tuple[float, float, float], yaw: float = 0.0) -> Pose:
    """A book lying with its front cover up and its spine toward +z (its head toward -x), the middle of the book at ``centre``, turned ``yaw`` about the vertical through it."""
    axes = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    c, s = math.cos(yaw), math.sin(yaw)
    spin = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    axes = axes @ spin.T
    return Pose(np.asarray(centre, dtype='f8') - axes.T @ np.array([0.0, spec.height / 2.0, -spec.depth / 2.0]), axes)


def _quad(f: Frame, material: str, pose: Pose, points: list[tuple[float, float, float]], want: tuple[float, float, float], uv: list[tuple[float, float]]) -> None:
    """A quad of book-frame ``points`` facing along the book-frame ``want``, its corners and texture coordinates reordered if they wind the other way."""
    p = [np.array(pose.p(*q)) for q in points]
    toward = pose.axes.T @ np.array(want)
    if float(np.dot(cross(p[1] - p[0], p[3] - p[0]), toward)) < 0.0:
        p = [p[0], p[3], p[2], p[1]]
        uv = [uv[0], uv[3], uv[2], uv[1]]
    f.quad(material, tuple(p[0]), tuple(p[1]), tuple(p[2]), tuple(p[3]), uv=uv)


def _plain(index: int) -> tuple[float, float]:
    """A point in the worn plain margin of cover ``index``, for the parts of a board that carry no design."""
    u0, v0, u1, v1 = cover_cell(index, 0.0)
    return (u0 + (u1 - u0) * 0.02, v1 - (v1 - v0) * 0.02)


def book(f: Frame, spec: Spec, pose: Pose, *, edges: bool = True) -> None:
    """The book ``spec`` in ``pose``, as detailed as ``f.detail`` allows: boards, spine, page block, and at detail 0 its clasps, corners, ribbon, sheets or glass eye.

    ``edges`` draws the thickness of the boards at head, tail and fore-edge; a book on a shelf is seen square on and leaves them out.
    """
    t, h, d = spec.thick, spec.height, spec.depth
    if f.detail >= 2:
        _box(f, PLAIN[spec.spine % len(PLAIN)], pose, (-t / 2, 0.0, -d), (t / 2, h, 0.0))
        return
    if f.detail == 1 and not edges:
        # a book on a shelf, seen from afar: its spine and the face of its front board
        su0, sv0, su1, sv1 = spine_cell(spec.spine, min(1.0, (t / max(h, 0.05)) / 0.25), 0.004)
        _quad(f, SPINE, pose, [(-t / 2, 0.0, 0.0), (t / 2, 0.0, 0.0), (t / 2, h, 0.0), (-t / 2, h, 0.0)], (0.0, 0.0, 1.0), [(su0, sv1), (su1, sv1), (su1, sv0), (su0, sv0)])
        c0, d0, c1, d1 = cover_cell(spec.cover)
        _quad(f, COVER, pose, [(t / 2, 0.0, -d), (t / 2, 0.0, 0.0), (t / 2, h, 0.0), (t / 2, h, -d)], (1.0, 0.0, 0.0), [(c1, d1), (c0, d1), (c0, d0), (c1, d0)])
        return
    swollen = 'swollen' in spec.extras
    sw = 0.012 if swollen else 0.0
    half = t / 2 + sw
    u0, v0, u1, v1 = cover_cell(spec.cover)
    px, py = _plain(spec.cover)
    plain = [(px, py)] * 4
    # the outside of the front board carries the design; the back board and every edge carry the plain margin
    over = 0.003
    for side, front in ((1.0, True), (-1.0, False)):
        x = side * half
        pts = [(x, -over, -d - over), (x, -over, 0.0), (x, h + over, 0.0), (x, h + over, -d - over)]
        if front or edges:
            _quad(f, COVER, pose, pts, (side, 0.0, 0.0), [(u1, v1), (u0, v1), (u0, v0), (u1, v0)] if front else plain)
        if f.detail >= 1 or not edges:
            continue
        xi = side * (half - COVER_BOARD)
        rims = (((x, -over, -d - over), (x, -over, 0.0), (xi, -over, 0.0), (xi, -over, -d - over), (0.0, -1.0, 0.0)),
                 ((x, h + over, -d - over), (x, h + over, 0.0), (xi, h + over, 0.0), (xi, h + over, -d - over), (0.0, 1.0, 0.0)),
                 ((x, -over, -d - over), (xi, -over, -d - over), (xi, h + over, -d - over), (x, h + over, -d - over), (0.0, 0.0, -1.0)))
        for *quad, want in rims:
            _quad(f, COVER, pose, list(quad), want, plain)
    # the spine: a rounded back, in the spine atlas cell of the binding, cropped about its middle to the book's own proportions
    crop = min(1.0, (t / max(h, 0.05)) / 0.25)
    su0, sv0, su1, sv1 = spine_cell(spec.spine, crop, 0.004)
    columns = (7 if edges else 4) if f.detail == 0 else 3
    arc = np.linspace(-1.0, 1.0, columns + 1)
    bulge = 0.14 * t
    grid = np.array([[pose.p(a * half, y, bulge * (1.0 - a * a)) for y in (-over, h + over)] for a in arc])
    skin(f, SPINE, grid, around=np.array(pose.p(0.0, h / 2.0, -d / 2.0)), uv=(su0, sv0, su1, sv1))
    # the leaves: the fore-edge, the head and the tail, drawn inside the boards a little way
    inset = 0.0035
    xs = half - COVER_BOARD * 0.6
    if swollen:
        _swollen_block(f, pose, xs, h, d, inset)
    else:
        scale = 0.04
        dx = 2 * xs / scale
        fore = [(-xs, inset, -d + inset), (xs, inset, -d + inset), (xs, h - inset, -d + inset), (-xs, h - inset, -d + inset)]
        _quad(f, EDGE, pose, fore, (0.0, 0.0, -1.0), [(0.0, 0.0), (dx, 0.0), (dx, (h - 2 * inset) / scale), (0.0, (h - 2 * inset) / scale)])
        for yy, up in ((h - inset, 1.0), (inset, -1.0)) if f.detail == 0 else ((h - inset, 1.0),):
            end = [(-xs, yy, -d + inset), (xs, yy, -d + inset), (xs, yy, -0.002), (-xs, yy, -0.002)]
            _quad(f, EDGE, pose, end, (0.0, up, 0.0), [(0.0, 0.0), (dx, 0.0), (dx, (d - inset) / scale), (0.0, (d - inset) / scale)])
    if f.detail >= 1:
        return
    _extras(f, spec, pose, half, over)


def _swollen_block(f: Frame, pose: Pose, xs: float, h: float, d: float, inset: float) -> None:
    """The page block of a swollen book: leaves bowed outward on the fore-edge, the head and the tail."""
    cols = 9 if f.detail == 0 else 4
    arc = np.linspace(-1.0, 1.0, cols + 1)
    bow = 0.012
    centre = np.array(pose.p(0.0, h / 2.0, -d / 2.0))
    fore = np.array([[pose.p(a * xs, y, -d + inset - bow * (1.0 - a * a)) for y in (inset, h / 2.0, h - inset)] for a in arc])
    skin(f, EDGE, fore, around=centre)
    for yy, mid in ((h - inset, 1.0), (inset, -1.0)):
        end = np.array([[pose.p(a * xs, yy + mid * bow * (1.0 - a * a), z) for z in (-d + inset, -d / 2.0, -0.002)] for a in arc])
        skin(f, EDGE, end, around=centre)


def _box(f: Frame, material: str, pose: Pose, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> None:
    """A box of the book's frame from ``lo`` to ``hi``, as an oriented box of the model."""
    c = pose.p((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
    obox(f, material, c, pose.axes, ((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, (hi[2] - lo[2]) / 2))


def _extras(f: Frame, spec: Spec, pose: Pose, half: float, over: float) -> None:
    """What the binding carries: clasps and a hasp across the fore-edge, straps, brass corners, a ribbon, a glass eye, loose sheets, stitching and a chain ring."""
    t, h, d = spec.thick, spec.height, spec.depth
    extras = spec.extras
    brass = 'ws_brass_dark'
    if 'clasp' in extras:
        for y in (h * 0.28, h * 0.72):
            _box(f, brass, pose, (-half - 0.0015, y - 0.011, -d - over - 0.002), (half + 0.0015, y + 0.011, -d - over + 0.002))
            _box(f, brass, pose, (half - 0.002, y - 0.013, -d + 0.02), (half + 0.003, y + 0.013, -d - over))
            _box(f, 'ws_gilt', pose, (-half - 0.004, y - 0.006, -d - over - 0.004), (-half + 0.001, y + 0.006, -d - over + 0.001))
    if 'straps' in extras:
        for z in (-d * 0.2, -d * 0.8):
            _box(f, 'ws_iron_black', pose, (-half - 0.003, -over, z - 0.012), (half + 0.003, h + over, z + 0.012))
            for y in (h * 0.2, h * 0.8):
                _box(f, 'steel_blued', pose, (half, y - 0.004, z - 0.004), (half + 0.006, y + 0.004, z + 0.004))
    if 'hasp' in extras:
        _box(f, 'ws_iron_black', pose, (-half - 0.004, h * 0.5 - 0.02, -d - over - 0.002), (half + 0.004, h * 0.5 + 0.02, -d - over + 0.004))
        _box(f, brass, pose, (-0.005, h * 0.5 - 0.008, -d - over - 0.01), (0.005, h * 0.5 + 0.008, -d - over - 0.002))
    if 'corners' in extras:
        for side in (1.0, -1.0):
            for y, zz in ((0.0, 0.0), (h, 0.0), (0.0, -d), (h, -d)):
                yy = y + (-over if y == 0.0 else over)
                dy = 0.018 if y == 0.0 else -0.018
                dz = -0.018 if zz == 0.0 else 0.018
                _box(f, brass, pose, (side * half - (0.0 if side > 0 else 0.0015), min(yy, yy + dy), min(zz, zz + dz)),
                     (side * half + (0.0015 if side > 0 else 0.0), max(yy, yy + dy), max(zz, zz + dz)))
    if 'ribbon' in extras:
        bulge = 0.14 * t
        pts = [pose.p(0.003, h + 0.004, -d * 0.3), pose.p(0.004, h, bulge + 0.002), pose.p(0.006, h * 0.7, bulge + 0.002), pose.p(0.002, h * 0.5, bulge + 0.003), pose.p(0.005, h * 0.42, bulge + 0.002)]
        side = pose.axes.T @ np.array([1.0, 0.0, 0.0]) * 0.0035
        for k in range(len(pts) - 1):
            a, b = np.array(pts[k]), np.array(pts[k + 1])
            f.quad('ws_ribbon', tuple(a - side), tuple(a + side), tuple(b + side), tuple(b - side))
    if 'eye' in extras:
        ellipsoid(f, 'ws_eye_amber', pose.p(half + 0.002, h * 0.5, -d * 0.5), (0.004, 0.012, 0.018), axes=pose.axes.T, count=10, rows=6)
    if 'sheets' in extras:
        for k, (y, tilt, wide, length) in enumerate(((h * 0.28, 0.35, 0.09, 0.05), (h * 0.55, -0.3, 0.11, 0.07), (h * 0.78, 0.5, 0.08, 0.045))):
            x0 = (k - 1) * t * 0.2
            dx, dz = math.sin(tilt) * length, -math.cos(tilt) * length
            pts = [(x0, y - wide / 2, -d + 0.004), (x0 + dx, y - wide / 2, -d + 0.004 + dz), (x0 + dx, y + wide / 2, -d + 0.004 + dz), (x0, y + wide / 2, -d + 0.004)]
            f.quad('ws_sheet_script', *[pose.p(*q) for q in pts])
    if 'stitch' in extras:
        for k in range(3):
            y = h * (0.15 + 0.35 * k)
            tube(f, 'ws_cord', [pose.p(-half, y, 0.0), pose.p(0.0, y, 0.14 * t + 0.001), pose.p(half, y, 0.0)], 0.0013, count=3, ends=False)
    if 'chain' in extras:
        ring_at = pose.p(0.0, h * 0.5, 0.14 * t + 0.004)
        ring(f, 'ws_iron_black', ring_at, 0.012, 0.0022, axis=tuple(pose.axes.T @ np.array([0.0, 0.0, 1.0])), count=10, sides=3)
        chain(f, ring_at, pose.p(0.0, 0.0, 0.14 * t + 0.04), link=0.022, material='ws_iron_black')


def stack(f: Frame, rng: np.random.Generator, x: float, y: float, z: float, count: int, *, tallest: float = 0.3, drift: float = 0.02, specs: list[Spec] | None = None) -> float:
    """``count`` books lying on one another, spines toward +z, with their middles near ``(x, z)`` on a surface at ``y``, the biggest at the bottom, each turned and shifted a little.

    Returns the height of the top.
    """
    items = specs or [random_spec(rng, tallest * (0.95 ** k)) for k in range(count)]
    for spec in sorted(items, key=lambda s: -s.height * s.depth):
        centre = (x + float(rng.uniform(-drift, drift)), y + spec.thick / 2.0 + 0.0035, z + float(rng.uniform(-drift, drift)))
        book(f, spec, lying(spec, centre, float(rng.uniform(-0.15, 0.15))), edges=False)
        y += spec.thick + 0.007
    return y


def random_spec(rng: np.random.Generator, max_height: float, form: Form | None = None) -> Spec:
    """A book of a form chosen by the forms' weights (or the one given), its thickness drawn log-evenly from the form's range and its height following the thickness, up to ``max_height``."""
    if form is None:
        weights = np.array([f.weight for f in FORMS], dtype='f8')
        form = FORMS[int(rng.choice(len(FORMS), p=weights / weights.sum()))]
    thick = float(math.exp(rng.uniform(math.log(form.thick[0]), math.log(form.thick[1]))))
    share = (thick - form.thick[0]) / max(form.thick[1] - form.thick[0], 1e-9)
    height = form.height[0] + (form.height[1] - form.height[0]) * (0.5 * share + 0.5 * float(rng.random()))
    height = max(0.14, min(height, max_height))
    depth = min(0.27, height * float(rng.uniform(0.6, 0.72)))
    # the plain spines and covers of the other bindings dress a quarter of the books, so a row is not twelve colours
    spine = int(rng.integers(0, 16)) if rng.random() < 0.25 else -1
    extras = form.extras if rng.random() < 0.85 else tuple(e for e in form.extras if e in ('ribbon', 'stitch'))
    return Spec(form, thick, height, depth, extras, spine)


def _register_forms() -> None:
    for form in FORMS:
        seed = sum(map(ord, form.name))
        spec = random_spec(np.random.default_rng(seed), form.height[1], form)
        spec_flat = random_spec(np.random.default_rng(seed + 7), form.height[1], form)

        def stand(f: Frame, spec: Spec = spec) -> None:
            book(f, spec, standing(0.0, 0.0, spec.depth / 2.0))

        def lie(f: Frame, spec: Spec = spec_flat) -> None:
            book(f, spec, flat(-spec.depth / 2.0, spec.thick / 2.0 + 0.0035, spec.height / 2.0))

        reach = (0.055 if 'sheets' in spec.extras else 0.0) + (0.04 if 'chain' in spec.extras else 0.0)
        for builder, name, size, notes, tags in ((stand, form_name(form.name), (spec.thick, spec.height, spec.depth + reach), form.notes, ('book', 'tome', form.name)),
                                                  (lie, flat_name(form.name), (spec_flat.depth + reach, spec_flat.thick, spec_flat.height), form.notes + ', lying flat', ('book', 'tome', 'flat', form.name))):
            workshop(name, (size[0] + 0.012, size[1] + 0.012, size[2] + 0.012), notes, kind='book', budget=600, tags=tags)(builder)


# ------------------------------------------------------------------------- runs for the openings of the bookcases


def shelf_name(width_cm: int, clear_cm: int, style: str) -> str:
    """The model name of the run for an opening ``width_cm`` wide and ``clear_cm`` high, of style ``'a'`` or ``'b'``."""
    return 'ws_shelf_%d_%d%s' % (width_cm, clear_cm, style)


def _curio(f: Frame, rng: np.random.Generator, x: float, z: float, room: float, kind: str) -> float:
    """One small thing standing on the shelf at ``(x, z)``, as high as ``room`` allows; returns its width."""
    if kind == 'skull':
        skull(f, x, 0.0, z, float(rng.uniform(-0.6, 0.6)), 0.85)
        return 0.14
    if kind == 'jar':
        height = min(0.2, room - 0.03)
        glass = ('vessel_glass_green', 'vessel_glass_amber', 'vessel_glass_clear')[int(rng.integers(0, 3))]
        liquid = ('murk_green', 'murk_brown', 'potion_amber', 'potion_violet', 'potion_teal')[int(rng.integers(0, 5))]
        radius = float(rng.uniform(0.035, 0.055))
        if rng.random() < 0.3:
            # a blown bottle of the shop's kind, 1,900 triangles; the rest of the shelf's jars are turned and cost a tenth of it
            vessel(f, x, 0.0, z, shape=('round', 'squat', 'flask', 'phial')[int(rng.integers(0, 4))], radius=radius, height=float(rng.uniform(0.6, 1.0)) * height, glass=glass, liquid=liquid,
                   fill=float(rng.uniform(0.4, 0.85)), closure='cork')
        else:
            tall = float(rng.uniform(0.6, 1.0)) * height
            glass_jar(f, x, 0.0, z, radius=radius, height=tall, glass=glass, lid='cork')
            lathe(f, liquid, (x, 0.004, z), [(0.0, 0.0), (radius * 0.88, 0.0), (radius * 0.9, tall * 0.55), (0.0, tall * 0.55)], count=10 if f.detail == 0 else 6)
        return 0.13
    if kind == 'candle':
        witch_candle(f, x, 0.0, z, colour=('green', 'violet')[int(rng.integers(0, 2))], height=0.1, tilt=float(rng.uniform(-0.3, 0.3)))
        return 0.08
    if kind == 'scrolls':
        for k in range(3):
            lathe(f, 'ws_parchment', (x + k * 0.03 - 0.03, 0.02, z - 0.1), [(0.018, 0.0), (0.018, 0.14)], count=8 if f.detail == 0 else 5, axis=(0.0, 0.0, 1.0))
            if f.detail == 0:
                ellipsoid(f, 'ws_wax_red', (x + k * 0.03 - 0.03, 0.02, z + 0.045), (0.012, 0.012, 0.004), count=6, rows=3)
        return 0.16
    if kind == 'box':
        box(f, 'ws_oak_stained', (x - 0.07, 0.0, z - 0.09), (x + 0.07, 0.07, z + 0.03), bevel=0.004, grain=0)
        box(f, 'ws_brass_dark', (x - 0.012, 0.03, z + 0.03), (x + 0.012, 0.05, z + 0.034))
        return 0.17
    # a lump of crystal on a stone
    ellipsoid(f, 'ws_gem_violet', (x, 0.04, z), (0.025, 0.04, 0.025), count=6, rows=4)
    box(f, 'stone_dark', (x - 0.04, 0.0, z - 0.04), (x + 0.04, 0.012, z + 0.04), bevel=0.003)
    return 0.1


def fill_opening(f: Frame, rng: np.random.Generator, width: float, clear: float, style: str) -> None:
    """The contents of an opening ``width`` wide and ``clear`` high, standing on the shelf at ``y = 0`` with the spines at ``z = 0.165``, its middle at ``x = 0``.

    Style ``'a'`` is mostly books, a stack at one end and a curio or two; style ``'b'`` is half curios and papers with fewer books. The tallest book is within a few centimetres of ``clear``.
    """
    spine_z = 0.165
    x = -width / 2 + 0.01
    end = width / 2 - 0.025
    heavy = style == 'a'
    tall_at = int(rng.integers(0, 8))
    items = 0
    while x < end - 0.03:
        roll = rng.random()
        space = end - x
        if roll < (0.12 if heavy else 0.3) and space > 0.18:
            # a gap with a curio
            kind = ('jar', 'jar', 'jar', 'candle', 'candle', 'scrolls', 'scrolls', 'box', 'crystal', 'jar', 'skull', 'scrolls')[int(rng.integers(0, 12))]
            if kind == 'skull' and clear < 0.2:
                kind = 'candle'
            x += _curio(f, rng, x + 0.07, spine_z - 0.1, clear, kind) + 0.02
        elif roll < (0.2 if heavy else 0.4) and space > 0.3:
            # a stack lying flat
            n = int(rng.integers(2, 6))
            stack(f, rng, x + 0.15, 0.0, spine_z - 0.14, n, tallest=min(0.28, clear - 0.04), drift=0.01)
            x += 0.31
        else:
            run = int(rng.integers(3, 9))
            row_top = 0.0
            start = x
            leaning = rng.random() < 0.3
            for k in range(run):
                spec = random_spec(rng, clear - 0.015)
                if spec.thick < 0.045:
                    spec.extras = tuple(e for e in spec.extras if e in ('ribbon', 'stitch'))
                if items == tall_at and spec.height < clear - 0.03:
                    spec.height = clear - 0.02
                    spec.depth = min(0.27, spec.height * 0.66)
                if x + spec.thick > end:
                    if end - x < 0.014:
                        break
                    spec = Spec(BY_NAME['pamphlet'], min(end - x - 0.001, 0.016), float(rng.uniform(0.14, min(0.2, clear - 0.02))), 0.12)
                lean = float(rng.uniform(0.1, 0.32)) if (leaning and k == run - 1) else float(rng.uniform(-0.03, 0.03)) if rng.random() < 0.15 else 0.0
                out = 0.07 if (rng.random() < 0.05 and not leaning) else 0.0
                spine_at = spine_z + out
                if lean:
                    x += spec.height * math.sin(lean) * 0.5
                book(f, spec, standing(x + spec.thick / 2, abs(math.sin(lean)) * spec.thick / 2 + 0.0015, spine_at, lean=-lean), edges=False)
                x += spec.thick + 0.0008 + (spec.height * math.sin(abs(lean)) * 0.55 if lean else 0.0)
                row_top = max(row_top, spec.height)
                items += 1
            # a volume wedged crosswise on the row, over the heads of those below; every level draws from the generator alike so the levels hold the same books
            wedge = rng.random() < 0.55
            spec = random_spec(rng, 0.26)
            mid = start + (x - start) * float(rng.uniform(0.3, 0.7))
            if wedge and clear - row_top > 0.05 and x - start > 0.2:
                if row_top + spec.thick < clear - 0.005:
                    book(f, spec, lying(spec, (mid, row_top + spec.thick / 2.0 + 0.004, spine_z - spec.depth / 2.0 - 0.005), float(rng.uniform(-0.1, 0.1))), edges=False)


def _fill(f: Frame, width: float, clear: float, style: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    if f.detail >= 2:
        # two boxes of dark leather for the rows
        halves = (('ws_book_oxblood', -width / 2, -0.01, 0.9), ('ws_book_green', 0.01, width / 2, 0.75))
        massing(f, *[(material, (x0, 0.0, 0.06), (x1, h * clear, 0.17)) for material, x0, x1, h in halves])
        return
    fill_opening(f, rng, width, clear, style)


def _register_shelves() -> None:
    for width_cm in SHELF_WIDTHS:
        for clear_cm in SHELF_CLEARS:
            if width_cm == 91 and clear_cm != 31:
                continue
            for style in SHELF_STYLES[width_cm]:
                width, clear = width_cm / 100.0, clear_cm / 100.0

                def build(f: Frame, width: float = width, clear: float = clear, style: str = style, seed: int = width_cm * 977 + clear_cm * 31 + ord(style)) -> None:
                    _fill(f, width, clear, style, seed)

                workshop(shelf_name(width_cm, clear_cm, style), (width, clear, 0.25), 'the books, stacks and curios of one bookcase opening %.2f m wide and %.2f m high' % (width, clear), kind='shelf',
                         budget=int(3600 * width) + 1100, tags=('shelf', 'books'))(build)


_register_forms()
_register_shelves()
