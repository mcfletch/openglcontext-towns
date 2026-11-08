"""Painted facades for houses seen from far off: one bay of timber-framed wall per image, with or without its window."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

__all__ = ['TONES', 'TIMBERS', 'TIMBER_SUFFIX', 'BAY', 'SIZE', 'STYLES', 'draw_bay', 'bake_facades', 'bake_light_pool']

#: The metres of wall one image covers across and up: one bay of one storey.
BAY = 2.6

#: Plaster colours, by the tone name the houses use.
TONES: dict[str, tuple[int, int, int]] = {
    'white': (226, 222, 210), 'cream': (222, 205, 160), 'ochre': (214, 168, 92), 'pink': (214, 170, 150),
    'sage': (170, 186, 146), 'terracotta': (200, 128, 98), 'grey': (178, 178, 176), 'worn': (196, 186, 164),
}
SIZE = 256
BEAM = (58, 36, 26)
#: The timber colours a painted facade comes in, by the suffix of the material name (none for the dark oak): near the mean colour of the full build's
#: ``oak_dark``, ``oak_red`` and ``oak_mid``.
TIMBERS: dict[str, tuple[int, int, int]] = {'': BEAM, '_red': (96, 34, 20), '_mid': (112, 82, 52)}
#: The suffix of the facade pictures for each timber material the houses use; any other timber takes the dark oak's.
TIMBER_SUFFIX = {'oak_dark': '', 'oak_red': '_red', 'oak_mid': '_mid'}
#: The wall styles of the full build: studs about a metre apart and braced, studs 36 cm apart, and a grid of posts and rails.
STYLES = ('panel', 'close', 'grid')


def _plaster(colour: tuple[int, int, int], seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, (SIZE // 4, SIZE // 4))
    layer = np.asarray(Image.fromarray(((noise - np.min(noise)) / float(np.max(noise) - np.min(noise)) * 255).astype('u1')).resize((SIZE, SIZE), Image.Resampling.BICUBIC), dtype='f4') / 255.0
    base = np.array(colour, dtype='f4')[None, None, :] * (0.88 + 0.22 * layer[..., None])
    return Image.fromarray(np.clip(base, 0, 255).astype('u1'))


def draw_bay(colour: tuple[int, int, int], *, window: bool, seed: int, style: str = 'panel', beam: tuple[int, int, int] = BEAM) -> Image.Image:
    """A timber-framed bay in a wall ``style``: posts at the sides, a rail at the foot and head, the studs of the style, and a shuttered window if ``window``."""
    image = _plaster(colour, seed)
    d = ImageDraw.Draw(image)
    post, rail = 18, 20
    d.rectangle([0, 0, post, SIZE], fill=beam)
    d.rectangle([SIZE - post, 0, SIZE, SIZE], fill=beam)
    d.rectangle([0, 0, SIZE, rail], fill=beam)
    d.rectangle([0, SIZE - rail, SIZE, SIZE], fill=beam)
    if style == 'close':
        for x in range(post + 12, SIZE - post - 6, 26):
            d.rectangle([x, rail, x + 8, SIZE - rail], fill=beam)
    elif style == 'grid':
        d.rectangle([SIZE // 2 - 9, 0, SIZE // 2 + 9, SIZE], fill=beam)
        d.rectangle([0, SIZE // 2 - 8, SIZE, SIZE // 2 + 8], fill=beam)
    else:
        for x in (SIZE // 3, 2 * SIZE // 3):
            d.rectangle([x - 6, rail, x + 6, SIZE - rail], fill=beam)
    if window:
        wx0, wx1, wy0, wy1 = 88, 168, 92, 186
        for x0, x1 in ((wx0 - 34, wx0 - 4), (wx1 + 4, wx1 + 34)):
            d.rectangle([x0, wy0 - 4, x1, wy1 + 4], fill=(70, 96, 70))
            for y in range(wy0, wy1, 9):
                d.line([x0 + 3, y, x1 - 3, y], fill=(50, 74, 52), width=1)
        d.rectangle([wx0 - 6, wy0 - 6, wx1 + 6, wy1 + 6], fill=(236, 232, 220))
        d.rectangle([wx0, wy0, wx1, wy1], fill=(34, 52, 62))
        d.line([wx0, (wy0 + wy1) // 2, wx1, (wy0 + wy1) // 2], fill=(210, 206, 196), width=3)
        d.line([(wx0 + wx1) // 2, wy0, (wx0 + wx1) // 2, wy1], fill=(210, 206, 196), width=3)
        d.rectangle([wx0 - 10, wy1 + 6, wx1 + 10, wy1 + 14], fill=beam)
        # a flower box now and then
        if seed % 3 == 0:
            d.rectangle([wx0 - 8, wy1 + 14, wx1 + 8, wy1 + 26], fill=(88, 56, 36))
            for x in range(wx0 - 4, wx1 + 6, 10):
                d.ellipse([x, wy1 + 8, x + 12, wy1 + 20], fill=(70, 120, 60))
                d.ellipse([x + 2, wy1 + 6, x + 8, wy1 + 12], fill=(220, 90, 90))
    elif style == 'panel':
        for x0, x1 in ((post, SIZE // 3), (SIZE // 3, 2 * SIZE // 3), (2 * SIZE // 3, SIZE - post)):
            d.line([x0, SIZE - rail, x1, rail], fill=beam, width=10)
    elif style == 'grid':
        d.line([post, SIZE // 2 + 8, SIZE // 2 - 9, rail], fill=beam, width=10)
        d.line([SIZE - post, SIZE // 2 + 8, SIZE // 2 + 9, rail], fill=beam, width=10)
    # grime running down from the head rail
    grime = Image.new('L', (SIZE, SIZE), 0)
    gd = ImageDraw.Draw(grime)
    for x in range(post + 6, SIZE - post, 22):
        gd.rectangle([x, rail, x + 5, rail + 30 + (x * 7) % 50], fill=70)
    shade = grime.filter(ImageFilter.GaussianBlur(5))
    return Image.composite(Image.new('RGB', (SIZE, SIZE), (40, 34, 26)), image, shade)


def bake_facades(directory: Path) -> None:
    """Write ``facade_<tone>_<style>[<timber>]_diff.png`` (a bay with a window) and ``wall_<tone>_<style>[<timber>]_diff.png`` (a bay without) for each
    tone, wall style and timber colour (:data:`TIMBERS`)."""
    directory.mkdir(parents=True, exist_ok=True)
    for k, (tone, colour) in enumerate(TONES.items()):
        for style in STYLES:
            for suffix, beam in TIMBERS.items():
                for prefix, window in (('facade', True), ('wall', False)):
                    target = directory / ('%s_%s_%s%s_diff.png' % (prefix, tone, style, suffix))
                    if not target.exists():
                        partial = target.with_suffix('.part')
                        draw_bay(colour, window=window, seed=k * 3 + (1 if window else 2), style=style, beam=beam).save(partial, format='PNG')
                        partial.replace(target)


def bake_light_pool(directory: Path) -> None:
    """Write ``light_pool_diff.png``: a warm disc whose opacity falls off smoothly, for the light a window or lamp throws on the street."""
    target = directory / 'light_pool_diff.png'
    if target.exists():
        return
    size = 128
    y, x = np.mgrid[0:size, 0:size].astype('f4')
    r = np.hypot(x - size / 2 + 0.5, y - size / 2 + 0.5) / (size / 2)
    alpha = np.clip(1.0 - r, 0.0, 1.0) ** 1.8
    rgba = np.zeros((size, size, 4), dtype='u1')
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 255, 170, 80
    rgba[..., 3] = (alpha * 150).astype('u1')
    partial = target.with_suffix('.part')
    Image.fromarray(rgba, 'RGBA').save(partial, format='PNG')
    partial.replace(target)
