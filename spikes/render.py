"""Render the saved views of a scene through the engine's viewer.

    python spikes/render.py scene.glb --out images/ [--only name ...] [--environment sky.hdr]
"""
from __future__ import annotations

import argparse

from openglcontext_towns.views import render_views

parser = argparse.ArgumentParser()
parser.add_argument('glb')
parser.add_argument('--out', required=True)
parser.add_argument('--only', nargs='*', default=())
parser.add_argument('--environment', default=None)
parser.add_argument('--size', default='1600x900')
args = parser.parse_args()
for path in render_views(args.glb, args.out, only=tuple(args.only), size=args.size, environment=args.environment):
    print(path)
