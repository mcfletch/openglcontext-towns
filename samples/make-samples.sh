#!/bin/sh
# Bake the sample towns as 3D Tiles datasets from the code in this checkout, replacing any earlier ones.
# Open one with: oglc-view samples/tiles-fantasy/tileset.json
set -e
cd "$(dirname "$0")/.."
bake() {
    name=$1; shift
    rm -rf "samples/tiles-$name"
    oglc-town bake "samples/tiles-$name" "$@"
}
bake fantasy --style fantasy --seed 4 --river --river-width 14 --relief 6 --parishes 2 --extent 130
bake fantasy-night --style fantasy --seed 4 --river --river-width 14 --relief 6 --parishes 2 --extent 130 --mood night
bake english --style english --seed 7 --relief 5 --extent 130
bake german --style german --seed 11 --relief 4 --thieves --extent 130
bake breton --style breton --seed 3 --relief 9 --extent 130
bake italian --style italian --seed 5 --river --river-width 10 --relief 7 --extent 130
