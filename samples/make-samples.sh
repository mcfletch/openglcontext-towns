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
bake fantasy-city-night --style fantasy --seed 12 --radius 420 --density 2 --thieves --river --river-width 18 --relief 6 --parishes 4 --extent 240 --mood night
bake fantasy --style fantasy --seed 4 --river --river-width 14 --relief 6 --parishes 2 --extent 130
bake fantasy-night --style fantasy --seed 4 --river --river-width 14 --relief 6 --parishes 2 --extent 130 --mood night
# the same style at other sizes and densities: a hamlet, a city with a dense thieves' quarter, and a packed one with almost no green
bake fantasy-hamlet --style fantasy --seed 9 --radius 90 --relief 4 --extent 100
bake fantasy-city --style fantasy --seed 12 --radius 420 --density 2 --thieves --river --river-width 18 --relief 6 --parishes 4 --extent 240
bake fantasy-packed --style fantasy --seed 4 --radius 320 --density 3 --thieves --relief 5 --parishes 3 --extent 175
bake english --style english --seed 7 --relief 5 --extent 130
bake german --style german --seed 11 --relief 4 --thieves --extent 130
bake breton --style breton --seed 3 --relief 9 --extent 130
bake italian --style italian --seed 5 --river --river-width 10 --relief 7 --extent 130

# every kind of building in three levels of detail, a camera each: oglc-view samples/gallery/gallery-00.glb
rm -rf samples/gallery; oglc-town gallery samples/gallery --style fantasy --seed 12 --radius 420 --density 2 --thieves --count 500
