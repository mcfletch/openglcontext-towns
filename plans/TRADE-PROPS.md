# Trade props and goods

Props that a trade's workshop or shop needs, and the small goods they hold and sell, as registered furnishings in
`opengl_towns.heroes.trades`. The town-house furnisher places them by trade (`townhouse.traderooms`, below); `oglc-trade-props` shows them in rooms.

## Structure

| module | what it holds |
|---|---|
| `smithy`, `bakery`, `butcher`, `chandler`, `potter`, `draper`, `shop` | the props of each trade, each module's `PIECES`; helper modules `<trade>_*.py` hold shared parts |
| `goods`, `goods_<category>` | the goods registry, the `@good` decorator, `scatter_goods` and the goods of each category |
| `kit` | each trade's pieces by role (wall, floor, counter, shelving) and the goods categories it sells; the surfaces of a counter or a shelving unit |
| `materials` | procedural textures and the materials of cloth, glaze, iron, brick, food and wax, added by `hero_library` |
| `shapes`, `containers` | smooth parametric surfaces (`blob`, `spindle`, `lathe`, `tube`) and baskets, crates and sacks |
| `organics`, `organics/` | the stored models of carcasses and fish, and the stand-ins drawn when a model is not stored |
| `review` | contact sheets of any furnishing or good from several sides, drawn offscreen |
| `vignette` | the rooms of `oglc-trade-props` |

A prop is an ordinary `@furnishing`: origin on the floor at the middle of its footprint, front toward +z, three levels of detail,
at most 4000 triangles at level 0 (`tests/heroes/test_furnishings.py` holds every furnishing to this). A prop with boards for goods
lists them in its module's `SHELVES` as `(y, x0, z0, x1, z1)` in the piece's frame.

## Goods

A good is a small furnishing registered with `@good(name, category, size, notes, ...)`. It is also the furnishing `good_<name>`, so
`placed()` and the `MSFT_lod` levels work as for any prop. `GOODS` maps names to `Good`; `goods_in(category)` lists a category.
The categories are `bakery`, `butcher`, `chandler`, `potter`, `draper`, `smithy`, `produce`, `fish`, `dairy` and `general`.

    scatter_goods(category, rect, stream, density=0.5, *, names=None, arrangement='scatter', gap=0.015, maximum=200)

lays goods of a category on a flat top. `rect` is `(x0, z0, x1, z1)` in the surface's frame, `z1` the front edge. `density` is the
share of the area covered. `arrangement='scatter'` puts goods at random places and turns; `'rows'` lays runs of one good along the front edge,
as on a shelf. It returns `GoodPlacement(name, x, y, z, yaw)`: `x` and `z` are the middle of the good's base and `y` is its height over
the surface (above 0 for a good standing on another one). No two footprints overlap, none crosses the edge, and a good on top of
another lies wholly within the footprint under it. The same `Stream` gives the same placements. A good that does not fit is left out.

`kit.surfaces(piece)` gives the `Surface(piece, y, rect)` of a counter, a table or each board of a shelving unit, and `kit.TRADES`
names the categories each trade sells.

## Organic models

Carcasses, ham, fowl, hare and fish come from the generation service (FLUX picture, then a mesh), made by `tools/organics/make.py`
and stored in `heroes/trades/organics/` as `<name>.npz` (three levels) and `<name>.jpg` (skin); `tools/organics/README.md` has the
procedure. `organics.place_organic(f, name, ...)` draws a stored model, or a plain turned stand-in of the same extent when it is not stored.
All nine are stored: `pig_carcass`, `sheep_carcass`, `beef_side`, `ham`, `fowl`, `hare`, `fish_herring`, `fish_trout`, `fish_pike`.
`sheep_carcass` is a split lamb on its shank and `ham` has a red-brown skin; both are candidates for another generation.

The magic-shop branch has its own `heroes/organics` package with the same file format. The two packages do not share a name, and the
two data directories do not overlap.

## In town houses

`opengl_towns.townhouse.traderooms` holds one `Recipe` for each trade: the props of the trade, in the order they are placed, with the
rule that places each (against the chimney wall, along the back, in the open with floor about it) and the goods each carries.
`kit.surfaces` gives the tops that `scatter_goods` fills; a counter, a shelving unit or a table is dressed from its own list, and a
piece the kit does not list (a tavern's trestle table) from its flat top. The furnisher needs each piece's footprint without building the
model, so `townhouse.tradesizes` holds `(x0, x1, z0, z1, top)` for every prop and good; `python tools/townhouse/sizes.py` writes it, and
`tests/townhouse/test_footprints.py` fails for a model that has outgrown its figure. The design is in `TOWNHOUSE-INTERIORS.md`.

`oglc-townhouse smithy.glb --trade smithy` writes a smithy with its inside; `--seed` draws another.

## Viewing

    oglc-trade-props /path/trade-props.glb
    oglc-view /path/trade-props.glb --camera smithy

Seven open-fronted rooms 6 m by 4.6 m, one for each trade, with the props against the walls and goods on the counters, tables and
shelves. Cameras: `<trade>`, `<trade>-left`, `<trade>-right` and `overview`. `--trades smithy bakery` writes only those, `--seed`
changes the goods.

Contact sheets of single pieces: `python -m opengl_towns.heroes.trades.review NAME... --out sheet.png --views left back --level 0`
(a good is `good_<name>`).

## Limits

- `containers.sack` draws a tied or open sack as a rounded pot shape; a flour or grain sack reads as a bag only at a distance.
- `smithy_bellows` draws its leather lobes as smooth boards; `smithy_forge` has a small firebed.
- `potter_clay_bin` and the clay of `potter_wedging_table` shade smooth.
- Rope is drawn without a lay.
- The sizes of `ham_board`, `hare_pair`, `herring_board`, `trout_basket`, `pike_board` and `butcher_hook_rail` are measured against the stored
  organic models; storing a different model means measuring them again (`tests/heroes/test_trade_goods_models.py` checks every good).
- `butcher_hook_rail` is 3838 triangles at level 0, drawn with the carcasses one level coarser.
- The vignette's goods are laid on the tops listed in `kit.TOPS` and `SHELVES`; a table with a rule or a pin standing on it has a lower top
  than its declared height.

## Contents

| prop | triangles L0 / L1 / L2 | size w x h x d, m |
|---|---|---|
| `smithy_forge` | 1652 / 532 / 82 | 1.56 x 2.60 x 1.05 |
| `smithy_bellows` | 1836 / 706 / 56 | 0.72 x 1.69 x 2.00 |
| `smithy_anvil` | 1080 / 298 / 34 | 0.70 x 0.80 x 0.58 |
| `smithy_trough` | 846 / 250 / 22 | 1.00 x 0.57 x 0.52 |
| `smithy_grindstone` | 974 / 392 / 46 | 0.97 x 0.93 x 0.60 |
| `smithy_tool_rack` | 3598 / 1830 / 56 | 1.70 x 2.00 x 0.20 |
| `smithy_hung_goods` | 3661 / 1957 / 44 | 1.58 x 2.00 x 0.34 |
| `smithy_bar_rack` | 704 / 192 / 42 | 0.90 x 1.47 x 0.50 |
| `smithy_bench` | 2110 / 720 / 56 | 1.71 x 0.98 x 0.99 |
| `smithy_coal_bin` | 1672 / 458 / 34 | 1.10 x 1.16 x 0.90 |
| `smithy_nail_barrel` | 1764 / 664 / 10 | 0.62 x 0.82 x 0.62 |
| `smithy_chest` | 650 / 342 / 10 | 1.06 x 0.62 x 0.55 |
| `bakery_oven` | 2603 / 663 / 46 | 2.28 x 2.70 x 1.83 |
| `bakery_woodstack` | 1512 / 818 / 20 | 1.54 x 1.17 x 0.70 |
| `bakery_trough` | 1438 / 312 / 32 | 1.52 x 0.97 x 0.70 |
| `bakery_flour_bins` | 3044 / 868 / 36 | 1.30 x 1.40 x 0.62 |
| `bakery_flour_sacks` | 1760 / 748 / 22 | 1.03 x 0.72 x 0.90 |
| `bakery_counter` | 2152 / 842 / 22 | 2.60 x 0.95 x 0.74 |
| `bakery_shelves` | 1744 / 240 / 68 | 1.80 x 2.05 x 0.44 |
| `bakery_rack` | 3312 / 948 / 60 | 0.94 x 1.55 x 0.52 |
| `bakery_boards` | 812 / 272 / 42 | 1.82 x 1.19 x 0.70 |
| `bakery_table` | 1756 / 626 / 22 | 1.50 x 0.91 x 0.78 |
| `butcher_chopping_block` | 2398 / 1038 / 34 | 0.69 x 0.92 x 0.69 |
| `butcher_hook_rail` | 3675 / 1113 / 66 | 1.80 x 2.20 x 0.83 |
| `butcher_slab_counter` | 1356 / 468 / 56 | 1.80 x 0.94 x 0.80 |
| `butcher_scales` | 1562 / 920 / 58 | 0.49 x 0.37 x 0.16 |
| `butcher_tub` | 1316 / 534 / 20 | 0.64 x 0.56 x 0.79 |
| `butcher_knife_rack` | 1328 / 688 / 46 | 1.02 x 0.62 x 0.12 |
| `butcher_bench` | 1582 / 640 / 88 | 1.50 x 1.52 x 0.78 |
| `butcher_salting_trough` | 2212 / 636 / 76 | 1.40 x 0.95 x 0.60 |
| `butcher_joint_rack` | 2348 / 721 / 46 | 1.26 x 0.75 x 0.23 |
| `chandler_tallow_vat` | 1936 / 804 / 60 | 0.99 x 1.21 x 0.85 |
| `chandler_dipping_frame` | 2848 / 1120 / 64 | 1.38 x 2.01 x 0.98 |
| `chandler_wax_blocks` | 3106 / 1499 / 34 | 1.00 x 0.55 x 0.82 |
| `chandler_candle_rack` | 2994 / 930 / 44 | 1.20 x 1.85 x 0.82 |
| `chandler_wall_rack` | 1764 / 548 / 22 | 1.34 x 1.00 x 0.17 |
| `chandler_shelves` | 2008 / 560 / 58 | 1.58 x 1.94 x 0.43 |
| `chandler_stock` | 3976 / 1006 / 76 | 1.54 x 1.96 x 0.92 |
| `potter_kick_wheel` | 2680 / 1125 / 38 | 0.89 x 1.03 x 1.15 |
| `potter_kiln` | 2300 / 906 / 78 | 1.83 x 1.94 x 2.04 |
| `potter_shelves` | 1296 / 524 / 78 | 1.74 x 1.95 x 0.45 |
| `potter_drying_rack` | 3156 / 582 / 68 | 1.47 x 1.85 x 0.63 |
| `potter_drying_boards` | 3618 / 1054 / 12 | 1.39 x 1.56 x 0.76 |
| `potter_clay_bin` | 1240 / 330 / 22 | 1.00 x 0.69 x 0.68 |
| `potter_wedging_table` | 762 / 214 / 34 | 1.20 x 0.97 x 0.66 |
| `potter_glaze_tub` | 2860 / 1138 / 72 | 1.12 x 0.77 x 0.65 |
| `draper_shelving` | 3008 / 1460 / 66 | 1.86 x 2.30 x 0.54 |
| `draper_table` | 1872 / 606 / 64 | 2.40 x 0.97 x 0.89 |
| `draper_rail` | 1960 / 1016 / 32 | 1.90 x 2.04 x 0.50 |
| `draper_cabinet` | 2928 / 852 / 34 | 1.04 x 1.32 x 0.64 |
| `draper_scales` | 924 / 486 / 58 | 0.48 x 0.35 x 0.14 |
| `draper_stool` | 1024 / 576 / 34 | 0.40 x 0.60 x 0.40 |
| `draper_counter` | 1820 / 456 / 46 | 2.27 x 1.40 x 0.62 |
| `draper_display` | 1868 / 712 / 54 | 1.46 x 1.06 x 0.90 |
| `shop_counter` | 1212 / 216 / 22 | 1.54 x 0.96 x 0.62 |
| `shop_counter_long` | 1138 / 240 / 22 | 2.64 x 0.95 x 0.62 |
| `shop_shelves_3` | 404 / 164 / 66 | 1.47 x 1.54 x 0.36 |
| `shop_shelves_4` | 492 / 188 / 66 | 1.47 x 2.04 x 0.36 |
| `shop_sign_bracket` | 1758 / 340 / 34 | 0.18 x 2.60 x 1.02 |
| `shop_till` | 986 / 184 / 30 | 0.50 x 0.17 x 0.34 |
| `shop_stock` | 3520 / 804 / 54 | 1.42 x 1.03 x 0.79 |
| `shop_shutter_counter` | 2008 / 348 / 70 | 1.76 x 2.45 x 0.75 |

| good | category | triangles L0 / L1 / L2 | size w x h x d, m |
|---|---|---|---|
| `loaf_round` | bakery | 356 / 48 / 24 | 0.196 x 0.108 x 0.190 |
| `loaf_long` | bakery | 590 / 88 / 42 | 0.340 x 0.078 x 0.110 |
| `loaf_plait` | bakery | 804 / 288 / 60 | 0.310 x 0.077 x 0.104 |
| `loaf_flat` | bakery | 140 / 32 / 12 | 0.258 x 0.067 x 0.250 |
| `rolls_basket` | bakery | 1482 / 468 / 42 | 0.330 x 0.120 x 0.330 |
| `loaf_cob` | bakery | 580 / 110 / 24 | 0.210 x 0.110 x 0.210 |
| `loaf_rye` | bakery | 514 / 88 / 42 | 0.220 x 0.070 x 0.140 |
| `pretzel` | bakery | 794 / 166 / 12 | 0.195 x 0.050 x 0.172 |
| `bun_tray` | bakery | 796 / 348 / 24 | 0.400 x 0.058 x 0.300 |
| `pie` | bakery | 928 / 332 / 36 | 0.258 x 0.076 x 0.258 |
| `honey_cake` | bakery | 496 / 140 / 24 | 0.210 x 0.066 x 0.210 |
| `flour_sack` | bakery | 526 / 244 / 42 | 0.300 x 0.337 x 0.185 |
| `wheat_sheaf` | bakery | 680 / 282 / 36 | 0.170 x 0.400 x 0.170 |
| `joint_leg` | butcher | 968 / 298 / 24 | 0.420 x 0.102 x 0.240 |
| `sausage_string` | butcher | 258 / 160 / 10 | 0.430 x 0.036 x 0.095 |
| `ham_board` | butcher | 510 / 98 / 24 | 0.520 x 0.122 x 0.340 |
| `bacon_side` | butcher | 600 / 280 / 10 | 0.360 x 0.050 x 0.170 |
| `meat_board` | butcher | 1084 / 516 / 24 | 0.460 x 0.060 x 0.320 |
| `hare_pair` | butcher | 1100 / 244 / 58 | 0.390 x 0.644 x 0.287 |
| `fowl_board` | butcher | 1544 / 386 / 24 | 0.420 x 0.150 x 0.270 |
| `cleaver` | butcher | 116 / 60 / 20 | 0.300 x 0.026 x 0.100 |
| `lard_tub` | butcher | 704 / 396 / 22 | 0.226 x 0.210 x 0.226 |
| `roast_tied` | butcher | 931 / 193 / 10 | 0.250 x 0.097 x 0.120 |
| `candle_tallow` | chandler | 202 / 67 / 12 | 0.025 x 0.213 x 0.027 |
| `candles_dozen` | chandler | 912 / 420 / 18 | 0.105 x 0.201 x 0.095 |
| `candles_pair` | chandler | 314 / 146 / 36 | 0.079 x 0.220 x 0.025 |
| `candle_beeswax` | chandler | 144 / 78 / 12 | 0.025 x 0.281 x 0.025 |
| `candle_pricket` | chandler | 347 / 163 / 24 | 0.100 x 0.203 x 0.097 |
| `candlestick_brass` | chandler | 676 / 235 / 44 | 0.090 x 0.221 x 0.090 |
| `rushlight` | chandler | 304 / 182 / 26 | 0.109 x 0.207 x 0.090 |
| `lamp_oil_clay` | chandler | 361 / 225 / 23 | 0.138 x 0.049 x 0.092 |
| `lantern_horn` | chandler | 572 / 341 / 28 | 0.140 x 0.338 x 0.140 |
| `rope_coil_small` | chandler | 576 / 244 / 50 | 0.232 x 0.034 x 0.179 |
| `soap_stack` | chandler | 264 / 72 / 12 | 0.104 x 0.085 x 0.105 |
| `wax_pot` | chandler | 308 / 160 / 25 | 0.135 x 0.143 x 0.132 |
| `jar_small_terracotta` | potter | 588 / 168 / 35 | 0.172 x 0.208 x 0.172 |
| `jar_small_green` | potter | 588 / 168 / 35 | 0.172 x 0.208 x 0.172 |
| `jar_large_terracotta` | potter | 696 / 208 / 35 | 0.344 x 0.460 x 0.416 |
| `jar_large_brown` | potter | 696 / 208 / 35 | 0.344 x 0.460 x 0.416 |
| `jar_large_green` | potter | 696 / 208 / 35 | 0.344 x 0.460 x 0.416 |
| `amphora_terracotta` | potter | 748 / 208 / 35 | 0.256 x 0.412 x 0.200 |
| `amphora_amber` | potter | 748 / 208 / 35 | 0.256 x 0.412 x 0.200 |
| `jug_green` | potter | 620 / 180 / 35 | 0.219 x 0.226 x 0.175 |
| `jug_brown` | potter | 620 / 180 / 35 | 0.219 x 0.226 x 0.175 |
| `jug_white` | potter | 620 / 180 / 35 | 0.219 x 0.226 x 0.175 |
| `pitcher_blue` | potter | 700 / 216 / 35 | 0.228 x 0.310 x 0.140 |
| `pitcher_white` | potter | 700 / 216 / 35 | 0.228 x 0.310 x 0.140 |
| `pitcher_yellow` | potter | 700 / 216 / 35 | 0.228 x 0.310 x 0.140 |
| `cooking_pot_terracotta` | potter | 756 / 248 / 50 | 0.288 x 0.198 x 0.216 |
| `cooking_pot_brown` | potter | 756 / 248 / 50 | 0.288 x 0.198 x 0.216 |
| `pipkin_amber` | potter | 566 / 246 / 35 | 0.221 x 0.138 x 0.140 |
| `pipkin_terracotta` | potter | 566 / 246 / 35 | 0.221 x 0.138 x 0.140 |
| `bowl_small_terracotta` | potter | 406 / 171 / 35 | 0.140 x 0.055 x 0.140 |
| `bowl_small_white` | potter | 406 / 171 / 35 | 0.140 x 0.055 x 0.140 |
| `bowl_small_blue` | potter | 406 / 171 / 35 | 0.140 x 0.055 x 0.140 |
| `bowl_medium_terracotta` | potter | 464 / 190 / 35 | 0.220 x 0.075 x 0.220 |
| `bowl_medium_white` | potter | 464 / 190 / 35 | 0.220 x 0.075 x 0.220 |
| `bowl_medium_yellow` | potter | 464 / 190 / 35 | 0.220 x 0.075 x 0.220 |
| `bowl_large_terracotta` | potter | 464 / 190 / 35 | 0.340 x 0.100 x 0.340 |
| `bowl_large_brown` | potter | 464 / 190 / 35 | 0.340 x 0.100 x 0.340 |
| `dish_white` | potter | 306 / 132 / 42 | 0.284 x 0.034 x 0.280 |
| `dish_yellow` | potter | 306 / 132 / 42 | 0.284 x 0.034 x 0.280 |
| `mug_brown` | potter | 596 / 180 / 35 | 0.143 x 0.114 x 0.097 |
| `mug_green` | potter | 596 / 180 / 35 | 0.143 x 0.114 x 0.097 |
| `bottle_brown` | potter | 518 / 171 / 35 | 0.096 x 0.248 x 0.094 |
| `bottle_white` | potter | 518 / 171 / 35 | 0.096 x 0.248 x 0.094 |
| `bottle_green` | potter | 518 / 171 / 35 | 0.096 x 0.248 x 0.094 |
| `chamber_pot_white` | potter | 639 / 180 / 35 | 0.268 x 0.119 x 0.214 |
| `chamber_pot_amber` | potter | 639 / 180 / 35 | 0.268 x 0.119 x 0.214 |
| `flower_pot_terracotta` | potter | 480 / 200 / 35 | 0.190 x 0.174 x 0.190 |
| `cup_white` | potter | 500 / 199 / 35 | 0.117 x 0.068 x 0.082 |
| `cup_blue` | potter | 500 / 199 / 35 | 0.117 x 0.068 x 0.082 |
| `pig_terracotta` | potter | 520 / 272 / 40 | 0.261 x 0.138 x 0.104 |
| `pig_amber` | potter | 520 / 272 / 40 | 0.261 x 0.138 x 0.104 |
| `pig_green` | potter | 520 / 272 / 40 | 0.261 x 0.138 x 0.104 |
| `bolt_madder` | draper | 500 / 156 / 10 | 0.560 x 0.147 x 0.270 |
| `bolt_woad` | draper | 500 / 156 / 10 | 0.560 x 0.147 x 0.270 |
| `bolt_lincoln_green` | draper | 500 / 156 / 10 | 0.560 x 0.147 x 0.270 |
| `bolt_weld` | draper | 500 / 156 / 10 | 0.560 x 0.147 x 0.270 |
| `bolt_undyed_wool` | draper | 500 / 156 / 10 | 0.560 x 0.147 x 0.270 |
| `bolt_stripe` | draper | 500 / 156 / 10 | 0.560 x 0.147 x 0.270 |
| `bolt_check` | draper | 500 / 156 / 10 | 0.560 x 0.147 x 0.270 |
| `cloth_stack_woad` | draper | 136 / 44 / 10 | 0.360 x 0.090 x 0.250 |
| `cloth_stack_russet` | draper | 136 / 44 / 10 | 0.360 x 0.090 x 0.250 |
| `cloth_stack_linen` | draper | 136 / 44 / 10 | 0.360 x 0.090 x 0.250 |
| `cloth_stack_green` | draper | 136 / 44 / 10 | 0.360 x 0.090 x 0.250 |
| `cloth_fold_check` | draper | 272 / 88 / 10 | 0.400 x 0.180 x 0.280 |
| `cloth_fold_stripe` | draper | 272 / 88 / 10 | 0.400 x 0.180 x 0.280 |
| `thread_tray` | draper | 1020 / 540 / 22 | 0.220 x 0.079 x 0.130 |
| `wool_skein_madder` | draper | 848 / 288 / 10 | 0.190 x 0.048 x 0.100 |
| `wool_skein_woad` | draper | 848 / 288 / 10 | 0.190 x 0.048 x 0.100 |
| `yarn_ball_woad` | draper | 608 / 48 / 24 | 0.136 x 0.098 x 0.092 |
| `yarn_ball_madder` | draper | 608 / 48 / 24 | 0.136 x 0.098 x 0.092 |
| `yarn_ball_wool` | draper | 608 / 48 / 24 | 0.136 x 0.098 x 0.092 |
| `ribbon_rolls` | draper | 576 / 180 / 10 | 0.170 x 0.050 x 0.120 |
| `flax_hank` | draper | 940 / 182 / 10 | 0.340 x 0.074 x 0.140 |
| `shears` | draper | 306 / 120 / 10 | 0.244 x 0.013 x 0.126 |
| `fleece_basket` | draper | 1422 / 376 / 22 | 0.430 x 0.410 x 0.430 |
| `rug_roll` | draper | 528 / 156 / 10 | 0.630 x 0.218 x 0.215 |
| `hat_wool` | draper | 484 / 160 / 22 | 0.300 x 0.140 x 0.300 |
| `belt_coil` | draper | 516 / 220 / 10 | 0.220 x 0.046 x 0.220 |
| `horseshoe` | smithy | 656 / 100 / 10 | 0.132 x 0.017 x 0.114 |
| `tongs` | smithy | 420 / 200 / 10 | 0.120 x 0.031 x 0.383 |
| `hammer` | smithy | 424 / 148 / 24 | 0.134 x 0.033 x 0.325 |
| `iron_bars` | smithy | 132 / 36 / 10 | 0.440 x 0.030 x 0.082 |
| `nail_keg` | smithy | 1672 / 552 / 12 | 0.186 x 0.166 x 0.186 |
| `hinge` | smithy | 500 / 182 / 10 | 0.300 x 0.026 x 0.037 |
| `knife` | smithy | 275 / 87 / 10 | 0.032 x 0.028 x 0.260 |
| `sickle` | smithy | 249 / 117 / 10 | 0.255 x 0.026 x 0.244 |
| `billhook` | smithy | 253 / 117 / 30 | 0.133 x 0.027 x 0.345 |
| `kettle` | smithy | 656 / 352 / 12 | 0.210 x 0.230 x 0.200 |
| `padlock` | smithy | 616 / 310 / 22 | 0.117 x 0.084 x 0.101 |
| `hand_axe` | smithy | 222 / 94 / 10 | 0.128 x 0.033 x 0.388 |
| `basket_apples_red` | produce | 1674 / 556 / 28 | 0.350 x 0.290 x 0.350 |
| `basket_apples_green` | produce | 1674 / 556 / 28 | 0.350 x 0.290 x 0.350 |
| `crate_onions` | produce | 1736 / 336 / 24 | 0.400 x 0.247 x 0.300 |
| `sack_onions` | produce | 958 / 256 / 42 | 0.295 x 0.390 x 0.196 |
| `onion_plait` | produce | 926 / 244 / 36 | 0.175 x 0.460 x 0.175 |
| `crate_cabbages` | produce | 1304 / 312 / 24 | 0.460 x 0.300 x 0.340 |
| `cabbage_heap` | produce | 1008 / 448 / 22 | 0.380 x 0.270 x 0.360 |
| `basket_roots` | produce | 1576 / 448 / 28 | 0.330 x 0.160 x 0.330 |
| `basket_veg_mixed` | produce | 1882 / 472 / 28 | 0.350 x 0.290 x 0.350 |
| `crate_pears` | produce | 1688 / 408 / 24 | 0.400 x 0.260 x 0.300 |
| `herring_board` | fish | 1244 / 108 / 24 | 0.460 x 0.075 x 0.380 |
| `trout_basket` | fish | 1290 / 270 / 22 | 0.440 x 0.170 x 0.440 |
| `pike_board` | fish | 1244 / 312 / 24 | 0.840 x 0.180 x 0.240 |
| `smoked_fish_string` | fish | 1234 / 676 / 46 | 0.340 x 0.430 x 0.090 |
| `herring_barrel` | fish | 2752 / 776 / 10 | 0.550 x 0.620 x 0.550 |
| `cheese_wheel` | dairy | 448 / 192 / 32 | 0.310 x 0.095 x 0.310 |
| `cheese_cut` | dairy | 400 / 180 / 32 | 0.310 x 0.095 x 0.310 |
| `cheese_wedge` | dairy | 96 / 48 / 16 | 0.160 x 0.095 x 0.140 |
| `cheese_cloth` | dairy | 716 / 180 / 22 | 0.155 x 0.125 x 0.155 |
| `egg_basket` | dairy | 1798 / 746 / 34 | 0.280 x 0.230 x 0.280 |
| `butter_board` | dairy | 448 / 192 / 36 | 0.340 x 0.050 x 0.220 |
| `butter_crock` | dairy | 500 / 300 / 20 | 0.180 x 0.165 x 0.240 |
| `milk_jug` | dairy | 652 / 370 / 22 | 0.190 x 0.230 x 0.150 |
| `milk_pail` | dairy | 726 / 388 / 22 | 0.245 x 0.370 x 0.240 |
| `barrel_small` | general | 1128 / 440 / 10 | 0.420 x 0.520 x 0.420 |
| `keg_lying` | general | 1028 / 444 / 22 | 0.420 x 0.373 x 0.350 |
| `crate` | general | 748 / 156 / 10 | 0.500 x 0.300 x 0.400 |
| `crates_stacked` | general | 1804 / 348 / 10 | 0.560 x 0.660 x 0.440 |
| `sack_grain` | general | 660 / 202 / 10 | 0.380 x 0.520 x 0.290 |
| `sack_tied` | general | 412 / 166 / 10 | 0.400 x 0.520 x 0.260 |
| `basket_empty` | general | 774 / 256 / 22 | 0.400 x 0.434 x 0.400 |
| `bucket_stave` | general | 866 / 406 / 10 | 0.340 x 0.360 x 0.300 |
| `rope_hemp_coil` | general | 832 / 228 / 10 | 0.380 x 0.036 x 0.350 |
| `chest_small` | general | 302 / 86 / 10 | 0.520 x 0.340 x 0.320 |
| `salt_crock` | general | 412 / 160 / 22 | 0.310 x 0.300 x 0.240 |
| `faggot_bundle` | general | 634 / 112 / 10 | 0.700 x 0.170 x 0.210 |
| `lantern` | general | 280 / 146 / 10 | 0.150 x 0.306 x 0.150 |
| `water_jug` | general | 348 / 164 / 10 | 0.240 x 0.300 x 0.200 |
