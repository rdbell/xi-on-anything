# Scene Studio

Use the Mac client's Metal renderer without running the game. Capture a
world frame for a matched comparison, or load a zone DAT to scout views.

Run these commands from the repository root with the macOS build tools
and SDL3 installed. Set `FFXI_GAME` to your FINAL FANTASY XI folder.
Use the same `FFXI_PBR_PACKS` and `FFXI_PBR_GLOBAL` for capture and
playback to check the match. Studio reads the packs on each launch.

Keep `.xiscene` files local under `build/`. They contain game data and
native structures. Open only your own caches and rebuild them when the
renderer layout changes.

## Explore a zone

```sh
python3 tools/build_posix.py studio
python3 tools/studio/zone.py --zone 235 --at=-109,-5.65,-99,3,-2.8 \
    --out build/markets.xiscene
build/scene-studio build/markets.xiscene build/markets.png --window
```

This loads static placements and textures from the DAT. The 1080p preview
uses a simple sky, an estimated sun and models at rest. Check surfaces,
animation and lighting in a client capture before judging the result.

Press P to print the eye coordinates and save the current view. Use
`--camera=x,y,z,heading,pitch` to revisit it. Y points down, heading wraps
at 256, and pitch is in degrees. For a batch, put one camera per line in a
CSV without a header. The viewer loads the DAT cache once and writes
numbered PNGs in a new folder.

```sh
printf '%s\n' '-109,-5.65,-99,3,-2.8' '-108,-10,-100,3,15' > build/views.csv
build/scene-studio build/markets.xiscene build/views --route=build/views.csv
```

## Match a client frame

Follow the [offline replay setup](../replay/README.md). Set
`FFXI_HUFFMAN` to the directory containing `compress.dat`. Use the client
build environment with Capstone installed. Only `studio-client` has the
capture hooks. Use native resolution and a new output directory.

```sh
python3 tools/build_posix.py studio-client --game "$FFXI_GAME"
python3 tools/studio/capture.py --out build/captures -- --lod near
scene=build/captures/jugner.xiscene
build/scene-studio "$scene" build/view.png --reference=build/client.png \
    --inspect=960,810 --benchmark=60
```

The local replay visits Jugner Forest, Bastok Markets and Yuhtunga Jungle.
Use `--view bastok` for one, or `--zone 235 --at=-109,-4.02,-99,3 --hour 17:06`
for a player position and heading. Put capture options before `--` and
client options such as `--dats` and `--reg-final` after it. Use
`--template DIR` to copy a prepared replay data directory. The default
capture preset is [effects.txt](effects.txt).

For the Bastok Markets study, use the same five cameras with either
preset. The [lighting preset](markets.txt) adjusts bounce light, sky
visibility, contact shading and night exposure. Set
`FFXI_PBR_PACKS` to the desired pack list before each run.

```sh
FFXI_FX_FILE="$PWD/tools/studio/markets.txt" python3 tools/studio/capture.py \
    --markets --out build/markets-study -- --lod near
```

The material cooker writes `masonry=1` on displaced masonry. Metal uses
height in the normal map's alpha channel to separate stone and mortar.
For an older pack, add that line only to the corresponding masonry
`.mat` files with height maps. The preset alone cannot supply height.

The client may draw walls and grass before the world batch. Studio saves
their depth along with the background so later draws stay behind them.
If an old capture shows a shop interior through its wall, capture it again.
Clear backgrounds need no depth data.

The cache contains meshes, textures, lights, shadow casters, the background,
additional draws and the client's processed world image. It omits the game
simulation and UI. Wind starts frozen and fog drift is off. Lighting history
can differ. Moving the camera or previewing another hour omits the captured
background and extra draws. The capture only has the original view's world
draws. Use a DAT for longer camera moves.

## Edit and inspect

```sh
build/scene-studio --export-shader build/world.metal
build/scene-studio "$scene" build/view.png --window \
    --shader=build/world.metal --watch=/path/to/materials/0123456789abcdef.mat
```

Export to a new file. The viewer recompiles shader edits and keeps the
working shader if compilation fails. Click a surface to find the texture
hash, then point `--watch` at its file in a mounted pack. The watcher
checks one material file and the shader about 30 times per second.
Scalar edits to a loaded material apply in place. Changes to flags,
leaf masks and images reload the pack and zone. Press R after adding files.

| Input | Action |
| --- | --- |
| WASD, Q / E, left Shift | Move, descend / ascend, move faster |
| Right drag, Home | Look around, reset camera |
| Left click | Print mesh and texture hashes for a world pixel |
| Tab, left drag | Compare with the client or initial DAT view, move the split |
| 0 through 3 | Lit, normals, roughness, depth |
| 4 through 7 | Shadows, bounce light, pack coverage, albedo |
| [ and ], Space | Step preview hour, toggle wind |
| F, minus and equals | Toggle modern fog, decrease or increase density |
| R, P, Esc | Reload, save the PNG, exit |

Omit `--window` for one image. Use `--debug=0..7`, `--wind=SECONDS`,
`--hour=0..24`, `--fog=N` or `--weather=ID` for scripted previews.
Weather affects mist. It does not simulate the game's sky or particles.
The output PNG is replaced on startup and each time you press P.

### Cloud lighting

New Metal client captures save the sky mesh with the cloud draws.
At the original camera, allow at least two frames for the cloud light
to reach the world. The default is 16. Set `FFXI_PBR_CLOUDS=0` for
a comparison with the same visible clouds and only dome lighting.
Older captures without the mesh retain their prior lighting.
Preview hours and weather overrides cannot generate new cloud layers.

### Inspect streetlights

Use a client capture. This example checks Bastok Markets lanterns within
50 world units of the camera. For other fixtures, click the mesh in Studio
and use its hash. Omit `--mesh` to inspect the lights alone.

```sh
python3 tools/studio/lights.py build/markets-study/market.xiscene \
    --near 50 --mesh 177eb2fdd5475587 --png build/lamps.png
```

The cyan dot marks the point light. The gold square marks the nearest
matching mesh's bounds center within range. The offset runs from light
to mesh, so a negative Y means the fixture sits above the light. The ring
shows range in the plane through the light. These projections ignore walls
and culling. A marker can appear over a wall that hides the lamp.

`--png` needs Pillow and a new output path. Use `--json` to save the report
from stdout. The default source is the per-pixel light list. Use
`--source lamps` for bounce light or `--source lights` for world instances.

## Compare a set

Install Pillow in your Python environment. Give each report a new directory.

```sh
python3 tools/studio/suite.py build/captures --out build/comparison \
    --repeat 3 --benchmark 60 --max-error 3
```

Open `build/comparison/index.html` for a slider and differences amplified
five times. The default baseline is the captured client image. For pack
comparisons use `--before "$OLD_PACKS"` or `--before ''` to disable packs
on the left. Use `--shader=FILE` to change only the right side.

`measurements.csv` reports mean absolute RGB error on a 0–255 scale,
the fraction of pixels differing by more than eight on any channel as a
percentage, and repeat error against the first Studio render. The optional
`--max-error` fails after writing the report if any mean exceeds the limit.

Wall time includes launch, loading, 16 frames by default, PNG writes,
benchmark frames and exit. Offscreen time covers only the benchmark frames
through GPU completion. GPU busy time uses Metal's command buffer timestamps.
It skips idle gaps and counts overlapping intervals once across the full run.
It includes stalls within a buffer and can vary with other GPU work.
The report shows medians across runs and leaves `gpu_ms` blank if timestamps
are missing. Use full replay for game performance and final visual checks.

## Find reusable geometry

Install NumPy and Pillow. Keep the database, packs, scenes and images in
local build folders. Use fresh output paths for each run.

```sh
work=build/tree-study
python3 tools/studio/catalog.py --game "$FFXI_GAME" --zones 1-299 \
    --jobs 8 --out "$work/catalog.db"
python3 tools/studio/impact.py --db "$work/catalog.db" --out "$work/rank.csv"
python3 tools/studio/expand.py --game "$FFXI_GAME" --db "$work/catalog.db" \
    --zones auto --out "$work/trial"
python3 tools/studio/survey.py --game "$FFXI_GAME" --db "$work/catalog.db" \
    --report "$work/trial/report.json" --out "$work/survey"
```

The catalog records missing zones and decode errors. Pass
`--reuse "$work/catalog.db"` with a new output path to reuse unchanged
DATs by SHA-256. Rebuild from scratch after decoder changes. An optional
`--inventory PATH` reads a world pack's inventory.csv for material labels.
The SQLite view `instances` joins each drawable submesh to its placement,
world bounds and texture. Several zone IDs can share the same DAT.

The ranking counts placements by mesh and texture pair. Morphs have no
stable mesh key and are excluded. Filter with `--mesh`, `--texture`,
`--zones` or `--material`. Check screen coverage before choosing an asset.

Expansion currently handles tree trunks. It selects exact pairs from the
reviewed tree recipes in other zones. It checks source bytes, placements
and seams before writing separate zone files. For a subset use
`--zones 80,185`. The trial folder contains only the new zones. For controls
that rely on existing geometry, copy those zone files into a separate
combined trial folder alongside the new files. Keep the baseline intact.

The survey ranks cameras using triangle intersections and cutouts.
It renders a route with `--draw-ids` and keeps up to two views per target
by default. The selected placement must cover the center pixel and
0.5–75% of the image. Inspect candidates.json in each zone folder for
rejected views. DAT cameras can see missing ground or water. Check final
lighting and ground contact with a client capture.

To scout one asset without a trial, replace `--report FILE` with
`--zone 230 --mesh 565f61f5db846e6a`. For a CPU-only shortlist, use
`scout.py` with the same zone, mesh, game, database and output options.
Omit `--game` for a faster estimate from bounds alone.

## Review a batch

Save profiles.json under the study folder. Use your own pack paths
relative to that file. The first profile is the baseline. Give the trial
the same material packs to isolate geometry changes.

```json
{
  "HD": {"packs": ["../materials/pack"]},
  "Trial": {"packs": ["../materials/pack"], "geometry": "trial"},
  "Unpacked": {"packs": []}
}
```

Optional profile `settings` can set CLOUDS, SKY, LAMPS, WATER, OCEAN,
DOORS, GLOBAL and NO_RT to 0 or 1. An unpacked replay retains the scene's
captured effects. Use `suite.py` to compare against a saved client image.

```sh
python3 tools/studio/study.py --profiles "$work/profiles.json" \
    --views "$work/survey/views.json" --reference Unpacked \
    --frames 32 --benchmark 256 --repeat 2 --out "$work/review"
```

To include client captures, add more JSON files after `--views`.
Scene paths are relative to each file. A client replay uses its saved
camera. Mark views that must stay identical with `"control": true`.

```json
[
  {"name": "Garden", "scene": "garden.xiscene", "zone": 80,
   "mesh": "565f61f5db846e6a", "texture": "02e70ff0c92ffa1a", "geometry": true},
  {"name": "Interior", "scene": "cave.xiscene", "control": true}
]
```

Supplying both hashes checks the source world draws in the capture.
The matching draws together must cover at least 0.5% of the frame.
This pass omits the background and later effects. The DAT survey tracks
a single placement. The study checks its scene, camera and ID image
against the survey. With `geometry` set, each candidate must contain the
requested pair. The renderer must load the expected pack and mesh counts.

Open index.html to compare views, zoom, wipe and inspect differences.
The batch reverses profile order on alternate runs. It saves individual
timings in samples.csv, medians in measurements.csv and review details
in results.json. Use `--benchmark 0` to skip timing.

Exit 0 means no alerts. Exit 1 leaves a report for review. Exit 2 means
the study could not finish. References are excluded from alerts.
Defaults flag changed controls, less than 0.1% change on a target, missing
GPU timing or increases above 0.5 ms, brightness drift above 3 levels,
clipping increases above 0.5 percentage points and repeat error above
0.05 levels. Adjust the last four limits with `--gpu`, `--brightness`,
`--clipping` and `--noise`. Inspect the art before adopting a trial.

## Cook and review a trial

Use the catalog and profiles above. The first profile supplies the baseline.
Its pack paths resolve from the original profiles file. A single baseline
entry is enough. Keep at least one material pack active for replacement
geometry. Use an output folder that does not exist.

```sh
python3 tools/studio/cook.py --game "$FFXI_GAME" \
    --db "$work/catalog.db" --profiles "$work/profiles.json" \
    --recipe props --jobs 6 --out build/prop-study
```

This command discovers candidates, bakes the trial, combines it with the
baseline geometry, scouts cameras and writes a matched gallery. It preserves
other replacements in the same zone and rejects duplicate targets. Add
`--views captures.json controls.json` to include client scenes and controls.
Use `--zones 236,240-241` for a subset. The default is automatic discovery.

- `props` covers barrels, planters and pottery. Include reference zones 230,
  235 and 239 in the catalog. A shared model name and submesh layout select
  candidates. Matching checks triangle connectivity, winding, positions and
  normals against the reference. A different texture, color or UV layout
  is allowed. Each target keeps its own material data. The cooker skips the
  whole object if any part fails to match.
- `trees` uses the exact mesh and texture checks described above.

Open `review/index.html`. See `trial/report.json` for zone counts and skipped
props. The placement count includes each multi-part prop once. The
`exact` field records whether both source hashes match the template.
The `geometry` folder contains the combined trial. No pack is installed.
Stage durations are in `seconds.json`. A review alert returns 1 and leaves
the gallery intact. Inspect repeated alerts on the same asset together.

The default is two screenshot runs with four workers. Use `--repeat 1`
for an initial look. Reduce `--jobs` on machines with less memory. The
standalone expansion and survey tools also accept `--jobs`. A survey
shares one DAT decode across every target and the scene export in a zone.

For the next edit, reuse the cameras. Point a new profile at the edited
geometry and keep the original baseline. Use the same targets with the
same source DATs. Rerun the survey if those change.

```sh
trial=build/prop-study
python3 tools/studio/study.py --profiles "$trial/profiles.json" \
    --views "$trial/survey/views.json" --jobs 6 --benchmark 0 \
    --out build/prop-review
```

Parallel image runs exclude timing samples. Benchmark selected client views
separately with one worker so overlapping renders cannot distort timings.

```sh
python3 tools/studio/study.py --profiles "$trial/profiles.json" \
    --views captures.json --benchmark 384 --repeat 4 --out build/prop-timing
```
