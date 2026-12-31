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

See the [Command Center](#command-center) for coverage, reviews and tasks.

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

### Compare Valkurm Dunes

Set `FFXI_PBR_VALKURM=1` to try the coast on Metal. It is off by default
and applies only to zone 103. It adds wind ripples and pebbles to the sand,
relief to chalk and turf, weathering to timber and moving foam over wet sand.

Use native 1920 × 1080 and an
[HD world pack](../../docs/remaster.md#build-a-world-pack). Keep global
lighting and pack order the same on both sides. The trial uses
`FFXI_PBR_GLOBAL=0` and loads materials synchronously.

```sh
export FFXI_PBR_PACKS="$PWD/build/world"
export FFXI_PBR_GLOBAL=0 FFXI_PBR_SYNC=1
export FFXI_STUDIO_VALKURM="$PWD/build/valkurm-study"
FFXI_PBR_VALKURM=0 python3 tools/studio/capture.py --valkurm \
    --out "$FFXI_STUDIO_VALKURM" -- --lod near
for view in gate wreck ridge shallows hull stockade; do
    base="$FFXI_STUDIO_VALKURM/$view"
    FFXI_PBR_VALKURM=0 build/scene-studio "$base.xiscene" \
        "$base-off.png" --frames=32
    FFXI_PBR_VALKURM=1 build/scene-studio "$base.xiscene" \
        "$base-on.png" --frames=32
done
python3 tests/gfx/studio_valkurm_test.py
```

The Pillow tests check noon highlights, sand and cliff detail, timber color,
sky and surf motion. Set `FFXI_STUDIO_CAPE` to a Cape Teriggan beach
`.xiscene` to check the same sand texture outside Valkurm.

In the shallows view, step from `--wind=1` to `--wind=1.5`. The foam
should move while dry sand stays still. Studio freezes the original wave
layers. Check their motion together with the foam in the offline client.

### Compare the palm grove

Build the optional pack from your game with NumPy and Pillow. Keep the
same world packs and Metal settings as the coast trial above. The grove
uses the zone 103 mesh slot. Check for another pack with a zone 103
manifest before mounting it.

```sh
export FFXI_STUDIO_GROVE_PACK="$PWD/build/grove"
export FFXI_STUDIO_PALMS="$PWD/build/palm-study"
python3 tools/pbr/valkurm.py --game "$FFXI_GAME" --out "$FFXI_STUDIO_GROVE_PACK"
export FFXI_PBR_VALKURM=1
python3 tools/studio/capture.py --palms --out "$FFXI_STUDIO_PALMS" -- --lod near
base="$FFXI_STUDIO_PALMS/grove"
build/scene-studio "$base.xiscene" "$base-coast.png" --frames=32
FFXI_PBR_PACKS="$FFXI_PBR_PACKS:$FFXI_STUDIO_GROVE_PACK" \
    build/scene-studio "$base.xiscene" "$base-grove.png" --frames=32
python3 tests/gfx/studio_valkurm_test.py
```

The game draws moving plants before the terrain. The palm preset enables
`FFXI_STUDIO_PLANTS=1` to save those draws separately. Use the same flag
for custom views. Older scenes include these plants in the backdrop.
Studio holds the captured pose. Check wind in the offline client.

The grove adds a lower tier of fronds, replaces bark, mangroves and two
flower sheets, and plants low rosettes. It keeps the original tree
positions, wind and collision. To play the coast alone, remove the grove
folder from `FFXI_PBR_PACKS`.

### Compare the surf and landmarks

Use the same captures and world packs as the grove trial. Keep the grove
and detail packs in separate folders. Mount only one at a time.

```sh
export FFXI_PBR_VALKURM=1 FFXI_PBR_WATER=1 FFXI_PBR_OCEAN=1
export FFXI_PBR_SKY=1 FFXI_PBR_CLOUDS=1
detail="$PWD/build/valkurm-detail"
python3 tools/pbr/valkurm.py --game "$FFXI_GAME" --out "$detail" --detail
for view in shallows wreck hull stockade gate; do
    base="$FFXI_STUDIO_VALKURM/$view"
    FFXI_PBR_PACKS="$FFXI_PBR_PACKS:$detail" \
        build/scene-studio "$base.xiscene" "$base-detail.png" --frames=32
done
FFXI_STUDIO_DETAIL_PACK="$detail" python3 tests/gfx/studio_valkurm_test.py
```

The sea uses the game's tide strip, depth and sky in clear and cloudy
weather. Use a full scene with water effects enabled. Set
`FFXI_PBR_OCEAN=0` to compare the shoreline alone. The detail pack adds
foam around obstacles, beach debris, cliff ledges and fittings on the
wreck and stockade.

The pack also adds roots, young palms and fallen fronds. The light maps
use the palms at rest. The shadows follow the light while the visible
fronds use the game's wind. Walk under the grove and past the wreck in
the offline client to check these details in motion.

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

## Screen a prototype

Use a frozen local baseline for the first look. Its JSON records the
absolute viewer path in `viewer`, its SHA-256 in `binary` and the full
environment in `flags`, including `FFXI_PBR_PACKS` and `FFXI_PBR_GEOMETRY`.
Alongside it, keep `reference/manifest.json` keyed by view name. Each row
has a zone number, absolute scene `path`, scene SHA-256 `digest` and
the SHA-256 `png` of the corresponding `NAME.png` in that folder.
Freeze the references at 32 frames with the same camera and build.
Save the SHA-256 of the baseline JSON alone in `reference/baseline.sha256`.
If present, the tool checks it before rendering. Use `--reference DIR` to
choose a separate set of matched captures. Keep earlier captures intact.

```sh
python3 tools/studio/prototype.py --against build/base/accepted.json \
    --out build/first-look --pack build/trial/pack grove street roots
```

Choose three distinct views. Use `--viewer` for a private build,
`--switch NAME=VALUE` for a feature, or `--geometry` for a complete
replacement folder. Each `--pack` goes before the frozen packs. The tool
checks input hashes and mount counts, copies the reference and renders
each trial once. Inspect the three HD.png and Trial.png pairs at play
distance. Keep prototype.json with the change. Reserve repeated benchmarks,
motion and the full comparison below for shortlisted work.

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

## Check motion along a route

Use a client capture to generate a short pan, strafe or wind test.
Each path has nine steps and two stationary repeats. The viewer loads the
scene once per side and settles each captured pose independently.
Motion reviews default to 32 frames per pose.

```sh
python3 tools/studio/motion_review.py build/quay.xiscene \
    --path strafe --frames 32 --add-pack build/leaves/pack \
    --region leaves=1240,48,1840,348 --region trunk=1560,400,1710,635 \
    --check depth --check albedo --out build/leaf-review
```

`--add-pack` checks the trial against the current packs and prepends it
on the candidate side. Keep the baseline environment active. Use
`--path pan` for quarter-pixel steps or `--path strafe` for 15 mm steps.
Moving the camera keeps the captured sun but omits the sky and extra
draws. Use `--path wind` to keep the captured camera and step wind time
by 1/30 second.

For a custom route, supply two or more nearby poses in a headerless CSV.
Use five camera values per line or one wind time in seconds (0 to 3600).
The viewer accepts these as `--route=FILE` and `--wind-route=FILE`.
Manual routes also work on DAT previews. Their lighting history carries
between poses, so check stationary drift even when two runs match.

```sh
python3 tools/studio/motion_review.py build/markets.xiscene \
    --route build/strafe.csv --frames 32 --viewer build/scene-studio \
    --profiles build/profiles.json --out build/strafe-review
```

For explicit settings, supply two [study profiles](#review-a-batch),
baseline first. Use `--candidate-viewer PATH` to compare binaries.
It also works alone with the inherited environment. Pass the same binary
twice with `--control` to require identical RGB at every pose.
`--check depth` compares the compressed depth view (mode 3).
`--check albedo` compares unlit color (mode 7). A control or requested
diagnostic mismatch returns 1 after writing the report.

Open the output's index.html to scrub the comparisons. The first map
shows differences at the same pose. The second compares the signed RGB
changes since the previous pose. Both maps amplify differences fivefold.
The final pose repeats to show drift with a stationary camera. Moving
edges and changed silhouettes can also produce strong signals. Confirm
suspected shimmer or popping in a client replay.

Define crops with `--region name=left,top,right,bottom`. Right and bottom
are exclusive. The report flags lower local contrast and more brightness
reversals across three moving poses. Both steps must change by at least
eight luma levels in opposite directions. Holds are checked separately.
Review the crops and controls before accepting a change.

### Preserve foliage silhouettes on Metal

For single-level world textures, put `source_cutout=1` in the exact
mesh material. For example, pair
`materials/b3cf3f96c896b575-b5d0b74534d48983.mat` with
`materials/b3cf3f96c896b575-b5d0b74534d48983_normal.dds` in one pack.
Keep the default alpha settings. Only `normal_scale` is optional.
Use exactly one map, including any inherited slots.

- Albedo must match the original dimensions and have one level.
  The shader reads the original alpha. Omit the albedo check for this case.
- Normals fade back to the original surface at distance.
- An ORM map shades ambient light using its red channel.

All three reuse the original sampler. Check depth in motion for every
trial. Keep sampler changes with one renderer owner and assign individual
materials as pack work.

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

## Command Center

Read [the art direction](../../REMASTER.md) before making visual changes.
The Command Center uses Python's standard library. Open the local HTML
file in a browser. No server, login or running game is required.

Build a [Studio catalog](#find-reusable-geometry) first. Include a world
inventory for texture decisions. From the repository root, run

```sh
cc_tool=tools/studio/command.py
python3 "$cc_tool" sync --catalog build/atlas/catalog.db
open .remaster/index.html
```

Optionally pass `--names /path/to/zones.lua` to sync for English Windower
zone labels. It reads text without executing Lua. Missing labels use IDs.
Area families are editorial groups. Some special areas fall under Other.

Sync reads the catalog and available local studies, including the
curated history in [history.json](history.json). It preserves assignments
and decisions. Run it again after replacing the catalog. Use
`python3 "$cc_tool" status` to refresh the page and check expired leases.
Refresh the browser after a command or study finishes.

- **World** counts distinct texture hashes per zone classified as automatic
  or reviewed. Missing inventory leaves coverage unknown. Catalog counts
  include aliases. No metric estimates a percentage of finished art.
- **Recipes** shows generated bindings and their matching placements.
  Filter by recipe for the worldwide reach of those exact pairs. A single
  object can contribute several pairs. Model names are representative.
  Shape checks, confidence and visual acceptance are separate. Older
  reports have no source version or numeric confidence.
- **Gallery** pairs candidates with the baseline. Reference-only profiles
  are excluded. The comparison count includes repeated studies and rejected
  treatments. World checks exclude rejected work.
- **Performance** separates simplified DAT views, captured Studio scenes
  and full client runs. Rebuild Studio for Metal memory readings. This
  measures allocation after timing, in decimal MB. It excludes CPU memory
  and does not measure peak usage.
- **Inbox** groups repeated Studio alerts by zone, target and symptom.
  Rejected work stays in history. A new observation reopens a closed group.

### Coordinate work

Use one local database per team. In other checkouts set
`XIOA_REMASTER_HOME` to the same absolute directory on this machine.
Keep directory and file scopes relative to the repository root.
Separate multiple scopes with commas. Use a shared name for an exclusive
resource such as the benchmark GPU. Claims protect declared scopes in the
queue. They cannot prevent unrelated shell commands from writing files.

```sh
python3 "$cc_tool" add fog "Check bright horizons" --priority 70 \
    --scope runtime/portable/gfx/gfx_msl.c \
    --criteria "Compare noon and dusk with an unchanged night control"
python3 "$cc_tool" claim artist fog --minutes 30
python3 "$cc_tool" renew artist fog
python3 "$cc_tool" submit artist fog "See build/fog-check/index.html"
python3 "$cc_tool" claim reviewer fog --review
python3 "$cc_tool" approve reviewer fog "Night matched and the arch stayed clear"
```

Omit the key on claim for the highest priority eligible task. Add
`--needs KEY` to wait on an existing task. Use distinct worker names.
A claim lasts 30 minutes by default. Use `release OWNER KEY` to give it
back or `return REVIEWER KEY "reason"` to request changes. Submitted work
reserves its scope until reviewed. Its author cannot claim the review.
Check expired owners before resuming interrupted work.

### Dispatch a batch

Keep a local plan such as `build/plan.json`. Use a fresh batch ID and
an existing folder of matched reference views. Write each task as a goal
with acceptance criteria. Give long jobs higher priority.

```json
{
  "id": "grove",
  "reference": "build/reference",
  "brief": "Use matched cameras. Keep the warm sunset.",
  "jobs": [
    {"id": "sun", "role": "implementation", "stage": "prototype",
     "priority": 90,
     "task": "Reduce terrace leaks. Preserve the warm street sunset.",
     "constants": ["world"], "patch": "change.patch"},
    {"id": "moss", "role": "implementation", "stage": "candidate",
     "task": "Preserve moss strands through a pan without shimmer.",
     "constants": ["world"], "scope": "metal/world/site/canopy_surface",
     "patch": "change.patch"},
    {"id": "forest", "role": "review",
     "task": "Mark existing flicker and identify unaffected control views."}
  ]
}
```

```sh
python3 "$cc_tool" dispatch build/plan.json --preview
python3 "$cc_tool" dispatch build/plan.json --limit 3 > build/wave-1.json
```

Preview shows the proposed scopes and blockers without claiming jobs.
Dispatch reserves up to the requested number of new jobs in one transaction.
Pass each JSON packet in order to T3's `delegate_task`. The CLI launches
no workers. Keep the packet file until every worker has acknowledged it.

For isolated workers on the same Mac, run `python3 tools/lint.py --setup`
once in the coordinator checkout. Use a Python environment with NumPy
and Pillow. Add `--prepare` to the preview and every dispatch of that plan.
It checks the pinned tools before reserving jobs and records the Python
executable. Keep that environment available until the batch finishes.

Implementation briefs include one setup command to run at the root of
the clean checkout. It checks HEAD and the patch digest, stages the
baseline once and copies lint launchers and checkpatch files into the
worker's private build directory. Use the normal build command for SDL.
Leave the baseline staged and save only the worker's changes.
On POSIX, set `XI_BUILD_JOBS=2` to cap a worker at two concurrent
compiler processes. The default uses the CPU count. For a frozen older
checkout, check that its build driver supports this option first.
Load settings before making scratch directories. Use project-specific
names in environment scripts. Keep scratch under the job output and
leave shared inputs and previous outputs intact.

Reviewers go first. They inspect references immediately and define
rejection criteria. Their baseline work is separate from approval.
Implementation packets request isolated worktrees. Review, research and
test packets use the shared checkout and write only in their output folders.
Each packet includes a single-use `start` command that returns the brief
and records the actual start. Refresh with `status` to see starts in Activity.

- The first dispatch pins HEAD and the optional top-level baseline `patch`.
  Supply baseline `packs` in mount order and `geometry` as a directory.
  Keep these inputs stable. Paths are relative to the main repository.
- Each job writes under `build/BATCH/JOB`. Declare its `patch`, `pack` and
  `geometry` relative to that folder. Include only the outputs it produces.
- Use `stage` to request a `prototype`, `candidate` or `integration` check.
  The prototype brief defers motion. Prepared pack jobs without a stage
  keep the depth and motion check. See the
  [sprint guide](../../REMASTER_SPRINT.md) for the approval steps.
- Each entry in `constants` reserves a free Metal function constant in
  `world` or `chars`. Repeat a name for more slots. Use matching `scope`
  names for exclusive call sites, textures, samplers and buffers. For
  example, use `metal/world/fragment/texture/13` in both competing jobs.
- Set `needs` to an earlier job ID for work that requires its approval.
  Reviewers need independent work with no dependencies or shared scopes.
  Repeat dispatch with the same plan for newly eligible jobs.
- Dispatch leases default to 60 minutes. Use `--minutes` to adjust them.
  The full task ID, such as `grove.sun`, is also its worker name.
  Release an unlaunched packet before replacing it. Check that expired
  workers have stopped before using `--retry-expired`.

### Check a shortlist

```sh
python3 "$cc_tool" integrate grove sun moss
```

List jobs in merge order. The check applies each patch alone and then
together in temporary Git indexes. It checks literal world and character
function constants and host setters in `gfx_metal.m`. It reports patch
hashes on success and stops at the first conflict.

For material packs it checks file priority, exact and default bindings
and conflicting trial bytes. A pack can supply water alone. Studio checks
the zone number, strip table, vertices and priority of each water file.
When a job produces several packs, list them in mount order in the job
definition as `"pack": ["river", "basin"]`. A single path still works.
For geometry use Studio's Python environment
with NumPy and Pillow. Supply complete zone sets. The check combines
changes against the baseline and validates vertices and pack readback.

The check leaves the checkout and review decisions alone. Build the
selected changes, run matched controls and serialized benchmarks, then
request independent visual review.

### Register evidence

After initialization, [study.py](study.py) and [cook.py](cook.py) add
finished studies under this checkout's build directory, including runs
with alerts. Use a new directory for each run. Without an experiment key
the output directory identifies the study. To group several runs, first
record the experiment and set its key for those commands.

```sh
python3 "$cc_tool" record morning "Morning haze" --field lighting \
    --hypothesis "The far arch stays visible" --method "Adjust fog falloff"
export XIOA_REMASTER_EXPERIMENT=morning
# Run the study commands here.
unset XIOA_REMASTER_EXPERIMENT
python3 "$cc_tool" decide reviewer morning review "Check the night control"
```

Other fields are textures, vegetation and geometry. Repeat `--field` for
multiple disciplines. Decisions can be review, accepted, implemented or
rejected. Use `resolve REVIEWER ID "reason"` for an inbox item. These
commands record decisions only. They never install a pack.

Use `import FOLDER [--experiment KEY]` for a completed Studio study outside
the automatic workflow. Use `recipes PATH` for a standalone geometry
report. A cook imports its adjacent trial report automatically. New
expansion reports fingerprint the generator and shared geometry sources.
Changes mark related reports for regeneration on the next refresh.
Shared source edits can flag several recipes. Rebuild the catalog for
changed zone data. Legacy reports need a new bake to establish a version.

### Keep local history

The ignored directory `.remaster/` holds progress.db and the generated
page and asset index. The database survives build cleanup. Images and
reports are linked by local path. Keep a separate copy of those folders
if you need the evidence after cleanup.

```sh
python3 "$cc_tool" backup .remaster/checkpoint.db
```

Choose a new name each time. To restore, copy a backup as progress.db in
a fresh directory and run `python3 "$cc_tool" --home DIRECTORY status`.
This recreates the dashboard from the saved database.
