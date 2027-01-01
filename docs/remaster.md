# Remaster plan

This document sets out the plan to modernize Final Fantasy XI visuals in
`xi-on-anything` without breaking the original art direction or forcing an
all-or-nothing rewrite.

## Three stacked layers

Instead of choosing one fixed visual tier, we build three layers on top of a
single renderer and override pack format:

1. **Layer 1 — Global PBR engine and shaders (all 200+ zones):** Linear HDR
   lighting, physical sky and bounce light, cascaded shadows, GTAO, hardware
   ray-traced water reflections, wet waterlines, and hash-keyed PBR material
   overrides with world-space anti-tiling. Gives every zone a cohesive modern
   baseline with zero per-zone modeling.
2. **Layer 2 — Shared hero and foliage overrides:** Replace reused skeletal
   models (player races, common armor, NPCs, monsters) and shared 3D trees and
   landmarks with `.glb` meshes keyed to FFXI model IDs. Reuse lifts most of
   the game at once.
3. **Layer 3 — 1:1 zone mesh rebuilds:** Export a zone's exact `.DAT` submeshes
   to `.glb` with original transforms and collision bounds, rebuild high-poly
   1:1 geometry (beveled stonework, sculpted walls, detailed architecture), and
   load them through the same override loader. Flagship zones can climb to
   modern remake fidelity incrementally, and community packs plug into the same
   format.

## Why this order

The Layer 1 engine carries straight into Layers 2 and 3. High-poly meshes need
the same linear PBR lighting, streaming, water, and multi-backend support.

By contrast, UV-locked 2002 texture reskins get replaced when a zone's geometry
is rebuilt with clean modern UVs. We therefore invest engineering time in the
Layer 1 renderer and pack loader, keep the global Layer 1 texture pass
automated, and put manual modeling effort into shared hero rigs (Layer 2) and
1:1 zone rebuilds (Layer 3).

## Unified override pack format

One pack directory layout serves all three layers so packs can mix textures,
shared models, and full zone rebuilds cleanly:

```text
<pack>/
  pack.json                  # Pack metadata, version, and priority
  materials/
    <tex_hash>.mat           # Material flags (roughness, metal, pom, antitile, wet, water)
    <tex_hash>_albedo.dds    # BC7 sRGB (PNG allowed during authoring)
    <tex_hash>_normal.dds    # BC5 tangent-space normal + height
    <tex_hash>_orm.dds       # BC7 occlusion / roughness / metallic
  zones/
    <zone_id>/
      zone.json              # Optional water heights, lighting tweaks, and hide bounds
      *.glb                  # 1:1 static zone mesh overrides in world space
  models/
    models.json              # Map mesh or texture hashes to GLB files
    <model_id>.glb           # Skinned character, gear, NPC, or shared prop overrides
```

Packs layer in priority order. Any asset not overridden falls back cleanly to
the game's original data.

## Try a pack on Metal

Set `FFXI_PBR_PACKS` to a pack folder before starting the client. Separate
multiple folders with `:`. Metal reads the same materials, skinned models,
props and zone meshes as Vulkan. The game install stays intact.

To make a local pack for Bastok Markets and North Gustaberg on macOS, run
these commands from the project root after building the client.

```sh
game="$HOME/Games/Installs/horizonxi/HorizonXI/SquareEnix/FINAL FANTASY XI"
python3 tools/pbr_cook.py --game "$game" --zones 235,106 --out build/local-pack
export FFXI_PBR_PACKS="$PWD/build/local-pack"
```

Start the client from the same shell. Packs select per-pixel lighting
unless a scene setting overrides it. Use `scene = 2` in the effects file.
The sky uses modern fog. Metal can reflect the scene and sky on water.
Hardware ray-traced water reflections remain Vulkan-only.

### Build a world pack

Use Python 3.9 or later with Pillow 11.3 or later and a C11 compiler.
From the repository root, run the following with your game folder.

```sh
python3 tools/pbr_world.py --game "$game" --out build/world
```

The command reads zone IDs 1 through 299 from the local installation.
It leaves the game files alone. Use a new output folder for each run.
Allow space for the output, temporary source pixels and a material cache
of about the same size as the maps. Keep the generated art local.

- Use `--zones 230,234-239,241` for a smaller build or `--scan-only`
  to inspect the source sheets first. Omitted zones can share hashes
  with your selection. The renderer applies each hash wherever it occurs.
- Use `--jobs 4` to set the native worker count. A large wall can use
  about 1 GiB per worker. The default is four workers.
- The cache lives in `.pbr-cache` beside the output. Set `--cache DIR`
  to share it across builds. A restart rechecks all four files for
  each completed material. Changed inputs get new entries.
- To try the pack, set `FFXI_PBR_PACKS="$PWD/build/world"` in the client
  environment. Add a baseline pack after it, separated by `:` on macOS.
  Remove the world path to turn it off. A scan or build with no accepted
  materials produces reports only.

The default pass uses the original colors. Automatic selections get 4×
detail with no inferred wood grain or mortar direction. Reviewed city
finishes use up to 8×. Both use compact maps. The native cooker keeps the
game's masks. Conflicting labels, special effects, likely signs and
unreviewed cutouts stay on the underlying pack or original textures.

Use `--foliage-only` to build a separate overlay from the reviewed plant
sheets. The full build also includes these sheets. To try the overlay
with an existing world pack on macOS, use the following paths.

```sh
python3 tools/pbr_world.py --game "$game" --foliage-only --out build/leaves
export FFXI_PBR_PACKS="$PWD/build/leaves:$PWD/build/world"
```

The foliage finish keeps the original geometry and alpha mask. It extends
leaf colors into the transparent border and weights smaller mip levels by
alpha. The palette check uses visible pixels only. Metal uses the
`foliage=1` material flag to let sunlight through backlit leaves in the
scene renderer. For close views, Metal smooths the cutout using nearby
pixels in the original mask. This also works on moving grass and reeds.
The filter fades out as the plant recedes. Shadows use the original mask.

On green parts of plant cutouts, Metal varies the lighting with the wind
and lets more light through thin leaves. The shading uses the original
silhouette. Reeds and ground cover have their own lighting.

For nearby trees, put the optional Metal canopy pack ahead of the
foliage pack. It uses images from the other packs or the game. Its 35
texture hashes cover 29 foliage sheets and 15 bark sheets. Nine have
both on the same image.

```sh
export FFXI_PBR_PACKS="$PWD/tools/pbr/canopy:$PWD/build/leaves:$PWD/build/world"
```

With `scene=2`, Metal curves selected cutouts and adds stems, leaves and
hanging moss. The roots move with the surface in the wind. Extra growth
shrinks between 6 and 12 world units. The surface returns to its original
shape between 10 and 18 units. Broad leaves get veins and folds. Remove
the canopy pack from the list to turn these effects off.

The first two sun shadow maps include the new shapes at rest. Distant
shadows use the original mesh. For indirect light, Metal estimates how
much of each triangle the leaves cover when the zone loads. Triangles
that cross the edge of the selected region keep their full area. Keep
the settings in a separate pack so they are available while images load.

To cover another plant, copy its material settings into the pack. Keep
`foliage=1` and `keep_alpha=1`. Add one line with the style and the left,
top, right and bottom edges of the plant region in texture coordinates.
For example, `canopy=moss 0 0 .5 .25` selects the top left patch of
Jugner's mixed sheet. Use `sprig` for leafy branches or `frond` for a
pair of upright leaves side by side. Check other zones that reuse the
same texture before extending the pack.

For trunks, use the same coordinates with `bark=rough`, `bark=pale` or
`bark=palm`. For example, `bark=rough .5 0 .75 .75` selects the trunk on
Jugner's sheet. The grain follows the surface across texture seams.
The effect fades with distance. A log or fence that uses the same part
of the sheet gets the same finish.

### City trees and lawns

Metal can round the lower trunks in Southern San d'Oria, Windurst Waters
and Windurst Walls. The new curves end at the first fork. Bark and leaf
materials match both the mesh and the texture so they can share a sheet.
Clipped hedges and berry bushes keep their original outlines.

Use NumPy and Pillow. Set `GAME` to the local game folder and `WORLD` to
the HD pack with the two 4096 × 4096 Windurst terrain maps and the
512 × 1024 San d'Oria lawn. Start in a fresh output folder.

```sh
out="$PWD/build/city-plants"
for zone in 230 238 239; do
    python3 tools/pbr/geometry.py --game "$GAME" --zone "$zone" --out "$out/geo"
done
python3 tools/pbr/bark.py --game "$GAME" --out "$out/bark"
python3 tools/pbr/leaf_detail.py --game "$GAME" --out "$out/leaves"
python3 tools/pbr/lawn.py --base "$WORLD" --out "$out/lawns"
python3 tools/pbr/city_grass.py --game "$GAME" --out "$out/grass"
export FFXI_PBR_GEOMETRY="$out/geo"
export FFXI_PBR_PACKS="$out/grass:$out/lawns:$out/leaves:$out/bark:$FFXI_PBR_PACKS"
```

The geometry command includes other reviewed meshes in those zones.
Add `--recipe trees` to isolate the trunks. Keep any other zone files in
the active geometry folder. For guided bark and leaf restoration, install
PyTorch and pass `--weights /path/to/realesr-general-wdn-x4v3.pth` to
both material generators.

The lawn textures also affect zones that reuse those sheets. The short
blades only appear on mapped slopes in the two Windurst zones. Remove
`$out/grass` from the pack list to keep the texture detail alone.

### Windurst reeds

To smooth the outlines of Windurst's moving reeds, trace the stems and
roots from the local texture. This requires NumPy and Pillow.

```sh
python3 tools/pbr/reeds.py --game "$game" --out build/windurst-reeds
```

Pass `--textures build/windurst-reeds` to the client. This replaces the
shared texture wherever the game uses it. The original geometry and
animation stay in place. Capture a new scene to see the change in Studio.

To connect the submerged stems to the bed on Metal, add the optional
terrain pack. It works with the original texture or the traced one.

```sh
python3 tools/pbr/reed_beds.py --game "$game" --out build/reed-beds
export FFXI_PBR_PACKS="$PWD/build/reed-beds:$FFXI_PBR_PACKS"
```

The generator samples the terrain below each panel. It covers 22
placements in Windurst Waters and 25 in Windurst Walls. Tilted bases
and gaps in the available terrain keep their original shapes. Remove
the pack to restore the original geometry.

### Pashhow Marshlands reeds

To try the Metal reed prototype in Pashhow Marshlands, add `reeds=1` to
`build/leaves/materials/dce80614f6f701a9.mat` after building the overlay.
Keep `foliage=1` and `keep_alpha=1`. Remove the line to restore the cards.

Metal follows the moving tips of the original cards. Two sets of guides
trace the stalks on the reed sheet. The blades and seed heads share meshes
across placements. Detail drops at 11 world units. Beyond 32 units the
game draws the original cards. The lily pads use the same texture but
different geometry and keep their original shape.

For shallow water and damp banks in Pashhow, use Pillow and a fresh
output folder. Keep the zone pack first in the pack list.

```sh
python3 tools/pbr/marsh.py --game "$game" --out build/pools
export FFXI_PBR_PACKS="$PWD/build/pools:$PWD/build/leaves:$PWD/build/world"
```

Metal reads `marsh_y` from the zone manifest and `marsh.png` beside it.
The mask covers the XZ plane at two pixels per world unit, centered on
the origin. Red ranges from dry ground to open water. The tool estimates
depth from pool width because the original bed is flat. Reflections
use the visible scene and fall back to a sky tint outside the frame.
Remove the pools path to turn the effect off. Only one pack supplies a
given zone manifest, so another zone 109 override needs a combined pack.

Add `--grass` to the marsh command for grassy banks. Metal draws clumps
on gentle slopes, with fewer blades in the distance. The blades curve
in the wind and fade out by 33 world units. Steep faces keep exposed
soil. Each clump samples the light and color around its roots and casts
a soft shadow. Blending the edges of thin blades reduces shimmer.
The water can reflect blades visible on screen.

The `marsh_grass` list in the manifest selects the terrain textures
that receive fine soil detail. Green and blue in the mask store height
above the flat bed in millimeters, high byte first. Alpha controls where
grass grows. The red water channel stays the same. Omit `--grass` to
build the water-only pack.

### Ground cover in other zones

Build one Metal pack for La Theine Plateau, Jugner Forest, Pashhow
Marshlands and Yuhtunga Jungle. Only Pashhow gets water.

```sh
python3 tools/pbr/marsh.py --game "$game" --out build/terrain \
    --zones 102 104 109 123 --grass
export FFXI_PBR_PACKS="$PWD/build/terrain:$PWD/build/leaves:$PWD/build/world"
```

To try another dry zone, copy `tools/pbr/terrain.csv`, add a row and pass
the file with `--profiles`. List the zone ID, a height origin and the
ground texture names separated by spaces. Check that the textures are
used for grassland. The renderer accepts up to eight texture hashes.

Y increases downward. Set `terrain_y` below the lowest intended ground.
The mask keeps the highest eligible surface at each point within 65.535
world units above that origin. It skips steep slopes and leaves a gap
at the edges. This works best on open ground with a single surface.

Use `tools/replay/remaster.txt` for repeatable visits to all four zones.
Skip the warmup when measuring. Bastok Markets checks that city surfaces
stay unchanged.

On macOS, use [Scene Studio](../tools/studio/README.md) to edit materials
and shaders in a captured view, compare it with the same client frame,
or explore a zone directly from its DAT.

For reconstructed color, add `--weights /path/realesr-general-wdn-x4v3.pth`
with a trusted local Real-ESRGAN general x4v3 checkpoint, NumPy and PyTorch
2.6 or later. Use `--device mps` on Apple silicon or `--device cuda` on
a supported GPU. CPU is the default. The pass corrects broad color changes
against the original and protects marked regions. Fine detail is inferred.
The command downloads nothing. Finished hash-named PNGs in `--art-dir DIR`
take precedence over reconstruction. Use the original city guides to
reproduce the exact blends from those studies.

#### Review the build

Open `index.html` to filter by zone, finish, name, decision or hash.
Use `--no-gallery` to skip the previews. `inventory.csv` records each hash
once. `zones.csv` counts references in archives, which may differ from
what the player sees. `review.csv` lists held and flagged textures.

`checks.csv` records the largest mean channel shift, alpha error and
increase in border differences at source resolution. Maps with color
shift above 2, alpha error above 3 or a repeating border increase above
4 levels out of 255 stay out of the pack. Structural errors in a DDS
or mip chain stop publication. Passing these checks does not establish
that a finish looks right in the game.

Use `--recipes local.csv` to override rows from `tools/pbr/finishes.csv`.
Keep the header. Set `finish` to `hold` to exclude a hash, `surface` for
the automatic finish or a finish listed below. Use `source` in `color`
to bypass all guides. With `guide`, the optional `protect` field gives
inclusive left, top, right and bottom pixel coordinates separated by
spaces. It applies during reconstruction. Supply any custom PNG with
the markings already protected.

For existing matched replay captures, add `--compare BEFORE AFTER`.
Each folder needs PNGs and a `brief.csv` with columns `view,path,cam,hour,spread`.
Use a PNG filename in `path`. Put the nine frame trace values for player,
eye and aim in `cam` as a JSON array. Use the game hour and the largest
camera component change during the sample. The comparison rejects missing
pairs, differing resolutions, movement or camera mismatch above 0.01,
and times differing by more than 0.035 game hours. Open `replay/index.html`
to compare. Record both runs with the same route and settings. This
option checks the supplied captures and does not launch a client.

To check a tree from several angles, set `FFXI_GAME` and `FFXI_HUFFMAN`
as in the [replay guide](../tools/replay/README.md). Install Pillow and
use the same Metal client settings for both runs. This example steps
sideways through Jugner Forest in first person.

```sh
sweep=tools/pbr/world_motion.py
packs="$PWD/build/leaves:$PWD/build/world"
FFXI_PBR_PACKS="$packs" python3 "$sweep" capture --out build/grove-before
FFXI_PBR_PACKS="$PWD/tools/pbr/canopy:$packs" \
    python3 "$sweep" capture --out build/grove-after
python3 "$sweep" compare build/grove-before build/grove-after --out build/grove
```

Open `build/grove/sweep.html` to step through the matched frames.
These are settled views. Wind and lighting can change between shots.
Use `--zone`, `--at=x,y,z,heading` and `--hour` to check another tree.
Pass client options after `--` on both capture commands.

For mesh inspection, standalone exports from `tools/pbr/pbr_zone_export.py`
include the rest pose of type 2 morphing meshes. Exports with `--manifest`
omit those meshes so the game keeps drawing their animations.

### Masonry and shopfronts

Use `--dry-run --report tiles.tsv` to find a texture's 16-digit hash.
Pass one selection per texture. The cooker uses the original UVs and
builds mipmaps up to 8× the source size, limited to 4096 pixels per side.

- Use `--light-mortar HASH` for pale joints and `--dark-mortar HASH` for
  dark joints. The stone faces stay flat. Repeating tiles get parallax.
  Displacement stays off on masked walls and sheets of separate panels.
- Use `--detail KIND HASH` for `wood`, `stone`, `tile`, `metal`, `cloth`
  or `trim`. Wood grain follows the planks. Cloth gets a woven surface.
  These materials use normal maps without parallax.
- Use `--detail foliage HASH` for a reviewed plant cutout. It gets 4×
  color detail with no parallax.

These finishes skip characters and soft transparency. Only foliage accepts
cutouts that need color filled in behind the mask. An unmatched selection
returns an error.
Use a separate pack to override the baseline. Add `--force` to rebuild
cached materials after changing a selection or its art.

This example selects 22 textures in Bastok Markets. Run it after the
local pack example above.

```sh
build/pbr_cook --game "$game" --zones 235 --out build/masonry \
    --name masonry --priority 40 --jobs 2 \
    --light-mortar 1480bf01110a7df4 --light-mortar 6a9192ac9262bb3b \
    --light-mortar 0a44af77f4f9b280 --light-mortar 09ca6508d7149ec2 \
    --light-mortar a78de73ab26b3b36 --light-mortar 98cea77de4028088 \
    --dark-mortar 0fbd1905e91f1e1d --dark-mortar 67fc63cf4e3deb46 \
    --detail wood 5612080f4f8732d7 --detail wood 3b437b1f777bdcbe \
    --detail wood 8869f3dd365a4d6f --detail tile 93af929fd59867fc \
    --detail trim bed05762455b12cc --detail trim 8e29d869093cf0f9 \
    --detail stone 62c982ec77f8353d --detail stone 2ef7100bc5d9f0d3 \
    --detail stone 047c940b4b39b61a --detail stone de0c0ce220cca431 \
    --detail cloth 3d5299d4d08c8c71 --detail cloth a2b96c26528da9c2 \
    --detail metal c13d751f30dcfbb5 --detail metal f9e6671bbba467d1
export FFXI_PBR_PACKS="$PWD/build/masonry:$PWD/build/local-pack"
```

To supply your own color maps, add `--art-dir DIR`. Name each PNG after
its lowercase hash, for example `5612080f4f8732d7.png`. Keep it aligned
to the original texture. Both dimensions must use the same integer
scale from 1× to 8×, with a maximum of 4096 pixels per side. Missing
files use the game art. The game supplies the alpha mask in either case.

Use `--compact` to save texture memory. It keeps color and parallax
maps at full size. It halves the dimensions of other normal maps and
quarters those of the occlusion, roughness and metalness maps.
Cobblestone materials keep all maps at full size.

### Stone reconstruction

Pass `--reconstruct-stone` to `tools/pbr_world.py` or to a
`tools/pbr_cook.py` selection. It applies to opaque `--light-mortar`,
`--dark-mortar` and `--detail stone` textures. With the single pack
cooker, use a new output directory or add `--force` to replace existing
maps. The world cooker tracks the option in its material cache.

This pass reduces broad shading painted into the color map. It keeps
steep joint edges and smooths small bumps on the stone faces. Local
grain and variation in slope contribute to roughness. These values
are estimates from the source art.

Use `--masked-mortar H` for a reviewed cutout wall with pale joints
and continuous stone on both sides of the mask. The world recipe is
`masked-mortar`. With `--reconstruct-stone`, the cooker borrows fine
grain from the wall for the plaster. It leaves the mask and texture
coordinates alone. Other cutouts keep their existing finish.

### Metal sky and door lighting

Metal samples the game's sky dome before drawing the zone. Walls see
more of the horizon and upward faces see more of the upper sky.
Rough surfaces reflect a broader part of the sky.

XI draws its clouds after the buildings. Every eight frames, Metal
draws the dome and both cloud layers into the sky-facing parts of a
64-pixel cubemap. It averages the colors in linear light on the GPU.
The next frame uses those colors for diffuse light and rough reflections.
The sun is lit separately. This does not produce sharp mirror reflections.

The first frame and unrecognized cloud layouts use the dome colors.
A zone or weather change resets the lighting. Without a dome the shader
uses the zone's ambient and fog colors. Set `FFXI_PBR_CLOUDS=0` to
keep the dome alone or `FFXI_PBR_SKY=0` to use ambient and fog alone.

Some moving doors draw separately from the zone. An opaque `--detail`
material sets `fixed_albedo=1` to allow these draws to use the new
color map. Doors with the zone vertex layout and a matching camera
also use the zone's per-pixel lighting and material maps. The game
still controls the animation. Other layouts keep the game's lighting.
Set `FFXI_PBR_DOORS=0` to keep the original lighting on all moving
doors. Leave `fixed_albedo` off for transparent materials.

### Metal lantern light

Set `FFXI_PBR_LAMPS=1` with `scene_lamps` enabled to try warmer pools of
light on opaque PBR surfaces at night. The shader computes diffuse light
and highlights from the same nearby lamps and their shadows. It keeps
the game's lamp positions, colors, range and flicker.

The effect fades in bright ambient light. Water, cutouts, characters
and zones with custom pack lights keep their usual lighting. Unset
the variable to turn it off.

### Metal water reflections

Set `FFXI_PBR_WATER=1` with a material pack, `scene = 2` and
`water = 1`. Leave sky and cloud lighting enabled. Reflections work with
legacy effects on or off. Unset the variable to restore the usual water.

The renderer follows the game's flat water tint. It traces reflections
against the scene depth and samples XI's sky for open water. At the
screen edge or behind a foreground object, reflections fade back to the
water color. Ripples distort the submerged scenery. The bed loses
contrast as the distance through the water grows.

Windurst Waters fades its tint out at night. Windurst Walls draws a
surface the client does not tag as water. To get reflections throughout
the day and night in both zones, build these optional packs from your
local files after setting up the material packs.

```sh
python3 tools/pbr/water.py --game "$game" --out build/windurst-water
python3 tools/pbr/water.py --game "$game" --zone 239 --out build/windurst-walls
export FFXI_PBR_PACKS="$PWD/build/windurst-water:$FFXI_PBR_PACKS"
export FFXI_PBR_PACKS="$PWD/build/windurst-walls:$FFXI_PBR_PACKS"
```

The packs use the ten original surfaces in Windurst Waters (238) and
the single surface in Windurst Walls (239). Both keep the game's tint
and shoreline heights. The extractor checks the mesh and placement data
and rejects unfamiliar versions. Remove either pack to restore the
usual surface detection in that zone.

Bastok Markets keeps its water tint at night without a shoreline pack.
For Mhaura and Selbina, also set `FFXI_PBR_OCEAN=1`. Metal adds the
reflection to the upper wave after blending the original harbor colors.
It checks the zone, texture, mesh and placement. Other ports and
waterfalls keep their usual rendering. Unset `FFXI_PBR_OCEAN` to turn
off just the harbor reflections.

With clear skies, the waves catch the sun while it is visible. The
reflection fades as the sun sets or passes behind scenery. Overcast
skies use the game's fogged cloud layer instead. The two towns place
their clouds at different heights. These layers affect the water only.
Turning the camera four degrees refreshes the fogged sky early.

Use a captured frame with its original camera and time to compare
reflections in Scene Studio. A reflection can disappear when the object
leaves the screen.

### Mesh-specific materials on Metal

A single texture can cover both stone steps and an iron pot. To change
only the steps, use both hashes from Scene Studio. Start each filename
with the texture hash, a hyphen and the mesh hash. Both hashes have
16 lowercase hex digits.

```text
materials/02d13744ae384863-3753288e05b05276.mat
materials/02d13744ae384863-3753288e05b05276_albedo.dds
materials/02d13744ae384863-3753288e05b05276_normal.dds
materials/02d13744ae384863-3753288e05b05276_orm.dds
```

Metal matches native world geometry, including its shadows. A match
applies to every placement of the same mesh and texture across zones.
Characters and replacement models keep their usual materials.

The highest priority pack wins separately for each file. Within one
pack the mesh-specific file wins over the texture-only file. Omitted
files still come from the normal pack search.

For sharp edges on an opaque mesh, set `face_normal=0.8` in the
material file. Metal blends the vertex normal toward the triangle
normal before applying the normal map. The default is zero. One
gives flat faces. Moving doors keep their own normal correction.

On animated doors, `door_bevel_mask=1` lets the alpha channel of the
roughness and metalness map mark upward-facing bevels. Use black for
bevels that should shade like the adjacent panel and white elsewhere.
Metal reads the top mip so a distant bevel cannot bleed into a plank.
Static walls and flat panels that share the texture ignore the mask.

### Bastok Markets shop materials

Build the steps from the local game files. The crate and door also
need a compact world pack that includes Bastok Markets. Install Pillow
and NumPy, then choose fresh output folders.

```sh
python3 tools/pbr/steps.py --game "$game" --zone 235 --zone 87 \
    --out build/shop-steps
python3 tools/pbr/joinery.py --game "$game" --base build/world \
    --out build/shop-wood
export FFXI_PBR_PACKS="$PWD/build/shop-wood:$PWD/build/shop-steps:$PWD/build/world"
```

The steps use each era's own tiles at both detail levels. The crate
shares a texture with nearby trim, so its finish matches only the crate
mesh. The wood pack keeps the original compressed blocks outside the
selected areas.

For finer grain on the steps and crate, install PyTorch and pass
`--weights /path/to/realesr-general-x4v3.pth` to each command.
Both tools use the CPU. Omit the weights to scale the source art directly.

### Jeuno

Build Ru’Lude Gardens, Upper Jeuno, Lower Jeuno and Port Jeuno together.
Use the world pack above with zones 243 through 246 and install NumPy.
Choose a fresh output folder.

```sh
python3 tools/pbr/jeuno.py --game "$game" --base build/world \
    --out build/jeuno-hd
export FFXI_PBR_PACKS="$PWD/build/jeuno-hd:$PWD/build/world"
export FFXI_PBR_GEOMETRY="$PWD/build/jeuno-hd/geometry"
```

When keeping other Metal geometry, pass the existing directory to the
builder with `--geometry DIR`. It copies the other zones and rejects
conflicting files. Replace any previous Jeuno pack in the mount list.

In `zone.json`, `day_fade` sets how much light or mesh emission fades
in full sun. Set it to 1 to switch a lamp off by day or 0.5 to keep it
half lit. The default is 0. The fixture stays visible at all hours.

The `no_halo` list suppresses fog halos and glow sprites around lights
that sit away from the glass. Each entry matches `pos` within 0.05 units and
requires the same `range` and purely quadratic falloff. Set `quadratic`
to the exact coefficient or `"variable"` for a positive coefficient that
changes with the clock. The game light still reaches the stone.

Metal reads `tree_cutout` for moving trees and `solid_albedo` for
opaque world surfaces. Each names a DDS file by its 16-digit texture
hash in the zone folder. Ru’Lude can change the canopy and the pale
court paving while Dynamis keeps the original sheets.

Capture with `FFXI_STUDIO_PLANTS=1` to compare trees in Studio.
Otherwise the sky image can already contain their leaves.

### Material settings

- `FFXI_PBR_GLOBAL=1` enables lighting without a pack. Set it to `0` with
  a pack to shade only matched materials and replacement models with PBR.
- `FFXI_PBR_SYNC=1` loads materials on first use for repeatable captures.
  Normally they stream in the background. `FFXI_PBR_VRAM_MB` sets the
  material cache budget in MiB. The default is 512.
- `zones/235/zone.json` can set `{"water_y":8}` for the Bastok canal.
  `FFXI_PBR_WATER_Y` overrides the zone and automatic detection.

Unset the pack and global variables and restart to use the stock renderer.
The macOS `gfxtest` target checks material, model and zone replacements
with a temporary pack.

## Phases

### Phase 1 — Global PBR engine foundation

Turn the Bastok Markets prototype on `proto/pbr-scene` into a clean, general
engine subsystem:

1. **Time-of-day, weather, and indoor calibration:** Drive PBR sun, sky fill,
   ground bounce, water reflections, and fog from the game's live scene
   lighting so dawn, noon, dusk, midnight, rain/snow, and dark interiors
   (`garden`, `gusgen`, `kazham`, `qufim` in `tools/replay/default.txt`) all
   shade accurately without midday-only constants.
2. **Automatic water detection:** Replace manual `FFXI_PBR_WATER_Y` overrides
   with automatic water-plane tracking from `d->water` draws plus optional
   per-zone overrides in `zone.json` for quirks such as Bastok Markets' flat
   `Y = 8.00` canal tiles.
3. **Compressed async texture streaming:** Add BC7/BC5 `.dds` loading with
   precomputed mipmaps, background decoding, and VRAM LRU eviction on zone
   transitions so large cities and crowds stay within a predictable budget.
4. **Character PBR parity:** Finish matching PBR normal, roughness, metallic,
   and skin/cloth shading in `CHARS_GLSL`.
5. **Code hygiene and backend parity:** Split the PBR/override loader out of
   `gfx_vulkan.c` into dedicated module files, pass `python3 tools/lint.py`,
   compare Metal and Vulkan with the same packs and recorded scenes,
   and port the shader path to Direct3D 12 (`gfx_d3d12.c`) with a non-RT
   reflection fallback.

### Phase 2 — Automated global Layer 1 texture baseline

Give un-rebuilt zones a consistent baseline without manual zone walking:

1. **Offline `.DAT` texture extractor:** Parse zone and model `.DAT` files
   offline and hash each texture with the exact hash used at upload time.
2. **Material classifier:** Separate repeating ground/wall tiles (eligible for
   world-space anti-tiling) from trim sheets, architectural decals, alpha
   foliage, and UI.
3. **Local batch PBR builder:** Generate UV-faithful albedo, normal, height,
   and ORM maps in BC7/BC5 locally from the user's own `.DAT` files so packs do
   not redistribute original Square Enix art.

### Phase 3 — Shared hero and foliage overrides (Layer 2)

1. **Skinned `.glb` override in `gfx_chars_draw`:** Map FFXI's bone palette to
   `.glb` skin joints keyed by race, face, and equipment model IDs.
2. **Shared 3D foliage and landmarks:** Replace repeating 2D cross-card trees,
   lamps, and regional fixtures with 1:1 faithful 3D models.

### Phase 4 — 1:1 zone mesh rebuild pipeline (Layer 3)

1. **Zone `.DAT` / capture exporter to `.glb`:** Export exact submeshes,
   transforms, and bounding boxes for Blender authoring while keeping original
   collision aligned.
2. **Incremental zone rebuilds:** Rebuild flagship zones 1:1 (starting with
   Bastok Markets) with zero foreign clutter, proving the full pipeline for
   both built-in and community packs.

## Quality gates

Every engine change must pass:

- `python3 tools/lint.py` clean on all changed files.
- Zero Vulkan validation errors (`FFXI_VK_VALIDATION=1`).
- GPU frame-time checks via `tools/replay/replay.py prof` against the reference
  scenes in `tools/replay/default.txt`.
- Visual before/after captures covering daytime, dusk/night, water, and indoor
  dungeons.
