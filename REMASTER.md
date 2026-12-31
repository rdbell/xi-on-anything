# Vana’diel HD remaster

Keep XI recognizable at a glance. Aim for changes that transform a scene
at normal play distance. Rebuild forms, materials and light where needed.
Keep the identity of each place. Use crops to diagnose defects.

## Art direction

- Keep original fixtures, landmark silhouettes, markings and weathering.
  Light the existing lamps. Preserve the warm Bastok sunset.
- Keep distant architecture legible through haze. Avoid halos, flat grey
  buildings and overbright doors in shade.
- Preserve mortar depth and the direction of relief. Check smooth pavement,
  wood grain and brick edges under grazing light. Avoid sharpening halos.
- Rebuild repeated shapes around their original anchors. Respect UV seams,
  alpha masks, animation, transforms and collision. Check joins in motion.
- Preserve canopy shapes and terrain colors at distance. Check thin grass,
  foliage cutouts and water edges for shimmer and popping.

## Review routes

Start in Bastok Markets, Southern San d'Oria, Windurst Woods, Jugner Forest
and Yuhtunga Jungle. Use the Command Center gallery to find these references.

| Comparison | Inspect |
| --- | --- |
| Bastok Markets, street | Sunset warmth and the green door |
| Bastok Markets, dusk | Shop steps, crate rims and shaded stone |
| Southern San d'Oria, terrace | Branches and the arch behind them |
| Windurst Woods, auction house | Original fixtures and amber light |
| Jugner Forest, shaded grove | Ground transitions beneath the canopy |
| Yuhtunga Jungle, understory | Large leaves and exposed soil |

For the [Valkurm Dunes trial](tools/studio/README.md#compare-valkurm-dunes),
check the sand at Selbina's gate, the chalk cliffs by the wreck at noon
and the western ridge at sunset. Watch the foam recede at Hidden Beach.
Move sideways past the hull and stockade to check for shimmer in the wood.

With the [grove pack](tools/studio/README.md#compare-the-palm-grove), check
the gaps between fronds against the sky. Walk under the trees at Selbina
and watch the trunk bases, flower stems and tips of the moving leaves.
The same palms in Dynamis must stay unchanged.

With the [detail pack](tools/studio/README.md#compare-the-surf-and-landmarks),
check Hidden Beach at noon, sunset and moonset. Follow the waterline around
the rocks and mangrove roots. Look back at the wreck from the shallows.
Check the palm shadows, fallen fronds and cliff edges on the way inland.

These are checkpoints for comparison. The experiments log records decisions.
Keep trial packs separate until an independent reviewer checks them.

## Working agreement

Read the [Command Center guide](tools/studio/README.md#command-center).
For continuous work across several lanes, follow the
[sprint operating guide](REMASTER_SPRINT.md).
Check the queue, prior decisions and overlapping files before starting.
Use fresh output directories. Leave the catalog and game files intact.

1. **Prototype.** Pick a visible problem and a recipe with broad reach.
   Compare three matched full frames against the same frozen build. Try
   distinct approaches in isolation. If the gain needs a crop, save it
   for polish. A clear failure can stop at the first view.
2. **Candidate.** Have an independent reviewer judge full frames before
   reading the recipe. Check a second route, different light, motion and
   unaffected controls. A DAT preview can omit water, ground and sky.
   Confirm the result with a captured scene or offline client replay.
3. **Integration.** Verify the combined build against the latest accepted
   build. Run affected tests, cross-zone controls, movement and alternating
   timings. Record resolution, frames, hardware and variance. Studio reports
   GPU busy time. Check the 60 FPS target in the client. Resolve alerts and
   obtain independent approval before advancing the baseline.

Save the settings, evidence and decision for each attempt. Keep prototype
results distinct from accepted changes. Record correctness fixes separately
from visual gains.

Keep game data, generated packs, captured frames and the ledger local.
