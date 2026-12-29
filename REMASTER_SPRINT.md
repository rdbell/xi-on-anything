# Running a continuous remaster sprint

Measure progress by independently approved improvements visible during
play per hour. Count a combined improvement once across all its patches.
Record how many distinct routes it improves. Track polish, tests and
correctness fixes separately. One integrator advances the accepted build.

## Choose the work

Start with a full frame that looks dated. Describe what the player should
see and which original details must survive. Prefer a treatment shared
across a family of materials, forms or lights. Give competing approaches
the same cameras and separate work areas. Pick the strongest result before
combining changes. Keep player movement, legibility and mood in the brief.

| Stage | Target for the first look | Evidence |
| --- | --- | --- |
| Prototype | 5 to 10 minutes | Three matched views and a reproducible change |
| Candidate | 15 to 30 minutes | Independent judgement, contrasting light, movement and controls |
| Integration | As needed | Combined regression checks, client replay, timing and approval |

The times guide scheduling. A prototype can stop early when the result
fails at play distance. Keep subtle wins for a later polish pass. Reserve
the full verification procedure below for changes that pass the first look.

## Start or resume

1. Read [the art direction and review routes](REMASTER.md). Record the
   user's goal, stop time, update cadence, worker ceiling and permission
   to commit or push. Confirm the target fork and branch if publishing.
2. Check the working tree, live workers and
   [Command Center queue](tools/studio/README.md#coordinate-work).
   Use the same ledger throughout. Check `XIOA_REMASTER_HOME` after loading
   any environment. A rehearsal can point it at a disposable database.
3. Identify the last tested baseline. Record its commit, any local patch
   and digest, ordered packs, geometry, build flags, viewer and captures.
   Preserve existing edits and evidence. Keep game data and outputs local.
   Keep a separate recovery copy of irreplaceable inputs before dispatch.
   Give workers a read-only baseline and a private output directory.
   Use project-specific environment names. Load settings before creating
   temporary paths. Keep scratch files in the assigned output. Workers
   must never run recursive shell cleanup on shared paths or variables.
4. Keep a short handoff in `build/<sprint>/status.md`. Update it on every
   change of baseline, review decision or interruption. Use one row per
   candidate so a successor can resume without guessing.

| Task and worker ID | Base and patch digest | Stage and owner | Evidence and decision | Next action or commit |
| --- | --- | --- | --- | --- |
| grove.tips · worker 3 | Revision and hash | Review · reviewer 2 | Report path and concerns | Check sky gaps |

## Allocate the next free slot

Count running workers and reserved launches against the ceiling. For a
30-worker pilot start with five shared rendering assignments, five per
forest, three per town, three independent art reviews and three verification
or integration assignments. Adjust to demand, disk space and machine load.
Keep design and verification work moving while the GPU is occupied.

- Clear blocked reviews and verification first when submissions pile up.
  Give reviewers reference views and controls to inspect while work starts.
- Rank new work by visible benefit at play distance, reuse across zones
  and confidence in the evidence. Keep a few ready alternatives. Ask
  researchers to identify the next visible gap and a way to test it.
- Give shared shader code, samplers and file areas one owner each. Split
  independent material recipes across workers. Give short prototype renders
  priority between long jobs. Keep benchmarks exclusive and client replays
  serial. Release the GPU before processing screenshots.
- When a worker finishes, collect its result, queue the next check and
  refill the slot. A slow trial holds only its own resources. Move on to
  another candidate when a conflict or regression needs investigation.

## Dispatch against a known baseline

Use [small plans](tools/studio/README.md#dispatch-a-batch) for work ready
to launch. For example, with one free slot and a prepared Studio Python
environment, run the following from the coordinator checkout.

```sh
cc_tool=tools/studio/command.py
python3 "$cc_tool" status
python3 "$cc_tool" dispatch build/plan.json --prepare --preview --limit 1
python3 "$cc_tool" dispatch build/plan.json --prepare --limit 1
```

The limit applies to this call only. Save the packet, launch the worker
with the requested isolation and record its ID. Confirm the single-use
`start` command succeeded. Dispatch alone only reserves work.

Each plan pins HEAD and any baseline patch. Reuse its ID only with the
same inputs. After a landing, give new work a fresh plan ID and the latest
verified baseline. Keep older workers on their original inputs. If the
baseline includes local work, supply a cumulative patch against the pinned
commit and keep the exact packs and geometry available. Workers return
only their own delta, including new source files.

## Review prototypes and verify candidates

Show full frames in randomized order when comparing art directions.
Ask which view reads better and why before showing metrics. A tie goes to
the current build. Record the affected route and any regression. Save the
prototype with its inputs even when it fails. Do not wait for every worker.
For candidates and integration, split the following work among reviewers,
testers and the integrator.

1. Collect the change, reproduction command, matched views, controls,
   test results, costs and known issues. Save each attempt separately.
   Use [the shortlist check](tools/studio/README.md#check-a-shortlist) on
   the original plan, for example `python3 "$cc_tool" integrate grove tips`.
   It checks compatibility without applying changes or granting approval.
2. Build and test the affected code. Compare identical cameras and settings
   in bright and dim light, with a second zone and an unaffected control.
   Use [motion review](tools/studio/README.md#check-motion-along-a-route)
   and alternating GPU timings. Record any remaining live client checks.
3. Have an independent reviewer claim the submitted task with `--review`.
   Inspect full frames first. A major visual improvement should read at
   play distance. Use crops to diagnose defects. Track subtle repairs as
   polish. Preserve XI's silhouettes, original fixtures and sunset warmth.
4. Use `return` for a revision. Name the failed check and what would
   resolve it. For a rejected experiment, [record the decision](tools/studio/README.md#register-evidence)
   and close the evidence task with a note excluding the change. Queue
   promising changes for integration. Leave the task in review to hold
   its scopes through final checks.

## Integrate one change at a time

1. Compare the submitted digest and base with the reviewed inputs. Apply
   the delta in isolation against the latest accepted baseline. Check for
   overlapping shaders, pack priorities and geometry changes across plans.
   The shortlist check only knows its own frozen plan.
2. Rebuild and rerun affected tests, matched controls, motion and timing
   against that latest baseline. Return conflicts or regressions for
   revision. Get fresh independent review if the resulting visuals differ
   from what was approved. Continue with the next eligible change.
3. Have the reviewer record the outcome and reason in Command Center.
   Keep overlapping work on hold until the baseline advances. Task `done`
   means the assignment closed. Track accepted, integrated locally and
   pushed separately in the handoff. Start dependent work only when its
   required changes are present in the baseline it will receive.
4. With commit authorization, run `python3 tools/lint.py` and inspect the
   staged diff. Commit only the verified change and its tests or recipes.
   If it depends on an unpublished baseline, keep the delta local until
   those prerequisites are approved and committed separately.
   With push authorization, push to the agreed fork branch and verify the
   remote revision. If it moved, reconcile and retest before retrying.
   Never force a sprint push. For local work, retain the tested patch and
   inputs. Record the new baseline before dispatching dependent work.

## Report, recover and stop

At each agreed check-in, defaulting to 30 minutes during a long sprint,
share matched screenshots, rejected work, measured costs and next priority.
Label the stage and distinguish visual approvals from integrated changes.
Report improvements per hour, occupied slots, oldest waiting review, rework
and blockers. Include verified commit IDs where applicable. Redirect work
after two check-ins without visible gains.

After an interruption, reconcile the handoff with live workers, ledger
events, artifacts and Git history before repeating any action. Renew active
leases before expiry. Release unlaunched packets. Confirm an expired worker
has stopped before using `--retry-expired`. Verify the remote after an
interrupted push.

Near the deadline, stop dispatching and leave time for review. On a stop
request, halt new work immediately. Account for remaining workers, preserve
unfinished trials separately and hand off the last verified baseline,
evidence, open risks and next actions.
