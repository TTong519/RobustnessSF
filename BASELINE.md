# BASELINE — the frozen reference point (Phase 4, TRAIN-01 + TRAIN-03)

**Status: NO ACCEPTED BASELINE EXISTS (2026-11-29, round three) — the 04-09
freeze is RETIRED and BOTH enforcement cycles MISSED (D-03 outcome (c): the
04-11 a1 contract scored a flat 0/25; the 04-12 carry-bridged contract
scored a flat 0/25 deterministic, stochastic 0/25 spawn-majority, with the
first two full-ladder stochastic successes — decision data, never a
reference).** The user's enforce-retrain decision (2026-11-28, plan 04-11's
blocking checkpoint) retired this freeze by its own rule — a
reward/predicate change is a new pre-agreement and invalidates the reference
point — and the two judged cycles under the enforcement contracts scored
**0/25 deterministic each** against the HELD 18/25 bar
(`runs/eval/20261129T035922Z/results.json`,
`runs/eval/20261129T195652Z/results.json`), both flat misses that per the
pinned D-03 clause spent NO retry and went straight to stop-and-investigate
(`runs/investigation-04-enforce.md` — the rates, the strategy-change
read-outs, both audit gates, and the ranked next-step options, sections
1-6 and R3.1-R3.6). The bundle
below is therefore a RETIRED reference point, recorded for history and
reproduction only: **no Phase 5-7 number may be measured against it** until
the user's next decision (accept the push-strategy baseline, a new
pre-agreement, or another ranked option in the addendum's section 6 / R3.6)
re-establishes
a reference. TRAIN-01/TRAIN-03 are UNCHECKED in `.planning/REQUIREMENTS.md`
(the 04-09 discharge was withdrawn by the enforce decision); STATE stays
blocked; G-04-1 stays OPEN.

## MECHANISM CORRECTION (2026-11-28, gap G-04-1)

**The frozen baseline's TRAIN-03 pass is a push-strategy pass against the
experiment's pick-and-place intent.** The end-of-phase UAT review (the
manual half TRAIN-03 had carried, executed 2026-11-27/28) returned an
issue — verbatim user report: *"none of the 04-09 sets have carries, they
all appear to use the claw to push instead of opening it and grabbing."*
The debug session (`.planning/debug/carry-audit-gif-mismatch.md`)
confirmed it at actuator-command level with exact deterministic replays:
the learned policy commands the jaw fully closed from step 1 and slides
the cube ~10 cm to the goal along the floor; a pushed cube tipping onto
its edge (z 0.018-0.023, the s/sqrt(2) tip-up geometry) clears the 04-07
z-clause's 0.017 pin so stage_grasp fires mid-shove, while stage_lift
(z > 0.027) never fires.

The numbers, all read from the frozen artifacts (2026-11-28):
**111/115 eval successes never lift (57/60 deterministic; 15 of those
never even set the grasp flag — pure place-via-push)**
(`runs/eval/20261027T032735Z/episodes.jsonl`, 150 records); **every
audited success in both 04-09 audit sets carries stage_lift false in the
audit's own records** (`runs/policy_audit/20261027T032838Z/report.json`,
`runs/policy_audit/20261027T000047Z/report.json`).

**The "real carries" claims are RETRACTED.** Their origin is
`04-07-SUMMARY.md:47` — "returns under a predicate a push cannot game" —
an inference, never visually verified, that propagated through four
certification rounds while the contradicting stage_lift=false rows sat
unread in the same report.json records. The return-bounds audit gate was
green and was always green (the push collects the +10 terminal bonus
legitimately under the pinned reward); the failure was the certification
chain's blindness, not flag bookkeeping.

**The audit certification is upgraded as of this correction:** the
rendered audit now fails a success that never lifted — the mechanism
alarm (the knowledge base's "stage flag wired to no alarm" recurrence
guard, now implemented; `scripts/_eval_chain.py::mechanism_verdict`,
composed into `scripts/run_policy_audit.py`). The frozen bundle's honest
re-audit under the upgraded gate is
`runs/policy_audit/20261128T204416Z/`: `no_reward_hacking: true` with
return-bounds violations [] (the accounting is consistent) AND
`mechanism_alarm: true` naming all four audited push-successes (spawns
12/0/6/18) — the verdict that would have refused the freeze, now on disk.

**The user's decision is RECORDED (2026-11-28, plan 04-11's blocking
checkpoint): "enforce-retrain: a3", amended to "a1-only" after the plan's
probe gate falsified the a2 band — and the enforcement cycle has now run
and MISSED (2026-11-29).** The a1 mechanism (the place-requires-lift
conjunction in `src/so100rob/stages.py`) is in force; the judged cycle on
the new contract scored **0/25** (flat — no retry spent per the pinned
D-03 clause), the full evidence is in `runs/investigation-04-enforce.md`,
and the retired status is recorded in the header above. This correction
changes no number: the bundle path, the 20/25 deterministic rate, the
reward and observation contracts, and the reproduction commands stand
exactly as recorded below — as the record of a RETIRED reference point,
not an accepted one.

**ROUND THREE, DATED (2026-11-29, plan 04-12 — the carry-bridging
pre-agreement, also a miss):** the user's section-6 decision "4" (2026-11-29,
recorded verbatim in `config/train_gate.json` `_doc.unblock_04_12`) chose
the lift-to-place carry-bridging reward term — the SECOND reward re-opening,
ranked last by the addendum and chosen in full view — with the constants
derived per the 04-09 pattern (CARRY_W 0.225 / CARRY_POTENTIAL_SCALE_M 0.15;
the 1.5 Phi/m gradient; the measured 0.0752..0.1290 m spawn-to-goal band).
The term landed RED->GREEN (71cefd5 -> 23ffc4f) before any compute, the
gates re-proven (28/28 reward audit, tracer bitwise EQUAL at 349.9 steps/s,
suite 199 green), the LR re-tune chose 1e-4 by the clear-winner rule, and
the judged cycle scored **0/25 deterministic (stochastic 0/25
spawn-majority)** against the HELD 18/25 bar
(`runs/eval/20261129T195652Z/results.json`, gate_echo 18, 150 records) — a
FLAT miss, NO retry spent per the pinned clause. The strategy-change
read-out (`runs/investigation-04-enforce.md` R3.3): the bridge moved the
failure mode — **the first two full-ladder successes under the a1
contract** (stochastic spawns 8 and 18, +9.325/+9.547, all four stage flags
true, 97/86 steps) — but the deterministic record stayed flat (all 75
episodes full-length, zero terminations, returns −2.842..−2.338) and the
deterministic lift reach narrowed vs 04-11 (spawns {10, 11} vs
{0, 3, 6, 7, 10}). The audit is dual-gate green with zero audited successes
(`runs/policy_audit/20261129T195702Z/`: accounting true AND alarm false —
the audited deterministic set contains no place). The bundle
`runs/train/20261129T184542Z` is decision data, NEVER a reference point;
the next decision lives in `runs/investigation-04-enforce.md` §6/R3.6.

**ROUND FOUR, DATED (2026-12-01, plan 04-13 — the escalated 3M cycle
under the CR-01-corrected contract, also a miss):** the user's R3.6
decision "1" (2026-11-30, recorded verbatim in
`config/train_gate.json` `_doc.unblock_04_13`, commit `b27430f` BEFORE
any compute) chose budget escalation — a single 3M judged run on the
bridged contract, mode=run, NO retry — with the CR-01 rider "fix-first"
(the carry-gate fix landed RED->GREEN at the env call sites first:
`232bc7a` -> `1e5b523`, the goal distance passed to the potential only
while grasp AND NOT place; the flick path closed, the fooled-grasp
tip-up residual stated — the 04-11 KNOWN LIMITATION, unchanged). The
gates re-proven before any compute (28/28 reward audit on the corrected
contract `runs/reward_audit/20261201T005344Z/`; tracer bitwise EQUAL at
360.8 steps/s), the LR re-tune chose 3e-4 by the clear-winner rule
(the ranking moved back from 04-12's 1e-4), and the escalated run
`runs/train/20261201T182338Z` (reload-proven bitwise EQUAL, TRAIN
PASSED mode=run at 362.5 steps/s, 15,155 episodes, last-100 −1.894,
in-training success 0.02–0.05) scored **0/25 deterministic (stochastic
1/25 spawn-majority — spawn 23; four individual successes)** against
the HELD 18/25 bar (`runs/eval/20261201T205837Z/results.json`,
gate_echo 18, 150 records) — per the recorded miss discipline NO retry
was spent; a miss returns to the user, never to unrecorded compute.
The strategy read-out (`runs/investigation-04-enforce.md` R4.3): the
budget moved the reach, not the bar — deterministic grasp is now
75/75 across ALL 25 spawns, the deterministic lift reach WIDENED to 7
spawns {2, 8, 9, 13, 14, 18, 24} (04-12: {10, 11}), stochastic lift
reached 22 spawns with 4 places (the first spawn-majority of the
enforcement rounds) — but deterministic place is still 0/75 with zero
terminations in 225 enforcement-contract episodes. The audit is
dual-gate green with zero audited successes
(`runs/policy_audit/20261201T205846Z/`: accounting true AND alarm
false — vacuously; spawns 18/24 reach the lift rung in the rendered
set). One residual the round exposed (decision data, R4.3): the
spawn-24 stochastic success is a GRASP-FREE lift-and-place under a1's
letter (18 steps, stage_grasp false — the lift flag latches on cube z
alone; the place gate conjoins lift, never grasp). The bundle
`runs/train/20261201T182338Z` is decision data, NEVER a reference
point; NO accepted baseline exists; the next decision lives in
`runs/investigation-04-enforce.md` §6/R3.6/R4.6.

## The baseline bundle

- **Bundle:** `runs/train/20261027T000117Z` (the 3M D-03 retry run —
  outcome (b): the 1.5M run missed at 9/25, the one pinned retry passed
  at 20/25; the RETRY bundle is the frozen reference). Four artifacts:
  `ppo_final.zip`, `vecnormalize.pkl`, `config.json`, `gate.json`; the
  strict-order reload proof passed **bitwise EQUAL**.
- **Resolved config** (from the bundle's `config.json`, which carries the
  gate echo):
  - mode `retry`, steps `3,000,000` (= 2 x the gate's 1.5M
    `training_budget_steps`, the D-03 escalation, gate-checked by the
    runner), 24,063 episodes, 346.3 steps/s.
  - lr `3e-4`, provenance `runs/train/tune/selection.json` (the 04-09
    re-tune on the new reward contract: last-100 mean raw returns 1e-4
    −2.073 / 3e-4 −1.614 / 1e-3 −1.623; 0.58% relative tie between the
    best two within the 1% band -> `tie_fallback_lr` 3e-4; seed 0).
  - gamma `0.99`, read from `so100rob.constants.REWARD_GAMMA` through the
    gate's `gamma_source` (Pitfall 1 — the shaping's policy-invariance
    guarantee requires the learner's discount to match).
  - seed `0`, n_envs `8`, n_steps `128`, batch_size `64`, device `cpu`,
    action_space_mode `rescale_minus_one_one` (gymnasium RescaleAction
    around the raw asymmetric ctrlrange), spawn_mode `continuous`,
    checkpoint_selection `final-step`.
- **Gate pin:** `config/train_gate.json` (schema `so100rob/train_gate/1`,
  copied verbatim into the bundle as `gate.json`).

## Observation contract (what the policy sees)

- **The 04-07 z-clause CNN-only 28-dim contract** (the 04-08
  classical-CV centroid tail is RETIRED from every judged chain by the
  04-09 pre-agreement — evidence: parity at the 3M retry (12/25 vs
  CNN-only 13/25) at a worse first-run cost (3/25); the CV family stays
  DORMANT opt-in in the codebase, preserved and test-guarded; a 32-dim
  CV bundle load on this contract fails loudly at VecNormalize.load).
- `SO100PickPlaceEnv(obs_mode="vision", render_mode="rgb_array",
  width=64, height=64, grayscale=True)` — Dict{state: Box(28,) float32,
  image: uint8 (64, 64, 1)}; the state layout is the pinned ENV-03
  28-dim vector (6 arm qpos + 6 arm qvel + 3 cube pos + 1 cube yaw + 6
  cube qvel + 3 gripper-to-cube + 3 cube-to-goal).
- Pipeline: 8-env `SubprocVecEnv` (spawn start method, the hardened
  construction) -> `VecNormalize(norm_obs_keys=["state"])` (the uint8
  image key is NEVER mean-normalized — SB3 divides by 255 internally) ->
  `ImageOnlyFrameStack(4)` -> `VecTransposeImage` -> PPO
  `MultiInputPolicy` (CnnPolicy-family extractor), device cpu.

## Reward contract (what the policy optimizes)

- **Potential-based stage-gated shaping** (`src/so100rob/reward.py`):
  Phi = `STAGE_POTENTIALS[stage_index]` + the hybrid approach sub-term
  while un-grasped; dense reward = `gamma*Phi(s') - Phi(s)` (Ng/Harada/
  Russell invariance, gamma = REWARD_GAMMA = 0.99) − `TIME_PENALTY`
  0.01/step; `TERMINAL_PLACE_BONUS` 10.0 paid once on the place step.
- **The 04-09 pins (the ONLY reward-structure change):**
  `APPROACH_W = 0.15`, `APPROACH_POTENTIAL_SCALE_M = 0.10` — the
  approach gradient is `0.15 / 0.10 = 1.5 Phi/m` (6x the pre-04-09 0.25
  Phi/m), so a representative 1-cm-per-control-step approach move nets
  `0.015 - 0.01 = +0.005` per step against the time penalty (previously
  −0.0075: sustained reaching was locally penalized until a discrete
  flag flipped). The ramp concentrates on the 0-10 cm home-to-cube band;
  far spawns expose more reachable gradient than near ones — the signal
  discriminates spawn distance.
- **Hybrid guard:** `STAGE_POTENTIALS[1] + APPROACH_W = 0.30 <=
  STAGE_POTENTIALS[2] = 0.35` (margin 0.05) — hovering can never
  out-earn a grasp; validated at import and re-pinned by tests
  (`tests/test_reward.py::test_04_09_hover_guard_margin`).
- **Decision record (honesty):** the reward-structure change was the
  user's fourth D-03 decision (2026-10-24, ranked option 4 in
  `runs/investigation-04-cvtrack.md` §5) made DESPITE that addendum
  ranking it "still least indicated" — quoted verbatim: "the shaping
  demonstrably teaches carrying under both contracts (audit returns
  +9.6..+10.0); the frozen constants and the 2.5/6.0 audit-bound
  derivation should not be re-opened on this evidence" — the user
  overrode that ranking with it in full view. The change is recorded as
  a deliberate override, never as evidence-indicated. (The outcome —
  9/25 then 20/25 vs the held bar — is the first pass in the phase's
  history.)
- **Audit bounds (RE-DERIVED, not assumed):**
  `audit_no_success_return_max = 2.5`, `audit_success_return_min = 6.0`
  — re-derived in-test from TERMINAL_PLACE_BONUS 10.0 / TIME_PENALTY
  0.01 / FULL_FLAGS_NO_PLACE_MAX_FRACTION 0.2 / the 200-step horizon,
  PLUS the 04-09 sub-term-ceiling row: `max(STAGE_POTENTIALS) +
  APPROACH_W = 1.15 < 2.0` dense ceiling
  (`tests/test_train_gate.py::test_audit_bounds_derivation`).
- **Grasp predicate (04-07, frozen):** the off-floor z-clause — window 2
  consecutive control steps, 3D track tolerance 0.05 m, applied jaw ctrl
  <= 0.20, AND the cube center strictly above
  `GRASP_CUBE_OFF_FLOOR_Z_M = 0.017` at window completion — a
  closed-jaw push can never set the grasp flag.

## Measured capability (the TRAIN-03 judgment)

- **Deterministic (the primary bar): 20/25 spawns (0.80) >= the HELD
  18/25 bar** — per-spawn majority of 3 episodes over the frozen
  25-spawn grid, 75 episodes, seed base 0
  (`runs/eval/20261027T032735Z/results.json`, gate_echo
  `min_spawns_successful: 18`, records_count 150). Solved spawns:
  {0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 17, 18, 19, 20, 21,
  23}; missed: {3, 11, 15, 22, 24}.
- **Stochastic (reported alongside, D-02): 21/25 (0.84).**
- **Rendered audit (no reward hacking — accounting only):**
  `runs/policy_audit/20261027T032838Z/verdict.json` —
  `no_reward_hacking: true`, violations [] — 4/5 rendered successes
  (spawns 12/0/6/18 at +9.62…+10.02, short success GIFs of 37-66
  frames; spawn 24 a −2.31 no-progress failure), bounds 2.5/6.0 read
  from the gate. 4x upscaled GIFs under `frames/`. **Corrected
  2026-11-28 (G-04-1): the four rendered successes are closed-claw
  pushes, not carries — stage_lift false on all four in the audit's own
  records, confirmed by the deterministic replays and the human UAT
  review. The re-audit under the mechanism alarm
  (`runs/policy_audit/20261128T204416Z/`) keeps the accounting green
  (no_reward_hacking true, violations []) and fires the alarm on all
  four (mechanism_alarm true, mechanism_violations naming spawns
  12/0/6/18).**
- **Reward-structure audit:** 28/28 trajectories green on the new
  constants (`runs/reward_audit/20261026T223409Z/report.json` — the
  telescoping identity, the constant-window dense bound, the
  full-flags-no-place bound, and the approach-retreat negative control
  all hold under the 6x stronger sub-term).

## Human visual confirmation

**EXECUTED 2026-11-27/28 via the end-of-phase UAT (Test 1) — result:
issue (gap G-04-1).** The user directly watched the two 04-09 GIF sets
(`runs/policy_audit/20261027T000047Z/frames/` and
`runs/policy_audit/20261027T032838Z/frames/`) and reported zero carries —
verbatim: *"none of the 04-09 sets have carries, they all appear to use
the claw to push instead of opening it and grabbing."* The six older
carried sets (04-06/04-07/04-08) are resolved by their own stage records
plus the debug session's exact deterministic replays: every audited
success in the carried sets has stage_lift false except 04-08-retry
spawn 24 (`runs/policy_audit/20261024T120803Z`), whose single lift=true
episode was never frame-verified and stays uncharacterized. The
observation is recorded in
`.planning/phases/04-baseline-training/04-VALIDATION.md` (the
`04-10 observation record:` line); the diagnosis and replay ground truth
are in `.planning/debug/carry-audit-gif-mismatch.md`. The NUMERIC gates
above are green — but the visual review they were waiting for did NOT
confirm the carry narrative; it overturned it (see the MECHANISM
CORRECTION banner above).

## Reproduction

```bash
# 1. the LR re-tune (the sweep is gate data; writes
#    runs/train/tune/selection.json — chosen 3e-4 via the 1% tie band)
uv run python scripts/train.py tune

# 2. the 1.5M run (consumes selection.json automatically)
uv run python scripts/train.py run

# 3. on a nonzero-but-sub-bar miss, the ONE pinned D-03 retry
#    (this produced the frozen baseline)
uv run python scripts/train.py retry --confirm-retry

# 4. the TRAIN-03 judgment + the rendered audit
uv run python scripts/evaluate_baseline.py --bundle runs/train/20261027T000117Z --full-grid --mode both
uv run python scripts/run_policy_audit.py --bundle runs/train/20261027T000117Z
```

**Flagged assumption:** bit-exact reproducibility is NOT claimed —
subproc worker timing perturbs trajectories; what IS claimed is the
reload-proven bundle (bitwise action equality on the saved artifacts),
the pinned seed/gate constants in `config.json`/`gate.json`, and the
frozen spawn protocol (`src/so100rob/data/spawn_seeds.json`).

## Downstream consumers

Phase 5's sensor-noise wrapper and EVERY Phase 5-7 consumer load THIS
28-dim CNN-only observation contract and THIS reward (the strengthened
approach gradient), against THIS bundle. Any future reward-constant,
predicate, or observation-contract change is a NEW pre-agreement and
invalidates this reference point.

---

**TRAIN-01** — PPO baseline trained reproducibly via stable-baselines3:
the four-artifact bundle (checkpoint + normalization stats + config +
seed) with the bitwise reload proof, as required. **DISCHARGE WITHDRAWN
2026-11-29 (04-11, enforce-miss): the 04-09 discharge was withdrawn by
the user's enforce-retrain decision — with the 04-09 freeze retired and
the enforcement cycle missing at 0/25, no accepted reference bundle
exists; the requirement returns to pending pending the user's next
decision (runs/investigation-04-enforce.md §6).**
**TRAIN-03** — baseline reached the pre-agreed success threshold
(20/25 deterministic >= 18/25 held), verified by a rendered reward audit
that rules out reward hacking (`no_reward_hacking: true`, bounds 2.5/6.0
— the accounting check). **Corrected 2026-11-28 (G-04-1): the four
rendered successes at +9.62…+10.02 are closed-claw pushes, not carries**
(stage_lift false on all four in the audit's own records); the mechanism
alarm's re-audit verdict (`runs/policy_audit/20261128T204416Z/`) keeps
the accounting green and fires the alarm. **DISCHARGE WITHDRAWN
2026-11-29 (04-11, enforce-miss): the user's enforce-retrain decision
(2026-11-28) withdrew this discharge — the numeric threshold was met by
a push-strategy policy, the freeze is retired, and the enforcement
cycle's 0/25 leaves no accepted passing baseline. The requirement
returns to pending in `.planning/REQUIREMENTS.md` (both checkboxes
unchecked there); the next decision lives in
`runs/investigation-04-enforce.md` §6.**

*Frozen by 04-09 Task 5 (D-03 outcome (b)) on 2026-10-27; RETIRED
2026-11-29 by the 04-11 enforcement pre-agreement (the user's
enforce-retrain decision retired the 04-09 freeze; the a1-contract cycle
scored 0/25 — D-03 outcome (c), no retry spent on the flat miss). History:
04-05 4/25 + 8/25 (miss) -> 04-06 predicate loosened, 2/25 + 1/25
(miss) -> 04-07 off-floor z-clause, 10/25 + 13/25 (miss) -> 04-08
classical-CV features, 3/25 + 12/25 (miss) -> 04-09 approach-gradient
strengthening + CV retirement, 9/25 + 20/25 (PASS, retired 2026-11-29)
-> 04-11 a1 place-requires-lift enforcement, 0/25 + 0/25 (MISS — flat,
no retry, stop-and-investigate) -> 04-12 carry-bridging term (CARRY_W
0.225 / scale 0.15, the second reward re-opening by user decision),
0/25 deterministic + 0/25 stochastic spawn-majority with the first two
full-ladder stochastic successes +9.3/+9.5 (MISS — flat on the primary
bar, no retry, stop-and-investigate; G-04-1 OPEN) -> 04-13 CR-01 fix
(the carry gate on the flags per the user's fix-first rider) + the
escalated single 3M run, 0/25 deterministic + 1/25 stochastic
spawn-majority with 4 individual successes, deterministic lift reach
widened to 7 spawns (MISS — flat on the primary bar, no retry per the
recorded discipline, stop-and-investigate; G-04-1 OPEN).*