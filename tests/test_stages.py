"""Unit suite for the Phase 2 stage state machine (ENV-05, D-01..D-04).

All behaviors verifiable WITHOUT any physics stepping: stages.py is a pure
(StageState, SimReadout) -> in-place-mutation transform over hand-set numpy
numbers — the payoff of the env-free module layout. Synthetic sequences
drive the grasp window through its accept/reject/reset semantics and the
flags through their monotone no-unset contract.
"""

import numpy as np
import pytest

import so100rob.scripted_policy as scripted_policy
from so100rob import constants as C
from so100rob import stages


def _readout(
    cube_pos=(0.0, -0.22, 0.015),
    cube_qvel=None,
    grasp_point=(0.0, -0.22, 0.05),
    jaw_ctrl=0.35,
    approach_dist=0.30,
):
    """Synthetic SimReadout with hand-set numbers (defaults hold nothing).

    Default geometry: cube at rest on the floor, grasp point 3.5 cm above it
    (outside GRASP_TRACK_TOL_M), jaw OPEN — so the default readout triggers
    no stage flag and each test opts into exactly the predicate it probes.
    """
    return stages.SimReadout(
        cube_pos=np.asarray(cube_pos, dtype=float),
        cube_qvel=np.zeros(6) if cube_qvel is None else np.asarray(cube_qvel, dtype=float),
        grasp_point=np.asarray(grasp_point, dtype=float),
        jaw_ctrl_applied=float(jaw_ctrl),
        approach_dist_m=float(approach_dist),
    )


def _holding_readout(jaw_ctrl=None):
    """A kinematic-hold readout: jaw closed command AND cube tracking the
    grasp point exactly (D-01's two clauses both true)."""
    return _readout(
        cube_pos=(0.0, -0.22, 0.05),
        grasp_point=(0.0, -0.22, 0.05),
        jaw_ctrl=C.GRASP_JAW_CLOSED_CTRL_MAX - 0.01 if jaw_ctrl is None else jaw_ctrl,
        approach_dist=0.001,
    )


def _at_rest_holding_readout(jaw_ctrl=None):
    """A closed-jaw hold readout with the cube ON the floor (04-07): jaw
    closed command, cube tracking the grasp point exactly, cube center at
    z=0.0149 inside CUBE_REST_Z_RANGE — the closed-jaw PUSH shape the
    off-floor z-clause must reject (D-03 second-miss decision, ranked
    option 1: the grasp flag additionally requires the cube center
    strictly above GRASP_CUBE_OFF_FLOOR_Z_M)."""
    return _readout(
        cube_pos=(0.0, -0.22, 0.0149),
        grasp_point=(0.0, -0.22, 0.0149),
        jaw_ctrl=C.GRASP_JAW_CLOSED_CTRL_MAX - 0.01 if jaw_ctrl is None else jaw_ctrl,
        approach_dist=0.001,
    )


# ---------------------------------------------------------------------------
# Approach / lift / place threshold semantics (D-03)
# ---------------------------------------------------------------------------


def test_approach_threshold_sets_below_and_at_boundary_not_above():
    """Approach (D-03): horizontal distance below APPROACH_DIST_M sets the
    flag; the boundary (equal) sets; above does not."""
    below = stages.StageState()
    stages.update(below, _readout(approach_dist=C.APPROACH_DIST_M - 1e-6))
    assert below.approach, "distance just below the threshold must set approach"

    boundary = stages.StageState()
    stages.update(boundary, _readout(approach_dist=C.APPROACH_DIST_M))
    assert boundary.approach, "the boundary (equal) must set approach"

    above = stages.StageState()
    stages.update(above, _readout(approach_dist=C.APPROACH_DIST_M + 0.01))
    assert not above.approach, "distance above the threshold must not set approach"


def test_lift_threshold_sets_above_rest_band_margin_not_within_band():
    """Lift (D-03): cube z above CUBE_REST_Z_RANGE top + LIFT_MARGIN_M sets;
    the at-rest band does not."""
    lifted_z = C.CUBE_REST_Z_RANGE[1] + C.LIFT_MARGIN_M
    lifted = stages.StageState()
    stages.update(lifted, _readout(cube_pos=(0.0, -0.22, lifted_z + 1e-6)))
    assert lifted.lift, "cube z just above rest-band top + margin must set lift"

    resting = stages.StageState()
    stages.update(resting, _readout(cube_pos=(0.0, -0.22, C.CUBE_REST_Z_RANGE[1])))
    assert not resting.lift, "cube inside the rest band must not set lift"


def test_place_delegates_to_imported_resting_at_goal():
    """Place (D-03/T-01-05, 04-11 a1): the flag is the imported pinned
    predicate CONJOINED with the lift flag — identity tamper guard first
    (any forked predicate fails the suite), then: resting-at-goal with
    lift already True sets place (the 04-11 contract); resting-at-goal
    WITHOUT lift does not (the G-04-1 enforcement — a lift-free success
    is structurally unreachable); near-goal-but-moving and far-away do
    not."""
    assert stages.resting_at_goal is scripted_policy.resting_at_goal, (
        "stages.resting_at_goal must BE scripted_policy.resting_at_goal "
        "(T-01-05: single definition of success, never a local fork)"
    )

    # Resting at the goal WITHOUT lift: the 04-11 a1 conjunction keeps
    # place False — the push shape's exact legal pose under the
    # pre-04-11 contract.
    no_lift = stages.StageState()
    stages.update(no_lift, _readout(cube_pos=C.GOAL_POS, cube_qvel=np.zeros(6)))
    assert not no_lift.place, (
        "resting_at_goal without lift must not set place — the 04-11 a1 "
        "conjunction (the G-04-1 enforcement)"
    )

    # With lift already True, the same resting readout delegates to the
    # imported predicate and places.
    resting = stages.StageState()
    resting.lift = True
    stages.update(resting, _readout(cube_pos=C.GOAL_POS, cube_qvel=np.zeros(6)))
    assert resting.place, "cube resting at GOAL_POS with zero qvel (lift True) must set place"

    moving = stages.StageState()
    moving.lift = True
    stages.update(
        moving, _readout(cube_pos=C.GOAL_POS, cube_qvel=np.full(6, 0.01))
    )
    assert not moving.place, "near-goal but moving (qvel above REST_QVEL_TOL) must not set place"

    far = stages.StageState()
    far.lift = True
    stages.update(far, _readout(cube_pos=(0.30, 0.10, 0.015)))
    assert not far.place, "cube far from GOAL_POS must not set place"


# ---------------------------------------------------------------------------
# Grasp window semantics (D-01/D-02, success criterion 2)
# ---------------------------------------------------------------------------


def test_grasp_sets_exactly_at_window_step_not_before():
    """Grasp (D-01/D-02): with jaw-closed command and cube tracking, the
    flag sets exactly at the GRASP_WINDOW_STEPS-th consecutive holding step
    — asserted on the step INDEX, not just the end state."""
    window = C.GRASP_WINDOW_STEPS
    state = stages.StageState()
    holding = _holding_readout()

    for step in range(1, window):
        stages.update(state, holding)
        assert not state.grasp, (
            f"grasp must stay False through {window - 1} consecutive holds "
            f"(set at step {step}, window is {window})"
        )
    stages.update(state, holding)  # the window-th consecutive hold
    assert state.grasp, f"grasp must set at the {window}-th consecutive holding step"


def test_grasp_jaw_ctrl_boundary_counts_as_closed():
    """A5: the applied jaw ctrl AT GRASP_JAW_CLOSED_CTRL_MAX is a closed
    command (at or below) — the window accepts it."""
    state = stages.StageState()
    holding = _holding_readout(jaw_ctrl=C.GRASP_JAW_CLOSED_CTRL_MAX)
    for _ in range(C.GRASP_WINDOW_STEPS):
        stages.update(state, holding)
    assert state.grasp, "jaw ctrl exactly at the closed-max boundary must hold"


def test_hold_break_resets_counter_so_window_never_satisfied():
    """A hold broken before the window resets the counter: window-1 holds,
    break, window-1 holds again -> grasp still False."""
    window = C.GRASP_WINDOW_STEPS
    state = stages.StageState()
    holding = _holding_readout()
    breaking = _readout(jaw_ctrl=0.35)  # jaw open -> hold predicate false

    for _ in range(window - 1):
        stages.update(state, holding)
    assert not state.grasp
    stages.update(state, breaking)
    assert state.grasp_hold_counter == 0, "a hold break must reset the counter to 0"

    for step in range(window - 1):
        stages.update(state, holding)
        assert not state.grasp, (
            f"after a break, {window - 1} more holds must not set grasp "
            f"(step {step + 1} of the second stretch)"
        )


def test_momentary_contact_never_sets_grasp():
    """Success criterion 2: sub-window holds (momentary contact) can never
    satisfy the grasp window, no matter how many times they repeat."""
    window = C.GRASP_WINDOW_STEPS
    state = stages.StageState()
    holding = _holding_readout()
    breaking = _readout(jaw_ctrl=0.35)

    for _ in range(3):  # three momentary contacts, each window-1 steps long
        for _ in range(window - 1):
            stages.update(state, holding)
        assert not state.grasp, "momentary contact (sub-window holds) must never set grasp"
        stages.update(state, breaking)
    assert not state.grasp


def test_jaw_open_with_tracking_never_holds():
    """Jaw open (above the closed threshold) with perfect tracking: the hold
    predicate stays false forever — grasp never sets."""
    state = stages.StageState()
    not_closed = _holding_readout(jaw_ctrl=C.GRASP_JAW_CLOSED_CTRL_MAX + 0.05)
    for _ in range(3 * C.GRASP_WINDOW_STEPS):
        stages.update(state, not_closed)
    assert not state.grasp
    assert state.grasp_hold_counter == 0


def test_jaw_closed_without_tracking_never_holds():
    """Jaw closed on empty air (cube NOT tracking the grasp point): the hold
    predicate stays false — closing in empty air must never set grasp."""
    state = stages.StageState()
    air = _readout(
        cube_pos=(0.0, -0.22, 0.015),
        grasp_point=(0.30, -0.22, 0.05),  # 30 cm away: far outside tolerance
        jaw_ctrl=0.0,
    )
    for _ in range(3 * C.GRASP_WINDOW_STEPS):
        stages.update(state, air)
    assert not state.grasp
    assert state.grasp_hold_counter == 0


# ---------------------------------------------------------------------------
# Off-floor z-clause (04-07, D-03 second-miss decision — ranked option 1)
# ---------------------------------------------------------------------------


def test_push_at_rest_height_never_sets_grasp():
    """04-07 THE new behavior: a closed-jaw hold with the cube center inside
    CUBE_REST_Z_RANGE (the push shape — jaw commanded closed, cube tracking
    the grasp point, cube still ON the floor) can never set grasp, no matter
    how many consecutive steps it persists (20 steps = 10x the window)."""
    state = stages.StageState()
    at_rest = _at_rest_holding_readout()
    for step in range(20):
        stages.update(state, at_rest)
        assert not state.grasp, (
            f"a closed-jaw at-rest hold (push) set grasp at step {step + 1} — "
            "the off-floor z-clause must reject the push shape forever (04-07)"
        )
    assert state.grasp_hold_counter >= 20, (
        "the counter still accumulates during the at-rest close (the "
        "ENV-05 multi-step window contract is preserved by the z-clause)"
    )


def test_completed_hold_sets_grasp_as_cube_leaves_floor():
    """Completion semantics (04-07): the at-rest hold accumulates the window
    (grasp stays False at every at-rest step), then ONE readout with the cube
    above GRASP_CUBE_OFF_FLOOR_Z_M — jaw still closed, still tracking — sets
    grasp exactly on that step; the z-clause is not a re-armed window."""
    state = stages.StageState()
    at_rest = _at_rest_holding_readout()
    for step in range(C.GRASP_WINDOW_STEPS + 3):
        stages.update(state, at_rest)
        assert not state.grasp, (
            f"grasp must stay False through the at-rest hold (step {step + 1}) "
            "— the cube is on the floor"
        )
    off_floor = _readout(
        cube_pos=(0.0, -0.22, C.GRASP_CUBE_OFF_FLOOR_Z_M + 0.005),
        grasp_point=(0.0, -0.22, C.GRASP_CUBE_OFF_FLOOR_Z_M + 0.005),
        jaw_ctrl=C.GRASP_JAW_CLOSED_CTRL_MAX - 0.01,
        approach_dist=0.001,
    )
    stages.update(state, off_floor)
    assert state.grasp, (
        "the completed hold must set grasp exactly on the step the cube "
        "center leaves the floor (strictly above GRASP_CUBE_OFF_FLOOR_Z_M)"
    )


def test_grasp_off_floor_boundary_strictly_above():
    """Boundary strictness (04-07): with the hold counter already at/above
    the window, cube z exactly equal to GRASP_CUBE_OFF_FLOOR_Z_M does NOT
    set grasp; one float64 epsilon above DOES. Strictly-greater in float64,
    no tolerance."""
    state = stages.StageState()
    at_rest = _at_rest_holding_readout()
    for step in range(C.GRASP_WINDOW_STEPS + 1):
        stages.update(state, at_rest)
        assert not state.grasp, (
            f"grasp must stay False through the at-rest hold (step {step + 1})"
        )

    pin = C.GRASP_CUBE_OFF_FLOOR_Z_M
    at_pin = _readout(
        cube_pos=(0.0, -0.22, pin),
        grasp_point=(0.0, -0.22, pin),
        jaw_ctrl=C.GRASP_JAW_CLOSED_CTRL_MAX - 0.01,
        approach_dist=0.001,
    )
    stages.update(state, at_pin)
    assert not state.grasp, (
        "cube z exactly at GRASP_CUBE_OFF_FLOOR_Z_M must NOT set grasp — "
        "the clause is strictly-greater, no tolerance"
    )

    eps = float(np.nextafter(pin, np.inf))
    above = _readout(
        cube_pos=(0.0, -0.22, eps),
        grasp_point=(0.0, -0.22, eps),
        jaw_ctrl=C.GRASP_JAW_CLOSED_CTRL_MAX - 0.01,
        approach_dist=0.001,
    )
    stages.update(state, above)
    assert state.grasp, (
        "one float64 epsilon above GRASP_CUBE_OFF_FLOOR_Z_M must set grasp"
    )


# ---------------------------------------------------------------------------
# Monotonicity + fresh-state + stage-index (D-04)
# ---------------------------------------------------------------------------


def test_flags_monotone_never_unset_on_violating_readouts():
    """Pitfall 4 / D-04: once any flag is True, subsequent violating readouts
    never un-set it — flags only flip False->True within an episode."""
    state = stages.StageState()
    # Drive all four flags True in order.
    stages.update(state, _readout(approach_dist=C.APPROACH_DIST_M))          # approach
    for _ in range(C.GRASP_WINDOW_STEPS):                                   # grasp
        stages.update(state, _holding_readout())
    stages.update(state, _readout(cube_pos=(0.0, -0.22, 0.10)))             # lift
    stages.update(state, _readout(cube_pos=C.GOAL_POS, cube_qvel=np.zeros(6)))  # place
    assert state.approach and state.grasp and state.lift and state.place

    # Maximally violating readout: far, open-jaw, at-rest-band, far-from-goal.
    violating = _readout(cube_pos=(0.30, 0.10, 0.015), approach_dist=0.50, jaw_ctrl=0.35)
    for _ in range(3):
        stages.update(state, violating)
    assert state.approach and state.grasp and state.lift and state.place, (
        "a violating readout must never un-set an already-True flag (D-04 monotone)"
    )


def test_fresh_stage_state_defaults():
    """A fresh StageState has all flags False, stage_index 0, counter 0."""
    state = stages.StageState()
    assert not state.approach
    assert not state.grasp
    assert not state.lift
    assert not state.place
    assert state.grasp_hold_counter == 0
    assert stages.stage_index(state) == 0


def test_stage_index_counts_true_flags():
    """stage_index equals the number of True flags (0..4)."""
    state = stages.StageState()
    assert stages.stage_index(state) == 0
    state.approach = True
    assert stages.stage_index(state) == 1
    state.grasp = True
    assert stages.stage_index(state) == 2
    state.lift = True
    assert stages.stage_index(state) == 3
    state.place = True
    assert stages.stage_index(state) == 4


# ---------------------------------------------------------------------------
# Tamper guards + fail-loudly validation (T-01-05 pattern, threat T-02-02)
# ---------------------------------------------------------------------------


def test_pinned_constants_tamper_guards():
    """The stage-machine thresholds must be the pinned constants, referenced
    from constants — never local literals (T-01-05 tamper-guard pattern)."""
    assert C.GRASP_WINDOW_STEPS == 2, "D-02 (with 04-06 unblock) pins the grasp window at 2 control steps"
    assert C.SUCCESS_TOLERANCE_XY == 0.02, "D-04 predicate tolerance must stay pinned"
    assert C.GRASP_CUBE_OFF_FLOOR_Z_M == C.CUBE_REST_Z_RANGE[1] == 0.017, (
        "the 04-07 off-floor z-clause pin: GRASP_CUBE_OFF_FLOOR_Z_M must "
        "equal the cube rest-band top CUBE_REST_Z_RANGE[1] == 0.017 "
        "('above rest height' — the D-03 second-miss decision, ranked option 1)"
    )


# ---------------------------------------------------------------------------
# The 04-11 enforcement pre-agreement (G-04-1): the user answered
# enforce-retrain: a3 (2026-11-28); the a2 half was then FALSIFIED by the
# mandated flag-ordering probe (all 25 frozen spawns — the band (0.023,
# 0.027) is EMPTY: the scripted lift's first control step rises 9.3-11.1
# mm, crossing the whole 4 mm band inside one step, so grasp-before-lift
# is structurally unsatisfiable for any pin in the band; 12/25 spawns
# flip same-step at the 0.025 example; the full 0.1 mm grid scan found
# no viable candidate — .planning/debug/g-04-1-a2-band-falsification.md),
# and the user's recorded follow-up decision (2026-11-28) is a1-ONLY:
# the place-gate grasp-then-lift conjunction, with
# GRASP_CUBE_OFF_FLOOR_Z_M STAYING at the 04-07 pin 0.017. The a2 rows
# below are INVERTED to pin the CURRENT contract honestly (the RED
# commit da87616 records the falsified candidate's shape).
# ---------------------------------------------------------------------------


def _off_floor_hold_readout(z):
    """A completed kinematic-hold readout with the cube center at height
    ``z``: jaw closed command, cube tracking the grasp point exactly — the
    shared pose for the 04-11 mechanism tests (the hold predicate's two
    clauses both true; only the z-clause varies)."""
    return _readout(
        cube_pos=(0.0, -0.22, z),
        grasp_point=(0.0, -0.22, z),
        jaw_ctrl=C.GRASP_JAW_CLOSED_CTRL_MAX - 0.01,
        approach_dist=0.001,
    )


def _resting_at_goal_readout():
    """The cube resting in the place band at GOAL_POS with zero qvel — the
    imported resting_at_goal predicate's True pose (the D-04/T-01-05 pin,
    NEVER re-defined here; the 04-11 a1 conjunction wraps it at the place
    gate, it does not fork it)."""
    return _readout(cube_pos=C.GOAL_POS, cube_qvel=np.zeros(6))


def test_04_11_a1_push_to_goal_without_lift_never_places():
    """04-11 a1 (the G-04-1 shape is unreachable): a hand-posed
    push-to-goal sequence — the hold predicate satisfied for the full
    window with the cube off the floor band (grasp sets under the pinned
    z-clause, strictly below the lift threshold), the cube then sliding to
    rest within the place band at the goal, lift NEVER True — must end
    with stage_place False: no place, no is_success path, no
    TERMINAL_PLACE_BONUS. Under the pre-04-11 contract this exact shape
    collected the +10 terminal (the frozen baseline's closed-claw push:
    111/115 eval successes never lifted; every audited success carried
    stage_lift false — the G-04-1 diagnosis). The place gate's
    grasp-then-lift conjunction is the enforcement."""
    state = stages.StageState()
    # A completed off-floor hold: grasp sets under the pinned z-clause
    # while the cube is strictly below the lift threshold.
    hold_z = C.GRASP_CUBE_OFF_FLOOR_Z_M + 0.001
    assert hold_z < C.CUBE_REST_Z_RANGE[1] + C.LIFT_MARGIN_M, (
        "test pose sanity: the hold height must sit strictly below the "
        "lift threshold in both the old and the re-pinned contracts"
    )
    stages.update(state, _readout(approach_dist=C.APPROACH_DIST_M))
    for _ in range(C.GRASP_WINDOW_STEPS + 3):
        stages.update(state, _off_floor_hold_readout(hold_z))
    assert state.grasp, (
        "the completed off-floor hold must set grasp — the z-clause "
        "semantics are unchanged by the a1 conjunction"
    )
    assert not state.lift, "the cube never rose above the lift threshold"

    # The push tail: the cube slides to rest at the goal — resting_at_goal
    # True, lift still False. Place must NEVER set (the a1 conjunction:
    # place inherits the lift flag through the one pinned predicate).
    for step in range(20):
        stages.update(state, _resting_at_goal_readout())
        assert not state.place, (
            f"place set at push-tail step {step + 1} with lift NEVER True — "
            "the G-04-1 push shape is still reachable under the current "
            "contract (the 04-11 a1 pre-agreement gates place on the "
            "grasp-then-lift conjunction)"
        )
        assert not state.lift
    assert state.approach and state.grasp, "approach/grasp are untouched by the conjunction"
    assert not state.lift and not state.place


def test_04_11_a1_place_fires_strictly_after_lift():
    """04-11 a1 (the scripted-positive shape, hand-posed): the strict
    approach < grasp < lift < place ordering holds and place now fires
    STRICTLY after lift — the conjunction is visible in the flag sequence,
    not just in the code. A resting_at_goal readout reached BEFORE the
    lift flip (a low carry sliding into the goal band) must not place;
    once the cube has genuinely been lifted, the same resting_at_goal
    readout places. The scripted oracle lifts before placing, so its
    strict order is unaffected (the 28-trajectory audit re-proves it)."""
    state = stages.StageState()
    hold_z = C.GRASP_CUBE_OFF_FLOOR_Z_M + 0.001
    lift_z = C.CUBE_REST_Z_RANGE[1] + C.LIFT_MARGIN_M + 0.001

    stages.update(state, _readout(approach_dist=C.APPROACH_DIST_M))      # approach
    for _ in range(C.GRASP_WINDOW_STEPS + 3):
        stages.update(state, _off_floor_hold_readout(hold_z))             # grasp
    assert state.grasp and not state.lift

    for _ in range(3):
        stages.update(state, _resting_at_goal_readout())                  # pre-lift rest
        assert not state.place, (
            "a resting_at_goal readout BEFORE the lift flip must not set "
            "place — the 04-11 a1 conjunction (place fires strictly after lift)"
        )
    assert not state.lift

    stages.update(state, _readout(cube_pos=(0.0, -0.22, lift_z)))         # lift
    assert state.lift, "the lift threshold readout must set lift"
    assert not state.place, "lift alone (cube not at the goal) must not set place"

    stages.update(state, _resting_at_goal_readout())                      # place
    assert state.place, (
        "after the lift flip, the resting_at_goal readout must set place — "
        "the conjunction gates place on lift, it never forbids a genuine "
        "grasp-lift-place sequence"
    )
    assert state.approach and state.grasp and state.lift and state.place


def test_04_11_a1_conjunction_tightens_only_the_place_gate():
    """04-11 a1 scope: the conjunction tightens ONLY the place gate — the
    negative controls stay green unchanged (momentary sub-window contact
    never sets grasp; a grasp-lift-drop-outside-goal episode never sets
    place) — and the minimal G-04-1 gate holds: a resting_at_goal readout
    with grasp True but lift False can never place (the frozen baseline's
    push collected the terminal through exactly this shape)."""
    # Momentary contact (the D-09a shape, hand-posed): sub-window holds
    # broken by an open-jaw step never set grasp — the window is still the
    # only path to the flag.
    momentary = stages.StageState()
    holding = _off_floor_hold_readout(C.GRASP_CUBE_OFF_FLOOR_Z_M + 0.001)
    breaking = _readout(jaw_ctrl=0.35)
    for _ in range(3):
        for _ in range(C.GRASP_WINDOW_STEPS - 1):
            stages.update(momentary, holding)
        stages.update(momentary, breaking)
    assert not momentary.grasp and not momentary.place

    # Drop-outside-goal (the D-09c shape): grasp + lift set, cube at rest
    # AWAY from the goal — place never sets (goal-anchored, unchanged).
    drop = stages.StageState()
    stages.update(drop, _readout(approach_dist=C.APPROACH_DIST_M))
    for _ in range(C.GRASP_WINDOW_STEPS + 1):
        stages.update(drop, _off_floor_hold_readout(C.GRASP_CUBE_OFF_FLOOR_Z_M + 0.001))
    stages.update(drop, _readout(cube_pos=(0.0, -0.22, 0.05)))
    far_rest = _readout(cube_pos=(0.25, -0.10, 0.0149), cube_qvel=np.zeros(6))
    for _ in range(5):
        stages.update(drop, far_rest)
    assert drop.grasp and drop.lift and not drop.place

    # The minimal G-04-1 gate: grasp + resting_at_goal, lift False.
    g041 = stages.StageState()
    stages.update(g041, _readout(approach_dist=C.APPROACH_DIST_M))
    for _ in range(C.GRASP_WINDOW_STEPS + 1):
        stages.update(g041, _off_floor_hold_readout(C.GRASP_CUBE_OFF_FLOOR_Z_M + 0.001))
    assert g041.grasp and not g041.lift
    stages.update(g041, _resting_at_goal_readout())
    assert not g041.place, (
        "grasp + resting_at_goal without lift must never place — the "
        "G-04-1 gate (the push strategy's exact legal shape under the "
        "pre-04-11 contract)"
    )


def test_04_11_a2_falsified_pin_stays_017_tip_up_hold_still_sets_grasp():
    """04-11 a2 INVERTED (the falsified candidate, honestly re-pinned):
    the a2 grasp z-clause re-pin was FALSIFIED by the mandated probe
    (2026-11-28, all 25 frozen spawns — the required band (0.023, 0.027)
    is EMPTY because the scripted lift's first control step rises
    ~9.3-11.1 mm, crossing the whole 4 mm band inside one step, making
    grasp-before-lift structurally unsatisfiable for ANY pin in the band;
    12/25 spawns flip grasp same-step with lift at the 0.025 example
    value; the full 0.1 mm grid scan found no viable candidate — record:
    .planning/debug/g-04-1-a2-band-falsification.md). The user's recorded
    follow-up decision (2026-11-28): a1-ONLY. This row pins the CURRENT
    contract: GRASP_CUBE_OFF_FLOOR_Z_M STAYS at the 04-07 rest-band-top
    pin 0.017, and the KNOWN LIMITATION is recorded here honestly — a
    completed hold at tip-up height (z = 0.0212, the 45-degree edge
    geometry; observed pushed-cube max ~0.023) STILL sets grasp under
    the unchanged pin, so the dense grasp-rung potential remains
    push-reachable. What the a1-only pre-agreement closes is the
    SUCCESS path, not the grasp flag: no lift -> no place -> no
    TERMINAL_PLACE_BONUS, no is_success (the conjunction tests above),
    and the 04-10 mechanism alarm guards every rendered audit."""
    # The pin stands at its 04-07 value — the a2 re-pin did NOT land.
    assert C.GRASP_CUBE_OFF_FLOOR_Z_M == C.CUBE_REST_Z_RANGE[1] == 0.017, (
        f"GRASP_CUBE_OFF_FLOOR_Z_M drifted to {C.GRASP_CUBE_OFF_FLOOR_Z_M!r} "
        "— the falsified a2 candidate must leave the 04-07 pin unchanged "
        "(the a1-only decision, 2026-11-28)"
    )

    # The known limitation, pinned as CURRENT semantics: a completed hold
    # at tip-up height (z = 0.0212 > 0.017) DOES set grasp — the counter
    # accumulates and the z-clause clears, exactly as the G-04-1 diagnosis
    # found (a pushed cube tipping onto its edge clears the 0.017 pin).
    state = stages.StageState()
    tip_up = _off_floor_hold_readout(0.0212)
    for _ in range(C.GRASP_WINDOW_STEPS):
        stages.update(state, tip_up)
    assert state.grasp, (
        "honest current-contract row: a completed hold at tip-up height "
        "z=0.0212 still sets grasp under the unchanged 0.017 pin — the "
        "a2 falsification means this shape is NOT closed (the dense "
        "grasp-rung potential remains push-reachable, the recorded "
        "limitation of the a1-only pre-agreement)"
    )
    assert not state.lift, "0.0212 is strictly below the lift threshold"

    # The floor-band push shape stays rejected by the unchanged pin (the
    # 04-07 row, re-proven under the 04-11 contract).
    floor_push = stages.StageState()
    at_rest = _at_rest_holding_readout()
    for _ in range(20):
        stages.update(floor_push, at_rest)
    assert not floor_push.grasp, (
        "a floor-band closed-jaw hold must never set grasp (the 04-07 "
        "z-clause, unchanged by the 04-11 pre-agreement)"
    )
    assert floor_push.grasp_hold_counter >= 20

    # The tip-up grasp flag is push-reachable, but its SUCCESS is not:
    # with grasp set at tip-up height and the cube then sliding to rest
    # at the goal WITHOUT lift, place NEVER sets (the a1 conjunction —
    # the cross-check that the limitation cannot reach the terminal).
    for _ in range(20):
        stages.update(state, _resting_at_goal_readout())
        assert not state.place, (
            "a tip-up-push grasp sliding to rest at the goal must never "
            "place — the a1 conjunction closes the success path even "
            "where the grasp flag itself was push-reachable"
        )
        assert not state.lift
    assert state.approach and state.grasp and not state.lift and not state.place


def test_04_11_a2_falsified_no_upper_bound_under_a1_only(monkeypatch):
    """04-11 a2 INVERTED (the fail-loud upper bound did NOT land): the
    _validate_constants upper bound — GRASP_CUBE_OFF_FLOOR_Z_M strictly
    below the lift threshold CUBE_REST_Z_RANGE[1] + LIFT_MARGIN_M, the
    grasp-before-lift ordering guard — was part of the FALSIFIED a2
    candidate (the probe record:
    .planning/debug/g-04-1-a2-band-falsification.md). Under the user's
    recorded a1-only decision (2026-11-28) the pin STAYS 0.017 and the
    guard does not land. This row pins the CURRENT validation semantics
    honestly: the committed pin passes; a pin driven below the rest-band
    top is still rejected (the 04-07 row); a pin at or above the lift
    threshold is NOT currently rejected — the documented gap. The
    guards in force against that gap are the a1 place-gate conjunction
    (a same-step grasp/lift flip could never reach place without a
    genuine lift) and the 04-10 mechanism alarm on every rendered
    audit; any future re-pin above the band is a NEW pre-agreement that
    must re-run the 25-spawn flag-ordering probe first (the plan's
    PROBE GATE prohibition, flagged)."""
    lift_threshold = C.CUBE_REST_Z_RANGE[1] + C.LIFT_MARGIN_M

    # The committed pin (unchanged 0.017) passes silently.
    stages._validate_constants()

    # The 04-07 row still holds: below the rest-band top is rejected.
    monkeypatch.setattr(C, "GRASP_CUBE_OFF_FLOOR_Z_M", 0.010)
    with pytest.raises(ValueError, match="GRASP_CUBE_OFF_FLOOR_Z_M"):
        stages._validate_constants()
    monkeypatch.undo()

    # The documented gap, pinned as CURRENT semantics: a pin at or above
    # the lift threshold is NOT rejected under a1-only (the upper-bound
    # guard belonged to the falsified a2 candidate). Asserting this
    # honestly documents the contract as it stands — never silently.
    monkeypatch.setattr(C, "GRASP_CUBE_OFF_FLOOR_Z_M", lift_threshold)
    stages._validate_constants()  # no raise: the guard did not land
    monkeypatch.undo()

    monkeypatch.setattr(C, "GRASP_CUBE_OFF_FLOOR_Z_M", lift_threshold + 0.001)
    stages._validate_constants()  # no raise: same documented gap
    monkeypatch.undo()

    # Restore and re-prove the committed contract passes.
    assert C.GRASP_CUBE_OFF_FLOOR_Z_M == 0.017
    stages._validate_constants()


def test_validation_rejects_invalid_constants(monkeypatch):
    """Threat T-02-02: re-running module validation with any pinned constant
    monkeypatched invalid raises ValueError NAMING the violated constant."""
    # window <= 0
    monkeypatch.setattr(C, "GRASP_WINDOW_STEPS", 0)
    with pytest.raises(ValueError, match="GRASP_WINDOW_STEPS"):
        stages._validate_constants()
    monkeypatch.undo()

    # non-positive thresholds, and the 04-07 off-floor pin driven below the
    # rest-band top (a push would become flaggable again)
    for knob, bad in (
        ("APPROACH_DIST_M", 0.0),
        ("LIFT_MARGIN_M", -0.01),
        ("GRASP_TRACK_TOL_M", 0.0),
        ("GRASP_CUBE_OFF_FLOOR_Z_M", 0.010),
    ):
        monkeypatch.setattr(C, knob, bad)
        with pytest.raises(ValueError, match=knob):
            stages._validate_constants()
        monkeypatch.undo()

    # valid constants must pass silently
    stages._validate_constants()