"""Monotone stage state machine for the pick-and-place task (Phase 2, ENV-05).

Purity contract (the payoff of this layout): this module is env-free and
MuJoCo-free. It consumes a ``SimReadout`` — a plain snapshot of privileged
kinematics (numpy arrays and floats) gathered by the env — and mutates a
``StageState`` in place. Nothing here imports the env, steps physics, or
re-derives gripper geometry; unit tests run it with hand-set numbers.

Stage semantics (Phase 2 CONTEXT decisions):
  * approach (D-03): horizontal grasp-point-to-cube-center distance below
    APPROACH_DIST_M.
  * grasp (D-01/D-02, 04-07): a KINEMATIC HOLD sustained over
    GRASP_WINDOW_STEPS consecutive control steps — jaw closed on the cube
    (applied jaw ctrl at or below GRASP_JAW_CLOSED_CTRL_MAX, keyed on the
    applied action value per the carried A5 note) AND the cube tracking
    the grasp point within GRASP_TRACK_TOL_M (3D) — that COMPLETES with
    the cube center strictly above GRASP_CUBE_OFF_FLOOR_Z_M (the 04-07
    off-floor z-clause, pinned at the CUBE_REST_Z_RANGE top: "a sustained
    jaw-closed kinematic hold that completes with the cube OFF the
    floor"). A hold break resets the counter, so momentary contact can
    never satisfy the window (success criterion 2); a closed-jaw push
    (cube in the rest band throughout) accumulates the counter but can
    never satisfy the z-clause. HONEST LIMITATION (04-11, G-04-1): the
    z-clause distinguishes carry from a FLOOR-BAND push only — a pushed
    cube tipping onto its edge (z up to ~0.023, the s/sqrt(2) tip-up
    geometry) still clears the 0.017 pin and can set the grasp FLAG, so
    the dense grasp-rung potential remains push-reachable. The a2
    re-pin that would have closed this was FALSIFIED by the mandated
    probe (2026-11-28: the band (0.023, 0.027) is empty — the scripted
    lift's first control step rises ~9.3-11.1 mm, crossing the whole
    band inside one step, so grasp-before-lift is structurally
    unsatisfiable for ANY pin in the band; record:
    .planning/debug/g-04-1-a2-band-falsification.md). What forbids
    non-prehensile SUCCESS is the 04-11 a1 place-gate conjunction
    (no lift -> no place -> no terminal bonus, no is_success), plus the
    04-10 mechanism alarm guarding every rendered audit.
  * lift (D-03): cube z above the CUBE_REST_Z_RANGE top plus LIFT_MARGIN_M.
  * place (D-03/T-01-05, 04-11 a1): the pinned predicate
    ``resting_at_goal`` from so100rob.scripted_policy, IMPORTED — never
    re-defined locally — CONJOINED with the lift flag: place sets only
    when lift is already True AND resting_at_goal holds (the G-04-1
    enforcement pre-agreement — a strategy that never lifts the cube can
    never place, never terminate, never collect TERMINAL_PLACE_BONUS).
    is_success, terminated, and the terminal bonus all inherit through
    the env's single place flag.

Flags are monotone within an episode (D-04): once True, never un-set.
"""

from dataclasses import dataclass

import numpy as np

from so100rob import constants as C
from so100rob.scripted_policy import resting_at_goal  # T-01-05: import, never re-define


@dataclass
class SimReadout:
    """Privileged per-step simulation snapshot (gathered by the env's step()).

    Every field is finite by contract — the env guards the readout with
    np.isfinite asserts before it reaches the flags (threat T-02-01), so
    NaN/Inf physics state fails loudly instead of poisoning stage flags.
    """

    cube_pos: np.ndarray      # (3,) world position of the cube center
    cube_qvel: np.ndarray     # (6,) cube freejoint [linear; angular] velocity
    grasp_point: np.ndarray   # (3,) world midpoint of the opposing finger pads
    jaw_ctrl_applied: float   # applied jaw actuator ctrl this step (A5)
    approach_dist_m: float    # horizontal |grasp_point - cube_pos| norm [m]


@dataclass
class StageState:
    """Episode-local monotone stage flags + the grasp-window counter (D-04).

    All state is episode-local: the env clears it (a fresh instance) in
    reset_model per Pitfall 6 — never mid-episode.
    """

    approach: bool = False
    grasp: bool = False
    lift: bool = False
    place: bool = False
    grasp_hold_counter: int = 0


def _validate_constants() -> None:
    """Fail-loudly check of the pinned stage constants (threat T-02-02).

    A silently-loosened or malformed constant (window 0, negative tolerance)
    would disable the stage gates without any test failure — so the module
    refuses to import until every pinned value is valid, naming the
    violated constant in the error.
    """
    if not isinstance(C.GRASP_WINDOW_STEPS, int) or C.GRASP_WINDOW_STEPS <= 0:
        raise ValueError(
            f"GRASP_WINDOW_STEPS must be a positive int, got {C.GRASP_WINDOW_STEPS!r}"
        )
    for name in ("APPROACH_DIST_M", "LIFT_MARGIN_M", "GRASP_TRACK_TOL_M"):
        value = getattr(C, name)
        if not value > 0:
            raise ValueError(f"{name} must be positive, got {value!r}")
    if not C.GRASP_JAW_CLOSED_CTRL_MAX > 0:
        raise ValueError(
            f"GRASP_JAW_CLOSED_CTRL_MAX must be positive, got {C.GRASP_JAW_CLOSED_CTRL_MAX!r}"
        )
    if not C.GRASP_CUBE_OFF_FLOOR_Z_M > 0:
        raise ValueError(
            f"GRASP_CUBE_OFF_FLOOR_Z_M must be positive, got {C.GRASP_CUBE_OFF_FLOOR_Z_M!r}"
        )
    if C.GRASP_CUBE_OFF_FLOOR_Z_M < C.CUBE_REST_Z_RANGE[1]:
        raise ValueError(
            f"GRASP_CUBE_OFF_FLOOR_Z_M must be at or above the cube rest-band "
            f"top CUBE_REST_Z_RANGE[1]={C.CUBE_REST_Z_RANGE[1]} (the 04-07 pin: "
            f"'above rest height'), got {C.GRASP_CUBE_OFF_FLOOR_Z_M!r}"
        )


_validate_constants()  # fail loudly at import (T-02-02)


def _hold_pred(sim: SimReadout) -> bool:
    """D-01's kinematic-hold predicate: jaw closed command AND the cube
    tracking the grasp point within GRASP_TRACK_TOL_M (3D)."""
    jaw_closed = sim.jaw_ctrl_applied <= C.GRASP_JAW_CLOSED_CTRL_MAX
    tracks = (
        float(np.linalg.norm(np.asarray(sim.cube_pos) - np.asarray(sim.grasp_point)))
        <= C.GRASP_TRACK_TOL_M
    )
    return jaw_closed and tracks


def update(state: StageState, sim: SimReadout) -> None:
    """Advance the stage machine one control step, mutating ``state`` in place.

    Monotone per D-04: every branch only ever flips a flag False->True; no
    readout can un-set an already-True flag. The hold predicate is evaluated
    only while grasp is still False — after grasp sets, the counter is
    frozen and the window is never re-armed within the episode.

    04-07 completion check: the grasp flag sets only when the hold counter
    has reached GRASP_WINDOW_STEPS AND the cube center is strictly above
    GRASP_CUBE_OFF_FLOOR_Z_M on that step — the z readout is evaluated at
    window completion, so the counter still accumulates during the at-rest
    close (that accumulation is what preserves strict approach < grasp <
    lift ordering on the scripted positive control, per the 2026-10-22
    probe). A closed-jaw at-rest hold (push) accumulates but never sets the
    flag; the z-clause ANDs on top of the completed window and never ORs
    around it (the ENV-05 momentary-contact contract).

    04-11 a1 (G-04-1 enforcement): the place branch CONJOINS the lift
    flag with the imported resting_at_goal — place fires strictly after
    lift (the scripted oracle lifts before placing, so its strict
    approach < grasp < lift < place ordering is unaffected; a lift-free
    success is structurally unreachable — no place, no is_success, no
    TERMINAL_PLACE_BONUS, no termination).
    """
    if not state.approach:
        state.approach = sim.approach_dist_m <= C.APPROACH_DIST_M

    if not state.grasp:
        if _hold_pred(sim):
            state.grasp_hold_counter += 1
            if state.grasp_hold_counter >= C.GRASP_WINDOW_STEPS and (
                float(np.asarray(sim.cube_pos).reshape(-1)[2])
                > C.GRASP_CUBE_OFF_FLOOR_Z_M
            ):
                state.grasp = True
        else:
            state.grasp_hold_counter = 0

    if not state.lift:
        state.lift = float(np.asarray(sim.cube_pos).reshape(-1)[2]) > (
            C.CUBE_REST_Z_RANGE[1] + C.LIFT_MARGIN_M
        )

    if not state.place:
        # 04-11 a1 (the G-04-1 enforcement pre-agreement): place sets only
        # when the lift flag is already True AND the imported
        # resting_at_goal holds — ONE predicate, ONE definition. The
        # grasp-then-lift conjunction makes non-prehensile success
        # structurally unreachable: any strategy that never lifts the
        # cube above the lift threshold can never place, so is_success,
        # terminated, and TERMINAL_PLACE_BONUS (all inherited through
        # the env's single place flag, T-01-05) are closed to the push.
        # resting_at_goal is never re-defined here — the conjunction
        # wraps the imported predicate at the gate, it does not fork it.
        state.place = state.lift and resting_at_goal(sim.cube_pos, sim.cube_qvel)


def stage_index(state: StageState) -> int:
    """Number of True flags — 0 (none) .. 4 (place)."""
    return int(state.approach) + int(state.grasp) + int(state.lift) + int(state.place)