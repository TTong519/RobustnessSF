"""Unit suite for the potential-based stage-gated reward (ENV-05 criterion 3,
D-05/D-06/D-07).

Fully env-free: reward.compute is floats-in/floats+dict-out. The criterion-3
assertions are NUMERIC — hold-at-Phi pays strictly negative (identical
repeated states can never farm), the telescoping closed form proves the
implementation is genuinely potential-based, the terminal bonus is one-shot
and 10x dominant (D-06), and every pinned invariant fails loudly when
monkeypatched invalid (threat T-02-02).
"""

import pytest

from so100rob import constants as C
from so100rob import reward


# ---------------------------------------------------------------------------
# Potential ladder (D-05, OQ-3 hybrid)
# ---------------------------------------------------------------------------


def test_potential_ladder_hybrid_bounds():
    """Stage-index 2 and above: exact STAGE_POTENTIALS[k], no sub-term.
    Stage-index 0/1: base plus the approach sub-term bounded in
    [0, APPROACH_W]; the monotone guard potentials[1]+APPROACH_W <=
    potentials[2] holds for every d (Phi can never buy grasp by hovering)."""
    distances = (0.0, 0.01, 0.05, 0.10, 0.19, 0.20, 0.21, 0.50, 2.0)
    for k in (2, 3, 4):
        for d in distances:
            assert reward.potential(k, d) == C.STAGE_POTENTIALS[k], (
                f"potential({k}, {d}) must be the exact base potential"
            )
    for k in (0, 1):
        for d in distances:
            value = reward.potential(k, d)
            clamped = max(0.0, 1.0 - min(max(d / C.APPROACH_POTENTIAL_SCALE_M, 0.0), 1.0))
            expected = C.STAGE_POTENTIALS[k] + C.APPROACH_W * clamped
            assert value == pytest.approx(expected, abs=1e-12), (
                f"potential({k}, {d}): hybrid sub-term mismatch"
            )
            assert C.STAGE_POTENTIALS[k] <= value <= C.STAGE_POTENTIALS[k] + C.APPROACH_W

    # The monotone guard: the best un-grasped Phi stays below the grasp rung
    # for EVERY d, so no approach-hover can out-earn an actual grasp.
    assert C.STAGE_POTENTIALS[1] + C.APPROACH_W <= C.STAGE_POTENTIALS[2]
    for d in distances:
        assert reward.potential(1, d) <= C.STAGE_POTENTIALS[2] + 1e-12


# ---------------------------------------------------------------------------
# compute() exactness (D-05/D-07)
# ---------------------------------------------------------------------------


def test_compute_exact_arithmetic_and_component_keys():
    """compute returns total = gamma*phi_next - phi_prev - TIME_PENALTY (no
    terminal) and a components dict with EXACTLY the three D-07 keys."""
    phi_prev, phi_next = 0.15, 0.35
    total, components = reward.compute(phi_prev, phi_next, False)
    assert set(components) == {"reward_shaping", "reward_time_penalty", "reward_terminal"}
    assert components["reward_shaping"] == pytest.approx(
        C.REWARD_GAMMA * phi_next - phi_prev, abs=1e-12
    )
    assert components["reward_time_penalty"] == -C.TIME_PENALTY
    assert components["reward_terminal"] == 0.0
    assert total == pytest.approx(
        C.REWARD_GAMMA * phi_next - phi_prev - C.TIME_PENALTY, abs=1e-12
    )


def test_hold_at_phi_pays_strictly_negative():
    """Criterion 3 core: compute(phi, phi, False) is strictly negative for
    phi > 0 — holding an identical state PAYS, it never farms (the
    (gamma-1)*phi shaping is non-positive and the time penalty is negative)
    — the so101-nexus hover exploit is impossible by construction."""
    for phi in (0.01, 0.05, 0.15, 0.35, 0.60, 1.0):
        total, components = reward.compute(phi, phi, False)
        assert total < 0, f"hold-at-Phi({phi}) total {total} must be strictly negative"
        assert components["reward_shaping"] <= 0.0


def test_telescoping_closed_form():
    """Proof of potential-basedness: summing compute over a synthetic Phi
    series, cumulative reward_shaping equals
    gamma*Phi_T - Phi_0 + (gamma-1)*sum(Phi_k, k in 1..T-1) within 1e-9 —
    a non-telescoping dense term fails this identity."""
    phis = [0.0, 0.02, 0.06, 0.15, 0.20, 0.35, 0.50, 0.60, 0.90, 1.0, 1.0, 1.0]
    T = len(phis) - 1
    cumulative = 0.0
    for t in range(1, len(phis)):
        _, components = reward.compute(phis[t - 1], phis[t], False)
        cumulative += components["reward_shaping"]
    closed = C.REWARD_GAMMA * phis[T] - phis[0] + (C.REWARD_GAMMA - 1) * sum(phis[1:T])
    assert cumulative == pytest.approx(closed, abs=1e-9), (
        f"cumulative shaping {cumulative} != telescoping closed form {closed}"
    )


def test_terminal_bonus_is_one_shot():
    """Terminal latch contract: compute(..., first_place=True) carries
    reward_terminal == TERMINAL_PLACE_BONUS; a subsequent
    compute(..., first_place=False) at the same Phi carries 0 — the bonus is
    paid exactly once (the env's latch supplies first_place)."""
    total_hit, hit = reward.compute(0.60, 1.0, True)
    assert hit["reward_terminal"] == C.TERMINAL_PLACE_BONUS
    assert total_hit == pytest.approx(
        C.REWARD_GAMMA * 1.0 - 0.60 - C.TIME_PENALTY + C.TERMINAL_PLACE_BONUS, abs=1e-12
    )

    total_after, after = reward.compute(1.0, 1.0, False)
    assert after["reward_terminal"] == 0.0, "the terminal bonus must be one-shot"
    assert total_after == pytest.approx(
        C.REWARD_GAMMA * 1.0 - 1.0 - C.TIME_PENALTY, abs=1e-12
    )


def test_terminal_dominance_bounds():
    """D-06: TERMINAL_PLACE_BONUS >= 10x max STAGE_POTENTIALS, and a
    synthetic full-flags-no-place episode (Phi ceiling 0.6, ~200 steps)
    earns dense return <= FULL_FLAGS_NO_PLACE_MAX_FRACTION x terminal —
    dense reward can never accumulate significantly without place."""
    assert C.TERMINAL_PLACE_BONUS >= 10 * max(C.STAGE_POTENTIALS)

    ceiling = C.STAGE_POTENTIALS[3]  # lift, no place; hybrid inactive there
    dense_total = 0.0
    _, first = reward.compute(0.0, ceiling, False)
    dense_total += first["reward_shaping"] + first["reward_time_penalty"]
    for _ in range(199):
        _, hold = reward.compute(ceiling, ceiling, False)
        dense_total += hold["reward_shaping"] + hold["reward_time_penalty"]
    assert dense_total <= C.FULL_FLAGS_NO_PLACE_MAX_FRACTION * C.TERMINAL_PLACE_BONUS, (
        f"full-flags-no-place dense return {dense_total} exceeds the pinned "
        f"D-06 fraction of the terminal bonus"
    )


# ---------------------------------------------------------------------------
# The 04-09 pre-agreement pins (approach-gradient strengthening)
# ---------------------------------------------------------------------------


def test_04_09_approach_gradient_pins():
    """The user's fourth D-03 decision (2026-10-24, ranked option 4 in
    runs/investigation-04-cvtrack.md section 5 — WITH that addendum's own
    least-indicated caveat in full view, overridden by the user; the change
    is the user's deliberate reward-structure choice, never narrated as
    evidence-indicated): APPROACH_W 0.05 -> 0.15 and
    APPROACH_POTENTIAL_SCALE_M 0.20 -> 0.10 are the ONLY reward-structure
    change — gradient 0.25 -> 1.5 Phi/m, so a representative 1-cm-per-control-
    step approach move nets 0.015 - 0.01 = +0.005 per step against the
    TIME_PENALTY (previously -0.0075: sustained reaching was locally
    penalized until a discrete flag flipped, matching the diagnosed no-progress
    failures); the ramp concentrates on the 0-10 cm home-to-cube band. Every
    other frozen constant is pinned byte-identical here: STAGE_POTENTIALS,
    TERMINAL_PLACE_BONUS, TIME_PENALTY, REWARD_GAMMA, and the 04-07 grasp
    predicate."""
    # The two 04-09 pins.
    assert C.APPROACH_W == 0.15, (
        f"APPROACH_W drifted to {C.APPROACH_W!r} — the 04-09 pre-agreement "
        "pins 0.15 (approach-gradient strengthening)"
    )
    assert C.APPROACH_POTENTIAL_SCALE_M == 0.10, (
        f"APPROACH_POTENTIAL_SCALE_M drifted to {C.APPROACH_POTENTIAL_SCALE_M!r} "
        "— the 04-09 pre-agreement pins 0.10 (the 0-10 cm ramp band)"
    )
    # The frozen constants: byte-identical through the 04-09 change.
    assert C.STAGE_POTENTIALS == (0.0, 0.15, 0.35, 0.60, 1.0)
    assert C.TERMINAL_PLACE_BONUS == 10.0
    assert C.TIME_PENALTY == 0.01
    assert C.REWARD_GAMMA == 0.99
    # The frozen 04-07 grasp predicate (the reward change touches only the
    # two approach sub-term constants).
    assert C.GRASP_CUBE_OFF_FLOOR_Z_M == 0.017
    assert C.GRASP_WINDOW_STEPS == 2
    assert C.GRASP_TRACK_TOL_M == 0.05

    # Gradient semantics at the ramp endpoints (float64 clamp, exact where
    # the arithmetic is; the ramp midpoint carries 1e-9 because 0.225 is
    # not float-exact).
    assert reward.potential(1, 0.0) == 0.30, (
        "contact must pay the full sub-term: base 0.15 + W 0.15 == 0.30 "
        "(the hover-guard boundary value)"
    )
    assert reward.potential(1, 0.10) == 0.15, (
        "d == scale reads exactly the base (the clamp boundary)"
    )
    assert reward.potential(1, 0.25) == 0.15, (
        "beyond the 0-10 cm band the sub-term is clamped — no gradient "
        "outside the band"
    )
    assert abs(reward.potential(1, 0.05) - 0.225) < 1e-9, (
        "the ramp midpoint must read base + W/2"
    )
    # The sub-term still drops entirely at the grasp rung — the pre/post-
    # grasp Phi continuity the 04-07 audit window relies on.
    assert reward.potential(2, 0.0) == 0.35
    assert reward.potential(2, 0.25) == 0.35


def test_04_09_hover_guard_margin():
    """The hybrid guard under the NEW pins, asserted with its margin: the
    best un-grasped Phi (approach rung + full sub-term) is
    STAGE_POTENTIALS[1] + APPROACH_W == 0.30, strictly below the grasp rung
    STAGE_POTENTIALS[2] == 0.35 with margin 0.05 — hovering near the cube
    can still never out-earn an actual grasp under the strengthened
    gradient (the 04-09 decision). Equality would pass the import-time
    guard, so the margin itself is pinned explicitly here."""
    assert C.STAGE_POTENTIALS[1] + C.APPROACH_W == 0.30, (
        "the strengthened sub-term must land the best un-grasped Phi at "
        "exactly 0.30 under the 04-09 pins"
    )
    assert C.STAGE_POTENTIALS[2] == 0.35
    margin = C.STAGE_POTENTIALS[2] - (C.STAGE_POTENTIALS[1] + C.APPROACH_W)
    # pytest.approx(1e-9): 0.35 - 0.30 is 0.04999999999999999 in float64 —
    # the pinned margin is decimal semantics, never a float-exact promise
    # (the 04-09 plan's precision contract).
    assert margin == pytest.approx(0.05, abs=1e-9), (
        f"the hover-guard margin must be 0.05 under the 04-09 pins, got "
        f"{margin!r} — a zero/negative margin would re-open hover/push "
        "incentives (the exact hazard the Phase 2 guard exists for)"
    )
    # Exercised at the boundary distance: the maximum sub-term payment sits
    # strictly below the grasp rung.
    assert reward.potential(1, 0.0) < C.STAGE_POTENTIALS[2]


# ---------------------------------------------------------------------------
# The 04-11 enforcement pre-agreement pin rows (G-04-1 — a1-ONLY after the
# a2 falsification: the user answered enforce-retrain: a3 on 2026-11-28;
# the mandated 25-spawn flag-ordering probe then FALSIFIED the a2 half
# (the band (0.023, 0.027) is empty — .planning/debug/g-04-1-a2-band-
# falsification.md), and the user's recorded follow-up decision is a1
# alone: the place-gate conjunction changes NO constant at all)
# ---------------------------------------------------------------------------


def test_04_11_a1_only_reward_pin_rows():
    """04-11 a1-only reward-side pin rows (the a2 rows INVERTED from the
    RED commit da87616's falsified-candidate shape): the enforcement
    pre-agreement as recorded touches ZERO constant values — the a1
    mechanism is the stage machine's place-gate grasp-then-lift
    conjunction (src/so100rob/stages.py), and is_success, termination,
    and TERMINAL_PLACE_BONUS all inherit through the env's single place
    flag, so NO reward constant moves. GRASP_CUBE_OFF_FLOOR_Z_M STAYS at
    the 04-07 pin 0.017: the a2 re-pin was falsified by the mandated
    probe (2026-11-28, all 25 frozen spawns — the scripted lift's first
    control step rises ~9.3-11.1 mm, crossing the whole 4 mm band
    inside one step, so grasp-before-lift is structurally unsatisfiable
    for ANY pin in (0.023, 0.027); the full 0.1 mm grid scan found no
    viable candidate; record: .planning/debug/g-04-1-a2-band-
    falsification.md). KNOWN LIMITATION, recorded here: a tip-up push
    (z up to ~0.023) still clears the 0.017 pin, so the dense
    grasp-rung potential remains push-reachable — only the success path
    is closed (no lift -> no place -> no terminal bonus). Every reward
    constant stays byte-identical, so the 2.5/6.0 audit-bound derivation
    is unchanged because NONE of its inputs moved."""
    # The z-clause pin stands at its 04-07 value — the a2 re-pin did NOT
    # land (falsified by the probe; the a1-only decision, 2026-11-28).
    assert C.GRASP_CUBE_OFF_FLOOR_Z_M == C.CUBE_REST_Z_RANGE[1] == 0.017, (
        f"GRASP_CUBE_OFF_FLOOR_Z_M drifted to {C.GRASP_CUBE_OFF_FLOOR_Z_M!r} "
        "— the a1-only pre-agreement leaves the 04-07 pin unchanged"
    )

    # Frozen through the 04-11 change (the a1 mechanism edit touches no
    # reward constant):
    assert C.STAGE_POTENTIALS == (0.0, 0.15, 0.35, 0.60, 1.0)
    assert C.APPROACH_W == 0.15
    assert C.APPROACH_POTENTIAL_SCALE_M == 0.10
    assert C.TERMINAL_PLACE_BONUS == 10.0
    assert C.TIME_PENALTY == 0.01
    assert C.REWARD_GAMMA == 0.99
    assert C.FULL_FLAGS_NO_PLACE_MAX_FRACTION == 0.2
    assert C.AUDIT_DENSE_FRACTION == 0.01
    # The frozen 04-06 window/tolerance pins:
    assert C.GRASP_WINDOW_STEPS == 2
    assert C.GRASP_TRACK_TOL_M == 0.05
    assert C.GRASP_JAW_CLOSED_CTRL_MAX == 0.20

    # The 2.5/6.0 audit-bound derivation inputs are unchanged, so the
    # bounds survive by arithmetic (the in-test derivation in
    # tests/test_train_gate.py re-rolls them): the strengthened sub-term
    # ceiling row still holds.
    dense_ceiling = C.FULL_FLAGS_NO_PLACE_MAX_FRACTION * C.TERMINAL_PLACE_BONUS
    assert max(C.STAGE_POTENTIALS) + C.APPROACH_W < dense_ceiling, (
        "max(STAGE_POTENTIALS) + APPROACH_W must stay below the dense "
        "ceiling — the 04-09 sub-term-ceiling row, unchanged by 04-11"
    )


# ---------------------------------------------------------------------------
# The 04-12 carry-bridging pre-agreement rows (G-04-1 round three — the
# user's section-6 decision "4", 2026-11-29, constants DERIVED per the
# 04-09 pattern; gate _doc.unblock_04_12. The failure diagnosis the term
# targets: the 04-11 a1-contract cycle reached grasp 144/150 and LIFT
# 41/150 but place 0/150, zero terminations, every return at the
# time-penalty floor — after the lift rung the ladder is FLAT until the
# place flag, so sustained carrying is locally penalized until a discrete
# flag flips: the exact no-progress signature 04-09 diagnosed and fixed
# on the approach phase, now on the missing lift->place bridge)
# ---------------------------------------------------------------------------


def test_04_12_carry_term_pins_and_gating():
    """The 04-12 pre-agreement (the user's G-04-1 round-three decision,
    '4' + 'derive per the 04-09 pattern', 2026-11-29): a potential-based
    carry sub-term CARRY_W x (1 - clamp(goal_dist_xy / scale, 0, 1)) joins
    Phi, GATED to stage_index in (2, 3) — the grasp flag True, the place
    flag False: a grasped cube moving toward the goal nets a positive dense
    delta from the term; the SAME motion ungated (un-grasped) nets nothing.
    The pins are DERIVED (never styled): the measured cube-to-goal XY
    distances over the frozen 25-spawn grid span 0.0752..0.1290 m, so
    CARRY_POTENTIAL_SCALE_M = 0.15 (the next-round band above the measured
    max — no spawn exceeds it, the 04-09 scale-pin shape), and
    CARRY_W = 0.225 gives the gradient 0.225/0.15 = 1.5 Phi/m — EXACTLY the
    gradient the 04-09 pre-agreement proved learnable on the approach
    phase (a 1-cm-per-control-step carry move earns 0.015 of Phi against
    the 0.01 time penalty, where the un-bridged ladder pays nothing for
    the carry and nets -0.01 per step)."""
    # The two 04-12 pins.
    assert getattr(C, "CARRY_W", None) == 0.225, (
        f"CARRY_W is {getattr(C, 'CARRY_W', None)!r} — the 04-12 pre-agreement "
        "derives 0.225 (1.5 Phi/m x 0.15 m, the 04-09-proven gradient)"
    )
    assert getattr(C, "CARRY_POTENTIAL_SCALE_M", None) == 0.15, (
        f"CARRY_POTENTIAL_SCALE_M is {getattr(C, 'CARRY_POTENTIAL_SCALE_M', None)!r} "
        "— the 04-12 pre-agreement derives 0.15 (the measured spawn-to-goal "
        "band 0.0752..0.1290 m; no spawn exceeds it)"
    )
    # The gating contract: potential() consumes the cube-to-goal XY distance.
    import inspect

    params = inspect.signature(reward.potential).parameters
    assert "goal_dist_m" in params, (
        f"reward.potential parameters {sorted(params)} lack goal_dist_m — the "
        "04-12 carry term is gated on the cube-to-goal distance supplied by "
        "the env's readout"
    )

    # UNGATED rows: below the grasp rung the SAME goal-motion nets NOTHING
    # from the term, and the place rung reads the exact
    # STAGE_POTENTIALS[4] base alone. 04-13 CR-01 annotation (the user's
    # recorded fix-first rider, 2026-11-30): these are rows of the PURE
    # function's index gate — the FLAG gate ("only while grasp AND NOT
    # place") lives at the env call site, so in the trained contract a
    # grasp-free state never supplies the distance at ANY index and a
    # grasp-free place path reads the exact base too (04-REVIEW.md CR-01:
    # the 04-12 'grasped' phrasing here was an index-to-flag equivalence
    # that was FALSE).
    for k in (0, 1):
        assert reward.potential(k, 0.05, 0.0) == reward.potential(k, 0.05, 0.129), (
            f"potential({k}, ...) must ignore goal_dist_m below the grasp rung"
        )
    assert reward.potential(4, 0.05, 0.0) == 1.0, (
        "the place rung must read the exact STAGE_POTENTIALS[4] base — the "
        "term is off at place (the 04-12 gate)"
    )

    # GATED rows at the lift rung (stage_index 3): the ramp endpoints.
    assert reward.potential(3, 0.05, 0.0) == pytest.approx(0.60 + 0.225, abs=1e-12), (
        "a lifted cube AT the goal earns the full carry sub-term"
    )
    assert reward.potential(3, 0.05, 0.15) == 0.60, (
        "goal_dist == scale reads exactly the base (the clamp boundary)"
    )
    assert reward.potential(3, 0.05, 0.25) == 0.60, (
        "beyond the 0-15 cm carry band the sub-term is clamped — no gradient "
        "outside the band"
    )
    assert reward.potential(3, 0.05, 0.075) == pytest.approx(0.60 + 0.225 * 0.5, abs=1e-9), (
        "the ramp midpoint must read base + CARRY_W/2"
    )
    # The grasp rung (stage_index 2) carries the term too — the bridge
    # starts the moment the cube is held.
    assert reward.potential(2, 0.05, 0.0) == pytest.approx(0.35 + 0.225, abs=1e-12)

    # The 2-arg legacy call: no goal distance supplied -> the term is
    # inactive (every pre-04-12 row in this file stays byte-identical).
    assert reward.potential(2, 0.05) == 0.35
    assert reward.potential(3, 0.05) == 0.60

    # Behavior row 1: a grasped cube moving toward the goal nets a positive
    # dense delta from the term; the same motion ungated nets nothing.
    gated = reward.potential(3, 0.05, 0.05) - reward.potential(3, 0.05, 0.10)
    assert gated == pytest.approx(0.225 * (0.10 - 0.05) / 0.15, abs=1e-12), (
        f"the gated carry delta {gated!r} must equal the ramp change"
    )
    assert gated > 0.0, "a grasped cube moving toward the goal must net positive"
    ungated = reward.potential(1, 0.05, 0.05) - reward.potential(1, 0.05, 0.10)
    assert ungated == 0.0, "the same motion un-grasped must net NOTHING from the term"

    # The gradient row (the 04-09 arithmetic, replicated on the carry): a
    # 1-cm-per-control-step carry move earns 0.015 of Phi — against the
    # 0.01 TIME_PENALTY the un-bridged ladder pays nothing for the carry.
    step_delta = reward.potential(3, 0.05, 0.09) - reward.potential(3, 0.05, 0.10)
    assert step_delta == pytest.approx(0.015, abs=1e-12), (
        f"the 1-cm carry delta {step_delta!r} must read the 1.5 Phi/m gradient"
    )
    assert step_delta > C.TIME_PENALTY

    # Frozen through the 04-12 change (the term is the ONLY reward addition):
    assert C.STAGE_POTENTIALS == (0.0, 0.15, 0.35, 0.60, 1.0)
    assert C.APPROACH_W == 0.15
    assert C.APPROACH_POTENTIAL_SCALE_M == 0.10
    assert C.TERMINAL_PLACE_BONUS == 10.0
    assert C.TIME_PENALTY == 0.01
    assert C.REWARD_GAMMA == 0.99


# ---------------------------------------------------------------------------
# The 04-13 CR-01 fix-first pre-agreement (G-04-1 round four — the user's
# recorded rider, 2026-11-30; gate _doc.unblock_04_13): the carry term's
# FLAG gate lives at the env call site, not in the pure function.
# ---------------------------------------------------------------------------


def test_04_13_carry_gate_caller_contract_rows():
    """04-13 CR-01 fix-first (the user's recorded rider, 2026-11-30; gate
    _doc.unblock_04_13): the carry sub-term's FLAG gate lives at the ENV
    CALL SITE — the env supplies goal_dist_m only while (grasp AND NOT
    place). The 04-12 bullet's parenthetical '(the grasp flag True, the
    place flag False)' is FALSE as an equivalence with stage_index in
    (2, 3) — stage_index counts True flags and neither lift nor place
    conjoins grasp (04-REVIEW.md CR-01) — superseded by the dated 04-13
    annotation, never rewritten. The pure function keeps its
    float-in/float-out contract: a 3-arg call at index 2 or 3 pays the
    term, a 2-arg call never does, and the env is the only 3-arg caller.

    Residual (the 04-11 KNOWN LIMITATION, unchanged): a fooled-grasp
    tip-up push still sets the grasp flag and stays carry-reachable under
    any flag-expressible gate.
    """
    # The place rung still pins the exact base — in the function (index 4)
    # and, under the 04-13 caller gate, at the env level on EVERY place
    # path including the grasp-free (flick) one.
    assert reward.potential(4, 0.0, 0.0) == 1.0
    # Every 2-arg caller is byte-identical (the pre-04-12 semantics).
    assert reward.potential(2, 0.05) == C.STAGE_POTENTIALS[2]
    assert reward.potential(3, 0.05) == C.STAGE_POTENTIALS[3]
    # The pure 3-arg path still pays the term at index 2/3 — the FLAG
    # semantics are the caller's (the env's) contract, never the pure
    # function's.
    assert reward.potential(2, 0.05, 0.10) == pytest.approx(
        C.STAGE_POTENTIALS[2] + C.CARRY_W * (1.0 - 0.10 / C.CARRY_POTENTIAL_SCALE_M),
        abs=1e-12,
    )
    assert reward.potential(3, 0.05, 0.10) == pytest.approx(
        C.STAGE_POTENTIALS[3] + C.CARRY_W * (1.0 - 0.10 / C.CARRY_POTENTIAL_SCALE_M),
        abs=1e-12,
    )
    # The frozen pins through the 04-13 fix (the call-site gate is the
    # ONLY change).
    assert C.CARRY_W == 0.225
    assert C.CARRY_POTENTIAL_SCALE_M == 0.15
    assert C.STAGE_POTENTIALS == (0.0, 0.15, 0.35, 0.60, 1.0)
    assert C.GRASP_CUBE_OFF_FLOOR_Z_M == 0.017
    assert C.GRASP_WINDOW_STEPS == 2
    assert C.GRASP_TRACK_TOL_M == 0.05


def test_04_12_carry_ceiling_guard_rows(monkeypatch):
    """The import-time guard rows (the 04-12 pre-agreement): the term's
    potential ceiling plus the existing stage potentials stays under the
    dense bound — the 04-09 max-potentials + APPROACH_W row EXTENDED with
    the term's ceiling. STAGE_POTENTIALS[3] + CARRY_W = 0.825 stays strictly
    below the place rung 1.0 (carrying the cube to the goal can never
    out-earn an actual place) and below the 2.0 dense ceiling
    (FULL_FLAGS_NO_PLACE_MAX_FRACTION x TERMINAL_PLACE_BONUS) the 2.5/6.0
    audit bounds are derived from; hovering still cannot out-earn a grasp
    (the term is gated at stage_index >= 2, so the best un-grasped Phi is
    unchanged at STAGE_POTENTIALS[1] + APPROACH_W = 0.30 <= 0.35)."""
    assert getattr(C, "CARRY_W", None) == 0.225
    assert getattr(C, "CARRY_POTENTIAL_SCALE_M", None) == 0.15

    # The carry guard: best un-placed Phi vs the place rung.
    unplaced_max = C.STAGE_POTENTIALS[3] + C.CARRY_W
    assert unplaced_max == pytest.approx(0.825)
    assert unplaced_max < C.STAGE_POTENTIALS[4] == 1.0, (
        "carrying the cube to the goal can never out-earn an actual place"
    )
    # ... and under the dense bound the audit bounds are derived from.
    dense_ceiling = C.FULL_FLAGS_NO_PLACE_MAX_FRACTION * C.TERMINAL_PLACE_BONUS
    assert dense_ceiling == pytest.approx(2.0)
    assert unplaced_max < dense_ceiling, (
        "the term's ceiling must stay under the dense bound (the 04-09 row "
        "extended with the carry ceiling)"
    )

    # Hovering still cannot out-earn a grasp — even with the cube AT the
    # goal, an un-grasped Phi never touches the term.
    assert reward.potential(1, 0.0, 0.0) == pytest.approx(C.STAGE_POTENTIALS[1] + C.APPROACH_W)
    assert reward.potential(1, 0.0, 0.0) < C.STAGE_POTENTIALS[2]
    # The worst-case grasp flip still strictly raises Phi: even at/beyond
    # the ramp clamp the post-grasp Phi is the grasp rung base alone, which
    # the (untouched) hover guard keeps above the best un-grasped Phi.
    assert reward.potential(2, 0.05, 0.20) == C.STAGE_POTENTIALS[2] == 0.35
    assert 0.35 > C.STAGE_POTENTIALS[1] + C.APPROACH_W == pytest.approx(0.30)

    # Fail-loud rows (T-02-02): a CARRY_W that breaches the place rung, a
    # non-positive scale, and a negative weight each fail _validate_constants
    # NAMING the violated constant.
    monkeypatch.setattr(C, "CARRY_W", 0.5, raising=False)
    with pytest.raises(ValueError, match="CARRY_W"):
        reward._validate_constants()
    monkeypatch.undo()

    monkeypatch.setattr(C, "CARRY_POTENTIAL_SCALE_M", 0.0, raising=False)
    with pytest.raises(ValueError, match="CARRY_POTENTIAL_SCALE_M"):
        reward._validate_constants()
    monkeypatch.undo()

    monkeypatch.setattr(C, "CARRY_W", -0.1, raising=False)
    with pytest.raises(ValueError, match="CARRY_W"):
        reward._validate_constants()
    monkeypatch.undo()

    # The valid pins must pass silently.
    reward._validate_constants()


def test_04_12_telescoping_and_negative_controls_under_the_term():
    """The potential-based form is untouched by the carry term
    (Ng/Harada/Russell invariance): the telescoping closed-form identity
    holds over a Phi series SHAPED by the term (a carry toward the goal, a
    retreat, a re-approach, then place — the approach-retreat
    negative-control shape repays everything it paid), and the un-grasped
    approach-retreat negative control nets nothing from the term at every
    distance (the pre-04-12 semantics are byte-identical below the grasp
    rung)."""
    assert getattr(C, "CARRY_W", None) == 0.225
    assert getattr(C, "CARRY_POTENTIAL_SCALE_M", None) == 0.15

    # A carry-shaped Phi series: approach rung, grasp rung, lift rung, the
    # carry ramp toward the goal, a mid-carry retreat (the cube slips back),
    # the re-approach, place.
    phis = [
        0.15,
        0.30,
        0.35,
        0.60,
        0.60 + 0.225 * (1 - 0.129 / 0.15),
        0.60 + 0.225 * (1 - 0.075 / 0.15),
        0.825,
        0.60 + 0.225 * (1 - 0.10 / 0.15),
        0.825,
        1.0,
        1.0,
    ]
    T = len(phis) - 1
    cumulative = 0.0
    for t in range(1, len(phis)):
        _, components = reward.compute(phis[t - 1], phis[t], False)
        cumulative += components["reward_shaping"]
    closed = C.REWARD_GAMMA * phis[T] - phis[0] + (C.REWARD_GAMMA - 1) * sum(phis[1:T])
    assert cumulative == pytest.approx(closed, abs=1e-9), (
        f"cumulative shaping {cumulative} != telescoping closed form {closed} "
        "— the carry term must remain potential-based"
    )

    # The approach-retreat negative control under the term: below the grasp
    # rung the goal distance NEVER enters Phi (an un-grasped retreat-reach
    # cycle cannot farm the term).
    for d in (0.0, 0.05, 0.129, 0.15, 0.30):
        assert reward.potential(1, 0.02, d) == reward.potential(1, 0.02), (
            f"potential(1, 0.02, {d}) must equal the 2-arg form — the term is "
            "gated at stage_index >= 2"
        )


# ---------------------------------------------------------------------------
# Fail-loudly validation (threat T-02-02)
# ---------------------------------------------------------------------------


def test_validation_rejects_invalid_constants(monkeypatch):
    """Every pinned invariant monkeypatched invalid and re-run raises
    ValueError NAMING the violated constant."""
    # non-monotone potentials
    monkeypatch.setattr(C, "STAGE_POTENTIALS", (0.0, 0.5, 0.3, 0.6, 1.0))
    with pytest.raises(ValueError, match="STAGE_POTENTIALS"):
        reward._validate_constants()
    monkeypatch.undo()

    # potentials not rooted at 0.0
    monkeypatch.setattr(C, "STAGE_POTENTIALS", (0.1, 0.15, 0.35, 0.60, 1.0))
    with pytest.raises(ValueError, match="STAGE_POTENTIALS"):
        reward._validate_constants()
    monkeypatch.undo()

    # hybrid guard: potentials[1] + APPROACH_W > potentials[2]
    monkeypatch.setattr(C, "APPROACH_W", 0.5)
    with pytest.raises(ValueError, match="APPROACH_W"):
        reward._validate_constants()
    monkeypatch.undo()

    # terminal below 10x max potential
    monkeypatch.setattr(C, "TERMINAL_PLACE_BONUS", 5.0)
    with pytest.raises(ValueError, match="TERMINAL_PLACE_BONUS"):
        reward._validate_constants()
    monkeypatch.undo()

    # gamma outside (0, 1)
    for bad_gamma in (0.0, 1.0, 1.5):
        monkeypatch.setattr(C, "REWARD_GAMMA", bad_gamma)
        with pytest.raises(ValueError, match="REWARD_GAMMA"):
            reward._validate_constants()
        monkeypatch.undo()

    # non-positive time penalty
    for bad_penalty in (0.0, -0.01):
        monkeypatch.setattr(C, "TIME_PENALTY", bad_penalty)
        with pytest.raises(ValueError, match="TIME_PENALTY"):
            reward._validate_constants()
        monkeypatch.undo()

    # audit fractions outside (0, 1)
    for knob in ("FULL_FLAGS_NO_PLACE_MAX_FRACTION", "AUDIT_DENSE_FRACTION"):
        for bad in (0.0, 1.0):
            monkeypatch.setattr(C, knob, bad)
            with pytest.raises(ValueError, match=knob):
                reward._validate_constants()
            monkeypatch.undo()

    # valid constants must pass silently
    reward._validate_constants()