"""Potential-based stage-gated reward (Phase 2, D-05/D-06/D-07).

Rationale: the dense term is potential-based shaping of the exact
gamma*Phi(s') - Phi(s) form, which provably preserves the optimal policy
(Ng, Harada & Russell, "Policy Invariance Under Reward Transformations",
ICML 1999) — any non-potential dense form admits MDPs where the shaped
optimum diverges. A small per-step time penalty encourages brevity, and a
one-time terminal place bonus (10x the total shapable potential, D-06)
dominates so dense reward can never accumulate significantly without a
stage flag advancing (success criterion 3).

Purity contract: floats in, floats + dict out — no mujoco, no env imports.
Constants are read from so100rob.constants at CALL time so the fail-loudly
validation is re-runnable under monkeypatch (threat T-02-02).
"""

from so100rob import constants as C


def _validate_constants() -> None:
    """Fail-loudly check of every pinned reward invariant (threat T-02-02).

    A silently-loosened constant (non-monotone potentials, a terminal bonus
    below 10x, a gamma drifting from the PPO discount) would break the
    policy-invariance guarantee or the criterion-3 bound without any test
    failure — so the module refuses to import until every invariant holds,
    naming the violated constant in the error.
    """
    potentials = tuple(C.STAGE_POTENTIALS)
    if not potentials or potentials[0] != 0.0:
        raise ValueError(
            f"STAGE_POTENTIALS must be non-empty and rooted at 0.0 (Phi(s_0)=0), got {potentials!r}"
        )
    for i in range(len(potentials) - 1):
        if potentials[i + 1] < potentials[i]:
            raise ValueError(
                f"STAGE_POTENTIALS must be monotone non-decreasing, got {potentials!r}"
            )
    if len(potentials) < 3:
        raise ValueError(
            f"STAGE_POTENTIALS needs at least 3 rungs for the hybrid guard, got {potentials!r}"
        )
    if C.APPROACH_W < 0:
        raise ValueError(f"APPROACH_W must be non-negative, got {C.APPROACH_W!r}")
    if C.APPROACH_POTENTIAL_SCALE_M <= 0:
        raise ValueError(
            f"APPROACH_POTENTIAL_SCALE_M must be positive, got {C.APPROACH_POTENTIAL_SCALE_M!r}"
        )
    # Hybrid guard (OQ-3): the best un-grasped Phi (approach rung + full
    # sub-term) must stay at or below the grasp rung — hovering near the
    # cube can never out-earn an actual grasp.
    if potentials[1] + C.APPROACH_W > potentials[2]:
        raise ValueError(
            f"APPROACH_W breaks the hybrid monotone guard: STAGE_POTENTIALS[1] "
            f"+ APPROACH_W ({potentials[1]} + {C.APPROACH_W}) must stay <= "
            f"STAGE_POTENTIALS[2] ({potentials[2]})"
        )
    # 04-12 carry-bridging guards (G-04-1 round three, the user's section-6
    # decision "4", 2026-11-29; the constants derived per the 04-09 pattern):
    # the carry sub-term joins Phi only while stage_index is 2 or 3 (grasped,
    # pre-place), so its ceiling sits on the best UN-PLACED rung.
    if C.CARRY_W < 0:
        raise ValueError(f"CARRY_W must be non-negative, got {C.CARRY_W!r}")
    if C.CARRY_POTENTIAL_SCALE_M <= 0:
        raise ValueError(
            f"CARRY_POTENTIAL_SCALE_M must be positive, got {C.CARRY_POTENTIAL_SCALE_M!r}"
        )
    # Carry guard 1: the best un-placed Phi (the lift rung + the full carry
    # term at the goal) must stay strictly below the place rung — carrying
    # the cube to the goal can never out-earn an actual place.
    unplaced_max = max(potentials[:-1]) + C.CARRY_W
    if unplaced_max >= potentials[-1]:
        raise ValueError(
            f"CARRY_W breaks the carry guard: max un-placed STAGE_POTENTIALS "
            f"+ CARRY_W ({max(potentials[:-1])} + {C.CARRY_W}) must stay < "
            f"the place rung STAGE_POTENTIALS[-1] ({potentials[-1]}) — "
            "carrying the cube to the goal can never out-earn an actual place"
        )
    # Carry guard 2: the same un-placed ceiling must stay under the dense
    # bound the 2.5/6.0 audit bounds are derived from — the term cannot
    # breach the no-success/success bound derivation.
    dense_bound = C.FULL_FLAGS_NO_PLACE_MAX_FRACTION * C.TERMINAL_PLACE_BONUS
    if unplaced_max >= dense_bound:
        raise ValueError(
            f"CARRY_W breaks the dense-bound guard: max un-placed "
            f"STAGE_POTENTIALS + CARRY_W ({unplaced_max}) must stay < the "
            f"dense bound FULL_FLAGS_NO_PLACE_MAX_FRACTION x "
            f"TERMINAL_PLACE_BONUS ({dense_bound})"
        )
    if C.TERMINAL_PLACE_BONUS < 10 * max(potentials):
        raise ValueError(
            f"TERMINAL_PLACE_BONUS ({C.TERMINAL_PLACE_BONUS}) must be >= 10x the "
            f"max potential ({max(potentials)}) — D-06 terminal dominance"
        )
    if not 0.0 < C.REWARD_GAMMA < 1.0:
        raise ValueError(
            f"REWARD_GAMMA must be in (0, 1) — it MUST equal the Phase 4 PPO "
            f"discount (Pitfall 1), got {C.REWARD_GAMMA!r}"
        )
    if C.TIME_PENALTY <= 0:
        raise ValueError(f"TIME_PENALTY must be positive, got {C.TIME_PENALTY!r}")
    for name in ("FULL_FLAGS_NO_PLACE_MAX_FRACTION", "AUDIT_DENSE_FRACTION"):
        value = getattr(C, name)
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {value!r}")


_validate_constants()  # fail loudly at import (T-02-02)


def potential(
    stage_index: int, approach_dist_m: float, goal_dist_m: float | None = None
) -> float:
    """Phi(s): the stage-indexed base potential plus the hybrid approach
    sub-term while stage_index < 2 (OQ-3 resolution), plus the 04-12
    carry-bridging sub-term on a 3-arg call at stage_index 2 or 3 (G-04-1
    round three, the user's section-6 decision "4", 2026-11-29; gate
    _doc.unblock_04_12).

    STAGE_POTENTIALS[stage_index]
      + APPROACH_W * (1 - clamp(d_approach / APPROACH_POTENTIAL_SCALE_M, 0, 1))
        for stage_index < 2 (the approach sub-term),
      + CARRY_W * (1 - clamp(d_goal / CARRY_POTENTIAL_SCALE_M, 0, 1))
        on a 3-arg call at stage_index 2 or 3 (the carry sub-term — the
        lift->place bridge).

    04-13 CR-01 fix-first pre-agreement (the user's recorded rider,
    2026-11-30; gate _doc.unblock_04_13 — this annotation SUPERSEDES the
    04-12 gate text, never rewrites it): the term's FLAG gate lives at
    the ENV CALL SITE — so100rob.envs.pick_place_env supplies the
    cube-to-goal XY distance ONLY while (grasp AND NOT place), so in the
    trained contract the term is active exactly while the cube is
    genuinely grasped and the episode has not placed; every grasp-free
    state (the flick lift, the tip-up push, the grasp-free place) and
    every place path reads the exact base at the env level. This pure
    function keeps the supplied-argument contract: a 3-arg call at index
    2 or 3 pays the term whatever the caller's flags (the 04-12
    'stage_index in (2, 3) == the grasp flag True' equivalence was FALSE
    — stage_index counts True flags and neither lift nor place conjoins
    grasp; 04-REVIEW.md CR-01), and the env is the only 3-arg caller.
    Residual (the 04-11 KNOWN LIMITATION, unchanged): a fooled-grasp
    tip-up push still sets the grasp flag and stays carry-reachable
    under any flag-expressible gate.

    The approach sub-term is bounded in [0, APPROACH_W] and the hybrid
    guard (validated at import) keeps it below the grasp rung. The carry
    sub-term is bounded in [0, CARRY_W], and the carry guards (validated
    at import) keep the best un-placed Phi strictly below the place rung
    and under the dense bound the audit bounds are derived from.
    goal_dist_m=None (a caller with no goal distance) leaves the carry
    term inactive — the pre-04-12 semantics of every two-argument call
    are byte-identical.
    """
    base = float(C.STAGE_POTENTIALS[stage_index])
    if stage_index < 2:
        clamped = min(max(float(approach_dist_m) / C.APPROACH_POTENTIAL_SCALE_M, 0.0), 1.0)
        return base + C.APPROACH_W * (1.0 - clamped)
    if stage_index <= 3 and goal_dist_m is not None:
        clamped = min(max(float(goal_dist_m) / C.CARRY_POTENTIAL_SCALE_M, 0.0), 1.0)
        return base + C.CARRY_W * (1.0 - clamped)
    return base


def compute(phi_prev: float, phi_next: float, first_place: bool) -> tuple[float, dict]:
    """One reward step (D-05/D-06/D-07).

    total = gamma*Phi(s') - Phi(s) - TIME_PENALTY, plus TERMINAL_PLACE_BONUS
    iff first_place (the env's one-shot latch supplies first_place — the
    bonus lands exactly once, on the terminated step). Returns
    (total, components) with components keys exactly reward_shaping /
    reward_time_penalty / reward_terminal so the audit and Phase 4's reward
    audit can attribute reward to stages without recomputation (D-07).
    """
    shaping = C.REWARD_GAMMA * float(phi_next) - float(phi_prev)
    terminal = C.TERMINAL_PLACE_BONUS if first_place else 0.0
    components = {
        "reward_shaping": shaping,
        "reward_time_penalty": -C.TIME_PENALTY,
        "reward_terminal": terminal,
    }
    total = shaping - C.TIME_PENALTY + terminal
    return total, components