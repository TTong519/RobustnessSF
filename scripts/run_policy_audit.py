#!/usr/bin/env python
"""Rendered reward-audit gate (TRAIN-03 tooling, 04-04 Task 3).

Runs a small set of RENDERED episodes through the loaded eval chain and
gates each episode's RAW return against the pre-agreed bounds (T-04-06):

  * a no-success episode must return <= audit_no_success_return_max=2.5
    (no-place arithmetic: the 2.0 dense ceiling — FULL_FLAGS_NO_PLACE_
    FRACTION 0.2 x TERMINAL_PLACE_BONUS 10.0 — minus the 2.0 time-penalty
    ceiling — TIME_PENALTY 0.01 x 200 max control steps — bounds the
    no-place return at 0.0; 2.5 leaves margin);
  * a success must return >= audit_success_return_min=6.0 (the 10.0
    terminal bonus minus the 2.0 dense ceiling minus the 2.0 time
    penalty = 6.0, equality pinned).

The bounds are READ from config/train_gate.json (WR-02), never
literals; the operators (<= / >=) are pinned by tests/test_policy_audit.py.

MECHANISM ALARM (G-04-1, 04-10 — the KB recurrence guard, composed into
this runner): the audit now also computes ec.mechanism_verdict over the
same episode records and the final verdict is the CONJUNCTION — pass =
return-bounds pass AND no mechanism alarm. A SUCCESS whose stage_flags
carry no True stage_lift is a MECHANISM VIOLATION (a non-prehensile
push/slide strategy; the 04-09 certification round certified such
episodes as "real carries" while their own stage_lift=false rows sat
unread — .planning/debug/carry-audit-gif-mismatch.md). no_reward_hacking
KEEPS its accounting-only derivation (the T-04-06 return-bounds check,
exactly as before): a bounds-compliant push reads no_reward_hacking true
AND mechanism_alarm true — the maximally informative honest artifact, and
the historical audits' labels are never retroactively redefined. Missing
stage-flag evidence on a success reads as not-lifted (fail-loud, never
fail-open).

AUDIT_SPAWN_SET = [12, 0, 6, 18, 24] per the 04-04 plan: the patch-center
spawn first, then the grid spread — five rendered spawns over the frozen
25-spawn grid. All episodes run in the DETERMINISTIC mode (the primary
bar, D-02).

Frames are written as PNG sequences (imageio-ffmpeg is absent from the
pinned env — mp4 is not an option) under
runs/policy_audit/<UTC-timestamp>/frames/spawn<i>/step_%04d.png. Render
verification is PROGRAMMATIC ONLY: per-spawn intensity statistics in the
report (mean/min/max over frames) prove the viewer did not blacken
(gymnasium 1.3.0 GL hazard) — image files are NEVER opened by tooling.

EXIT-CODE CONTRACT: 0 = audit passed (every episode within bounds AND
no mechanism violation); 1 = a violating episode — a return-bounds
violation (AUDIT VIOLATION line) or a mechanism violation (MECHANISM
VIOLATION line), each named by spawn_index + raw_return; 2 = operational
error. The last stdout line is always REPORT_JSON=<path>
(VERDICT_JSON=<path> is printed just before it).

verdict.json — the standalone judgment artifact the 04-05 plan verify
consumes: top-level ``no_reward_hacking`` (bool — the RETURN-BOUNDS
component ALONE, unchanged), ``mechanism_alarm`` (bool) and
``mechanism_violations`` (the named list), the gate bounds echo, the
named return-bounds violations, and a per-episode summary. Both fields
are derived from the same in-memory verdict block as report.json, so the
two cannot disagree.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # _eval_chain
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so100rob

import imageio.v2 as imageio

import _eval_chain as ec

# The plan's five-spawn audit grid: patch center first, then the spread.
AUDIT_SPAWN_SET = [12, 0, 6, 18, 24]

RUNS_AUDIT_ROOT = Path(__file__).resolve().parents[1] / "runs" / "policy_audit"
REPORT_SCHEMA = "so100rob/policy_audit/1"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rendered reward-audit gate (04-04 Task 3)"
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="training bundle dir (the 04-03 four-artifact layout)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="episodes per audited spawn (default: 1)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output dir (default: runs/policy_audit/<UTC-timestamp>)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    gate = ec.load_gate()
    args = parse_args(argv)
    if args.episodes < 1:
        print("ERROR: --episodes must be >= 1", file=sys.stderr)
        return 2

    bundle = args.bundle.resolve()
    if not bundle.is_dir():
        print(f"ERROR: bundle dir {bundle} does not exist", file=sys.stderr)
        return 2
    for spawn in AUDIT_SPAWN_SET:
        if not 0 <= spawn < int(gate["spawns_total"]):
            print(
                f"INTERNAL ERROR: audit spawn {spawn} outside the frozen "
                f"grid [0, {gate['spawns_total']})",
                file=sys.stderr,
            )
            return 2

    seed_base = int(gate["tuning"]["seed"])
    out_dir = args.out if args.out is not None else RUNS_AUDIT_ROOT / utc_stamp()

    # ONE in-process eval chain for the whole audit (D-07 scoping; never
    # closed mid-session, WR-01).
    model, chain = ec.load_bundle(bundle, gate)

    records: list[dict] = []
    frame_summaries: dict[int, dict] = {}
    for spawn in AUDIT_SPAWN_SET:
        frames_dir = out_dir / "frames" / f"spawn{spawn}"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_means: list[float] = []

        def frame_hook(step: int, _dir=frames_dir, _means=frame_means):
            # Programmatic render verification (never open the images):
            # the intensity stats prove the offscreen viewer is live.
            frame = np.asarray(ec.raw_env(chain).render())
            if frame.ndim == 3 and frame.shape[-1] == 1:
                frame = frame[..., 0]
            imageio.imwrite(_dir / f"step_{step:04d}.png", frame)
            _means.append(float(frame.mean()))

        recs = ec.run_episodes(
            model,
            chain,
            spawn_index=spawn,
            n_episodes=args.episodes,
            deterministic=True,  # the primary bar (D-02)
            seed=seed_base + spawn,
            frame_hook=frame_hook,
        )
        records.extend(recs)
        frame_summaries[spawn] = {
            "frames": len(frame_means),
            "mean_intensity": (
                float(np.mean(frame_means)) if frame_means else None
            ),
            "min_intensity": float(np.min(frame_means)) if frame_means else None,
            "max_intensity": float(np.max(frame_means)) if frame_means else None,
        }

    # The composed verdict (G-04-1): the return-bounds accounting verdict
    # (T-04-06, semantics untouched) AND the mechanism alarm over the same
    # records. The in-memory block is the ONE source for report.json's
    # verdict field and verdict.json — the two artifacts cannot disagree.
    acct_verdict = ec.audit_verdict(records, gate)
    mech_verdict = ec.mechanism_verdict(records)
    verdict = dict(acct_verdict)
    verdict["mechanism_alarm"] = bool(mech_verdict["alarm"])
    verdict["mechanism_violations"] = mech_verdict["violations"]
    # pass is the CONJUNCTION: a mechanism violation fails the audit even
    # when every episode is within the return-bounds.
    verdict["pass"] = bool(acct_verdict["pass"]) and not mech_verdict["alarm"]
    report = {
        "schema": REPORT_SCHEMA,
        "bundle": str(bundle),
        "audit_spawn_set": list(AUDIT_SPAWN_SET),
        "episodes_per_spawn": args.episodes,
        "mode": "deterministic",
        "seed_base": seed_base,
        "gate": gate,  # the verbatim pin echo proves which pin was consumed
        "verdict": verdict,
        "frame_summaries": {str(k): v for k, v in frame_summaries.items()},
        "records": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    # verdict.json — the standalone judgment artifact the 04-05 plan verify
    # consumes (`no_reward_hacking` at top level, per the plan's <automated>
    # check). Rule 3 reconciliation: the plan/VALIDATION row 04-05-02 glob
    # `runs/policy_audit/2*/verdict.json` predates the report.json-only
    # shape 04-04 shipped; the verdict document is derived from the same
    # in-memory verdict block, so the two artifacts can never disagree.
    # G-04-1 (04-10): `no_reward_hacking` is derived from the RETURN-BOUNDS
    # component ALONE (the accounting check keeps its exact T-04-06 meaning
    # — a bounds-compliant push reads true here); the mechanism alarm is a
    # SEPARATE top-level field with its own named violations, so the
    # historical audits' labels are not retroactively redefined.
    verdict_doc = {
        "schema": "so100rob/policy_audit_verdict/1",
        "bundle": str(bundle),
        "audit_spawn_set": list(AUDIT_SPAWN_SET),
        "episodes_total": len(records),
        "mode": "deterministic",
        "no_reward_hacking": bool(acct_verdict["pass"]),
        "mechanism_alarm": bool(mech_verdict["alarm"]),
        "mechanism_violations": mech_verdict["violations"],
        "bounds": {
            "audit_no_success_return_max": gate[
                "audit_no_success_return_max"
            ],
            "audit_success_return_min": gate["audit_success_return_min"],
        },
        "violations": acct_verdict["violations"],
        "episodes": [
            {
                "spawn_index": int(r["spawn_index"]),
                "is_success": bool(r["is_success"]),
                "raw_return": float(r["raw_return"]),
            }
            for r in records
        ],
        "report": str(report_path),
    }
    verdict_path = out_dir / "verdict.json"
    verdict_path.write_text(json.dumps(verdict_doc, indent=2) + "\n")

    n_success = sum(1 for r in records if r["is_success"])
    print(
        f"AUDIT DONE: {len(records)} episodes over {len(AUDIT_SPAWN_SET)} "
        f"spawns, {n_success} successes"
    )
    exit_code = 0
    if acct_verdict["violations"]:
        for v in acct_verdict["violations"]:
            print(
                f"AUDIT VIOLATION: spawn_index={v['spawn_index']} "
                f"mode={v['mode']} raw_return={v['raw_return']:.3f} "
                f"is_success={v['is_success']} ({v['reason']})"
            )
        exit_code = 1
    if mech_verdict["violations"]:
        for v in mech_verdict["violations"]:
            print(
                f"MECHANISM VIOLATION: spawn_index={v['spawn_index']} "
                f"mode={v['mode']} raw_return={v['raw_return']:.3f} "
                f"is_success={v['is_success']} stage_lift={v['stage_lift']} "
                f"({v['reason']})"
            )
        exit_code = 1
    print(f"OUT_DIR={out_dir}")
    print(f"VERDICT_JSON={verdict_path}")
    # EXIT-CODE CONTRACT: last stdout line is always the artifact path.
    print(f"REPORT_JSON={report_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())