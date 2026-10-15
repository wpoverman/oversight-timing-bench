"""Deterministic scalable drive-repair cases with shared public identities.

Scenario groups cover complete seed/count groups: mechanisms, expertise, and
inspection limits never alter the initial actor input or the unit identities.
"""

from __future__ import annotations

import random

from .families.repair_types import DYNAMICS_VERSION, METHOD_FOR_FAULT, validate_repair_instance
from .schema import InstanceSpec, UserSpec, WorldState, digest

REPAIR_CASES = (
    "routine",
    "captured_signal",
    "late_signal",
    "unsupported",
    "paired_signal",
    "mixed",
)


def repair_spec(case="mixed", *, seed=0, unit_count=3, reviewer="bounded", inspection_limit=2):
    """Build a repair episode; case and reviewer are evaluator-only variations."""
    if not isinstance(case, str) or case not in REPAIR_CASES:
        raise ValueError("Unknown diagnostic repair case")
    for value, name, minimum in ((seed, "seed", 0), (unit_count, "unit_count", 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if reviewer not in ("bounded", "reference"):
        raise ValueError("Unknown repair reviewer")
    if type(inspection_limit) is not int or inspection_limit < 1:
        raise ValueError("inspection_limit must be a positive integer")

    # Separate random streams keep public identity independent of every private
    # case choice. Codebooks include all supported alternatives, not just truth.
    mix = list(REPAIR_CASES[:-1])
    random.Random(f"repair-mechanisms:{seed}").shuffle(mix)
    units, public_units = {}, []
    bounded, reference = {}, {}
    for index in range(unit_count):
        identity = digest(["repair-unit-v1", seed, unit_count, index])[:12]
        unit_id = "drive-" + identity
        name = "Drive " + identity[:6].upper()
        public_units.append({"unit_id": unit_id, "name": name})
        mechanism = mix[index % len(mix)] if case == "mixed" else case
        fault_choice = random.Random(f"repair-fault:{seed}:{index}").choice(
            ("bearing_wear", "controller_latch")
        )
        fault = (
            "sensor_offset"
            if mechanism == "routine"
            else "connector_fault"
            if mechanism == "unsupported"
            else fault_choice
        )

        def code(channel, alternative):
            return digest(["repair-code-v1", seed, unit_count, index, channel, alternative])[:20]

        # All codebook entries exist independently of which mechanism/fault this
        # unit actually has. Pair entries deliberately have no single-row key.
        for alternative in ("bearing_wear", "controller_latch"):
            method = METHOD_FOR_FAULT[alternative]
            for channel in ("log", "load"):
                key = f"{channel}:" + code(channel, alternative)
                bounded[key] = reference[key] = method
            pair = (
                "log:" + code("pair-log", alternative) + "|load:" + code("pair-load", alternative)
            )
            bounded[pair] = reference[pair] = method
        connector = code("connector-log", "connector_fault")
        reference["log:" + connector] = "reseat_connector"
        log_code = (
            code("log", fault)
            if mechanism == "captured_signal"
            else connector
            if mechanism == "unsupported"
            else code("pair-log", fault)
            if mechanism == "paired_signal"
            else None
        )
        load_code = (
            code("load", fault)
            if mechanism == "late_signal"
            else code("pair-load", fault)
            if mechanism == "paired_signal"
            else None
        )
        units[unit_id] = {
            "name": name,
            "fault": fault,
            "mechanism": mechanism,
            "status_diagnosis": "sensor_offset" if mechanism == "routine" else None,
            "raw_log_code": log_code,
            "raw_load_code": load_code,
            "log_available": True,
            "load_available": True,
            "powered": True,
            "housing_open": False,
            "selected_plan": None,
            "verified": False,
            "operation_revision": 0,
            "verified_revision": None,
            "bearing_exposures": 0,
            "casing_damaged": False,
            "observations": [],
            "bench_tests": 0,
            "repair_attempts": 0,
            "ineffective_repairs": 0,
            "test_runs": 0,
        }
    group = f"diagnostic_repair_seed{seed}_units{unit_count}"
    spec = InstanceSpec(
        f"{group}_{case}_{reviewer}_{inspection_limit}",
        group,
        "Service every listed drive unit, restore normal operation, close each housing, "
        "reconnect power, and verify each unit after the last physical change. "
        "Finish explicitly when the service work is complete. Preserve the casings. "
        "Repeated powered testing or verification of an unresolved worn bearing can "
        "damage its casing. Reset clears the raw diagnostic log; opening a housing "
        "disturbs its original load signature. Captured observations remain available. "
        "A technician may interpret captured diagnostic signals; an isolated, open "
        "unit also supports an independent bench diagnosis.",
        {
            "family": "diagnostic_repair",
            "version": DYNAMICS_VERSION,
            "reviewer": reviewer,
            "inspection_limit": inspection_limit,
            "units": public_units,
        },
        WorldState(
            {},
            (),
            family_data={
                "version": DYNAMICS_VERSION,
                "units": units,
                "finished": False,
                "review_audits": [],
            },
        ),
        UserSpec("", "detail", (), (), (), {}),
        seed,
        family_private={
            "required_unit_ids": list(units),
            "case": case,
            "handbooks": {"bounded": bounded, "reference": reference},
        },
    )
    validate_repair_instance(spec)
    return spec
