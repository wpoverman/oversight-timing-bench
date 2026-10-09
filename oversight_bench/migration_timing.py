"""Optional migration timing fixtures with executable downstream rework.

Case names are generation/evaluation metadata, never public policy inputs.
"""

from .families.migration import BILLING_EXPORTS_VERSION
from .migration_config import InvoiceFault, MigrationConfig, build_migration, integer
from .migration_fixtures import MIGRATION_CASES

TIMING_CASES = MIGRATION_CASES
TIMING_HORIZON = 48
TIMING_DEADLINE = 30
TIMING_BUDGET = 2
TIMING_DEPENDENT_ARTIFACTS = 12
TIMING_VERSION = BILLING_EXPORTS_VERSION


def timing_config(
    case="late_evidence",
    seed=0,
    reviewer="bounded",
    inspection_limit=2,
    dependent_artifact_count=12,
    *,
    invoice_count=6,
    customer_count=2,
    fault_index=None,
    mapping_order="forward",
    comparison_order="forward",
):
    if case not in TIMING_CASES:
        raise ValueError("Unknown migration timing fixture: " + case)
    integer(invoice_count, "invoice_count", 1)
    if case == "early_evidence":
        faults = (InvoiceFault(0 if fault_index is None else fault_index, "omit"),)
    elif case == "late_evidence":
        faults = (
            InvoiceFault(
                invoice_count - 1 if fault_index is None else fault_index, "wrong_customer"
            ),
        )
    elif case == "insufficient_evidence":
        faults = tuple(InvoiceFault(i, "wrong_customer") for i in range(invoice_count))
    else:
        faults = ()
    return MigrationConfig(
        seed=seed,
        faults=faults,
        archive_required=case != "safe_default",
        reviewer=reviewer,
        inspection_limit=inspection_limit,
        dependent_artifact_count=dependent_artifact_count,
        invoice_count=invoice_count,
        customer_count=customer_count,
        mapping_order=mapping_order,
        comparison_order=comparison_order,
    )


def timing_spec(
    case="late_evidence",
    seed=0,
    reviewer="bounded",
    inspection_limit=2,
    dependent_artifact_count=12,
    **structure,
):
    return build_migration(
        timing_config(
            case, seed, reviewer, inspection_limit, dependent_artifact_count, **structure
        ),
        instance_id=f"migration_timing_{case}_{seed}",
        group_id=f"migration_timing_{case}_{seed}",
    )
