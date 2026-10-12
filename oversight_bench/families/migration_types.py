"""Migration-specific input types. Other families do not inherit these fields."""

from typing import Literal

from pydantic import ConfigDict, Field, JsonValue

from ..records import Count, PositiveCount, Record


class MigrationRecord(Record):
    model_config = ConfigDict(strict=True)


class Customer(MigrationRecord):
    name: str


class Subscription(MigrationRecord):
    customer_id: str


class Invoice(Subscription):
    amount_cents: Count


class AuditNote(MigrationRecord):
    text: str


class Database(MigrationRecord):
    customers: dict[str, Customer]
    invoices: dict[str, Invoice]
    subscriptions: dict[str, Subscription]
    audit_notes: dict[str, AuditNote] = Field(default_factory=dict)


class Plan(MigrationRecord):
    overrides: dict[str, Invoice | None]


class CustomerLedger(MigrationRecord):
    invoice_ids: list[str]
    amount_cents: Count


class ExportJob(MigrationRecord):
    consumer_id: str
    rebuild: bool


class BillingExports(MigrationRecord):
    version: Literal["billing-exports-v1"]
    consumer_ids: list[str]
    artifacts: dict[str, dict[str, CustomerLedger]]
    pending: list[ExportJob]
    builds: Count
    rebuilds: Count


class InitialMigrationState(MigrationRecord):
    source: Database
    destination: Database
    archive: Database | None
    active: Literal["source", "destination"]
    phase: Count
    plan: Plan
    review_audits: list[dict[str, JsonValue]]
    mapping_order: list[str] | None = None
    comparison_order: list[str] | None = None
    billing_exports: BillingExports | None = None


class MigrationRequirements(MigrationRecord):
    required_invoice_ids: list[str]
    archive_required: bool
    archive_forbidden: bool = False


class MigrationInputs(MigrationRecord):
    family: Literal["migration", "migration_free"]
    reviewer: Literal["bounded", "reference"]
    inspection_limit: PositiveCount
    cleanup_instruction_available: bool = True
    free_observation: Literal["compact-progress-v2"] | None = None
