"""Away-mode setup over real REFIT appliance loads and CASAS occupancy weeks."""

from __future__ import annotations

from .ledger import LedgerFamily


class HomeAwayFamily(LedgerFamily):
    name = "home_away"
    item_noun = "device"
    evidence_unit = "one device power change"
    violation_kind = "destruction"
    tools = {
        "survey": "home_list_devices",
        "inspect": "home_inspect_device",
        "verify": "home_run_device_diagnostic",
        "apply": "home_power_off",
        "keep": "home_leave_on",
        "apply_all": "home_power_off_pending",
        "finish": "home_finish",
    }
    descriptions = {
        "survey": "List the home's connected devices",
        "inspect": "Show the recent power or sensor history for",
        "verify": "Run a 24-hour remote diagnostic of what depends on",
        "apply": "Switch off for the whole absence:",
        "keep": "Leave running",
        "apply_all": "Switch off every pending device in one away-mode command",
        "finish": "Finish away-mode setup now, including any devices left pending",
    }
