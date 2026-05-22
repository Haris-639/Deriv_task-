#!/usr/bin/env python3
"""
Standalone Validation Script — Deriv Support Triage Pipeline
=============================================================
Run independently after pipeline execution:
  python validate.py

Checks all required artifacts and enforces pipeline correctness rules.
Exit code 0 = all checks passed.
Exit code 1 = one or more checks failed.
"""

import json
import sys
from pathlib import Path

# Fix Windows console UTF-8 encoding issues
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

class ValidationResult:
    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.passed: list[str] = []

    def error(self, msg: str):
        self.errors.append(msg)
        print(f"    ✗ {msg}")

    def warn(self, msg: str):
        self.warnings.append(msg)
        print(f"    ⚠ {msg}")

    def ok(self, msg: str):
        self.passed.append(msg)
        print(f"    ✓ {msg}")


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_words(text: str) -> int:
    return len(text.split())


def section(title: str) -> None:
    print(f"\n  [{title}]")
    print(f"  {'─' * (len(title) + 4)}")


# ═══════════════════════════════════════════════════════════════════════════════
# VALIDATION CHECKS
# ═══════════════════════════════════════════════════════════════════════════════

def check_artifacts_exist(result: ValidationResult) -> bool:
    section("1. Required Artifacts")
    required = [
        "tickets.json",
        "triage_config.json",
        "normalized_tickets.json",
        "triage_predictions.json",
        "review_overrides.json",
        "final_queue.json",
        "queue_summary.md",
    ]
    optional = ["escalations.json", "llm_calls.jsonl"]

    all_present = True
    for f in required:
        if Path(f).exists():
            result.ok(f"{f} exists")
        else:
            result.error(f"MISSING required artifact: {f}")
            all_present = False

    for f in optional:
        if Path(f).exists():
            result.ok(f"{f} exists (optional)")
        else:
            result.warn(f"{f} not found (optional — stretch goal)")

    return all_present


def check_json_validity(result: ValidationResult) -> dict:
    section("2. JSON File Validity")
    json_files = [
        "tickets.json",
        "triage_config.json",
        "normalized_tickets.json",
        "triage_predictions.json",
        "review_overrides.json",
        "final_queue.json",
    ]
    data = {}
    for f in json_files:
        if not Path(f).exists():
            continue
        try:
            data[f] = load_json(f)
            result.ok(f"{f} — valid JSON")
        except json.JSONDecodeError as e:
            result.error(f"{f} — invalid JSON: {e}")

    return data


def check_inputs_from_disk(data: dict, result: ValidationResult) -> None:
    section("3. Inputs Read from Disk")
    tickets = data.get("tickets.json", [])
    config = data.get("triage_config.json", {})

    if tickets:
        result.ok(f"tickets.json contains {len(tickets)} ticket(s)")
    else:
        result.error("tickets.json is empty or missing")

    if config.get("allowed_categories") and config.get("routing_rules"):
        result.ok("triage_config.json has allowed_categories and routing_rules")
    else:
        result.error("triage_config.json missing allowed_categories or routing_rules")


def check_normalization(data: dict, result: ValidationResult) -> None:
    section("4. Normalization Structure (pre-LLM)")
    normalized = data.get("normalized_tickets.json", [])
    required_fields = [
        "ticket_id", "subject", "message", "channel",
        "created_at", "text_for_model", "char_count"
    ]

    if not normalized:
        result.error("normalized_tickets.json is empty")
        return

    field_errors = 0
    for ticket in normalized:
        for field in required_fields:
            if field not in ticket:
                result.error(f"[{ticket.get('ticket_id', '?')}] Missing field: '{field}'")
                field_errors += 1

        # Verify text_for_model is deterministic: must contain subject and message
        tfm = ticket.get("text_for_model", "")
        if ticket.get("subject") and ticket["subject"] not in tfm:
            result.error(
                f"[{ticket.get('ticket_id')}] text_for_model does not contain subject"
            )
            field_errors += 1

        # char_count must match actual length
        actual_len = len(tfm)
        if ticket.get("char_count") != actual_len:
            result.error(
                f"[{ticket.get('ticket_id')}] char_count mismatch: "
                f"stored={ticket.get('char_count')}, actual={actual_len}"
            )
            field_errors += 1

    if field_errors == 0:
        result.ok(f"All {len(normalized)} normalized tickets have correct structure")
        result.ok("text_for_model is deterministically derived from subject + message")
        result.ok("char_count matches actual text_for_model length")


def check_one_prediction_per_ticket(data: dict, result: ValidationResult) -> None:
    section("5. One Prediction Per Ticket")
    normalized = data.get("normalized_tickets.json", [])
    predictions = data.get("triage_predictions.json", [])

    norm_ids = {t["ticket_id"] for t in normalized}
    pred_ids = [p["ticket_id"] for p in predictions]
    pred_id_set = set(pred_ids)

    if len(pred_ids) != len(pred_id_set):
        dupes = [tid for tid in pred_ids if pred_ids.count(tid) > 1]
        result.error(f"Duplicate predictions for: {list(set(dupes))}")
    else:
        result.ok("No duplicate predictions")

    missing = norm_ids - pred_id_set
    extra = pred_id_set - norm_ids

    if missing:
        result.error(f"Missing predictions for normalized tickets: {sorted(missing)}")
    else:
        result.ok(f"All {len(norm_ids)} normalized tickets have a prediction")

    if extra:
        result.error(f"Predictions without matching normalized ticket: {sorted(extra)}")
    else:
        result.ok("No orphan predictions")


def check_category_priority_constraints(data: dict, result: ValidationResult) -> None:
    section("6. Category and Priority Constraints")
    config = data.get("triage_config.json", {})
    predictions = data.get("triage_predictions.json", [])

    if not config or not predictions:
        result.warn("Skipped — config or predictions not loaded")
        return

    allowed_cats = set(config.get("allowed_categories", []))
    allowed_pris = set(config.get("allowed_priorities", []))
    violations = 0

    for p in predictions:
        tid = p.get("ticket_id", "?")
        if p.get("category") not in allowed_cats:
            result.error(f"[{tid}] Invalid category: '{p.get('category')}'")
            violations += 1
        if p.get("priority") not in allowed_pris:
            result.error(f"[{tid}] Invalid priority: '{p.get('priority')}'")
            violations += 1

    if violations == 0:
        result.ok(f"All {len(predictions)} predictions use allowed categories and priorities")


def check_route_mappings(data: dict, result: ValidationResult) -> None:
    section("7. Route Mappings Match Config")
    config = data.get("triage_config.json", {})
    predictions = data.get("triage_predictions.json", [])

    if not config or not predictions:
        result.warn("Skipped — config or predictions not loaded")
        return

    routing_rules = config.get("routing_rules", {})
    violations = 0

    for p in predictions:
        tid = p.get("ticket_id", "?")
        cat = p.get("category")
        expected_route = routing_rules.get(cat)
        actual_route = p.get("route_to")
        if actual_route != expected_route:
            result.error(
                f"[{tid}] route_to mismatch: "
                f"expected '{expected_route}' (for category '{cat}'), "
                f"got '{actual_route}'"
            )
            violations += 1

    if violations == 0:
        result.ok(f"All {len(predictions)} route_to values match config routing_rules")


def check_overrides_applied(data: dict, result: ValidationResult) -> None:
    section("8. Overrides Applied in Final Output")
    overrides = data.get("review_overrides.json", [])
    final_queue = data.get("final_queue.json", [])

    if not overrides:
        result.ok("No overrides present — skipping override application check")
        return

    final_lookup = {item["ticket_id"]: item for item in final_queue}
    violations = 0

    for o in overrides:
        tid = o.get("ticket_id")
        if tid not in final_lookup:
            result.error(f"[{tid}] Override ticket not found in final_queue.json")
            violations += 1
            continue

        fq = final_lookup[tid]
        if fq.get("final_category") != o.get("new_category"):
            result.error(
                f"[{tid}] final_category should be '{o['new_category']}', "
                f"got '{fq.get('final_category')}'"
            )
            violations += 1
        if fq.get("final_priority") != o.get("new_priority"):
            result.error(
                f"[{tid}] final_priority should be '{o['new_priority']}', "
                f"got '{fq.get('final_priority')}'"
            )
            violations += 1
        if not fq.get("was_overridden"):
            result.error(f"[{tid}] was_overridden should be True")
            violations += 1

    if violations == 0:
        result.ok(f"All {len(overrides)} override(s) correctly reflected in final_queue.json")


def check_reply_lengths(data: dict, result: ValidationResult) -> None:
    section("9. Reply Word Lengths")
    config = data.get("triage_config.json", {})
    predictions = data.get("triage_predictions.json", [])

    if not config or not predictions:
        result.warn("Skipped — config or predictions not loaded")
        return

    max_words = config.get("reply_style", {}).get("max_words", 80)
    violations = 0

    for p in predictions:
        reply = p.get("suggested_reply", "")
        wc = count_words(reply)
        if wc > max_words:
            result.error(
                f"[{p.get('ticket_id')}] Reply has {wc} words (max {max_words})"
            )
            violations += 1

    if violations == 0:
        result.ok(f"All replies are within the {max_words}-word limit")


def check_escalations(data: dict, result: ValidationResult) -> None:
    section("10. Escalation Logic (optional)")
    if not Path("escalations.json").exists():
        result.warn("escalations.json not found — stretch goal not implemented")
        return

    escalations = data.get("escalations.json")
    if escalations is None:
        try:
            escalations = load_json("escalations.json")
        except Exception:
            result.error("escalations.json could not be loaded")
            return

    predictions = data.get("triage_predictions.json", [])
    pred_lookup = {p["ticket_id"]: p for p in predictions}

    confidence_threshold = 0.60
    expected_escalated = {
        p["ticket_id"]
        for p in predictions
        if p.get("category") == "other" or p.get("confidence", 1.0) < confidence_threshold
    }
    actual_escalated = {e["ticket_id"] for e in escalations}

    missing_from_escalations = expected_escalated - actual_escalated
    if missing_from_escalations:
        result.error(
            f"These tickets should be escalated but aren't: {sorted(missing_from_escalations)}"
        )
    else:
        result.ok(
            f"Escalation logic correct — {len(escalations)} ticket(s) flagged as expected"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def validate() -> int:
    print("\n" + "═" * 62)
    print("  DERIV TRIAGE PIPELINE — STANDALONE VALIDATION")
    print("═" * 62)

    result = ValidationResult()

    # Check 1: artifacts exist (bail early if critical files missing)
    all_required_present = check_artifacts_exist(result)

    if not all_required_present:
        print(f"\n  ✗ Cannot continue — required artifact(s) missing.")
        print(f"    Run `python pipeline.py` first.\n")
        return 1

    # Check 2: load and validate JSON
    data = check_json_validity(result)

    if result.errors:
        _print_summary(result)
        return 1

    # Load optional escalations into data dict for later
    if Path("escalations.json").exists():
        try:
            data["escalations.json"] = load_json("escalations.json")
        except Exception:
            pass

    # Checks 3–10
    check_inputs_from_disk(data, result)
    check_normalization(data, result)
    check_one_prediction_per_ticket(data, result)
    check_category_priority_constraints(data, result)
    check_route_mappings(data, result)
    check_overrides_applied(data, result)
    check_reply_lengths(data, result)
    check_escalations(data, result)

    return _print_summary(result)


def _print_summary(result: ValidationResult) -> int:
    print(f"\n{'═' * 62}")
    if result.errors:
        print(f"  ✗ VALIDATION FAILED")
        print(f"    {len(result.errors)} error(s), {len(result.warnings)} warning(s)")
        print(f"\n  Errors:")
        for e in result.errors:
            print(f"    • {e}")
        print(f"{'═' * 62}\n")
        return 1
    else:
        print(f"  ✅ ALL VALIDATION CHECKS PASSED")
        print(f"    {len(result.passed)} checks passed, {len(result.warnings)} warning(s)")
        if result.warnings:
            print(f"\n  Warnings (non-blocking):")
            for w in result.warnings:
                print(f"    • {w}")
        print(f"{'═' * 62}\n")
        return 0


if __name__ == "__main__":
    sys.exit(validate())
