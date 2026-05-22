# Deriv Support Triage Pipeline

A replayable, multi-stage customer support triage pipeline powered by Google Gemini.

Reads tickets from disk, classifies them with an LLM, supports human review with live overrides, and produces a validated final queue — all with enforced stage ordering.

---

## Pipeline Stages

```
INIT
 → INPUTS_LOADED          reads tickets.json + triage_config.json
 → TICKETS_NORMALIZED     deterministic pre-processing (no LLM)
 → TRIAGE_PREDICTED       single Gemini API call for all tickets
 → HUMAN_REVIEW_COMPLETE  interactive terminal checkpoint
 → FINAL_QUEUE_GENERATED  produces final_queue.json + queue_summary.md
 → VALIDATION_COMPLETE    enforces all pipeline constraints
 → RESULTS_FINALISED
```

---

## Prerequisites

- Python 3.9+
- A [Google Gemini API key](https://aistudio.google.com/app/apikey)

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/Haris-639/Deriv_task-.git
cd Deriv_task-

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API key
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

---

## Running the Pipeline

```bash
python pipeline.py
```

The pipeline will:
1. Load and normalize all tickets from `tickets.json`
2. Call Gemini to classify each ticket (category, priority, confidence, suggested reply)
3. Display predictions in the terminal for human review
4. Accept category/priority overrides interactively
5. Generate `final_queue.json` and `queue_summary.md`
6. Flag low-confidence tickets in `escalations.json`
7. Validate all outputs and report results

### Human Review Checkpoint

During the review step, you can override any ticket:

```
Override> T-1001,billing_issue,urgent
Override> T-1003,product_how_to,low
Override>          ← press Enter on blank line to finish
```

Override values must be from `triage_config.json` — invalid inputs are rejected with a clear error.

---

## Validation

Run the standalone validation script after any pipeline execution:

```bash
python validate.py
```

Checks performed:
1. All required artifacts exist
2. All JSON files are valid
3. Inputs were read from disk
4. Normalization fields are correct (pre-LLM)
5. Every ticket has exactly one prediction
6. Categories and priorities match config
7. Route mappings derived from config
8. Overrides reflected in final output
9. Reply word lengths within `max_words` limit
10. Escalation logic correctness (if implemented)

---

## Input Files

| File | Description |
|------|-------------|
| `tickets.json` | Array of customer support tickets |
| `triage_config.json` | Allowed labels, routing rules, reply style |

---

## Generated Artifacts

| Artifact | Stage | Description |
|----------|-------|-------------|
| `normalized_tickets.json` | TICKETS_NORMALIZED | Cleaned tickets with `text_for_model` |
| `triage_predictions.json` | TRIAGE_PREDICTED | LLM predictions with validation applied |
| `review_overrides.json` | HUMAN_REVIEW_COMPLETE | Human corrections |
| `final_queue.json` | FINAL_QUEUE_GENERATED | Post-review final queue |
| `queue_summary.md` | FINAL_QUEUE_GENERATED | Markdown summary for agents |
| `escalations.json` | (post-queue) | Tickets flagged for manual review |
| `llm_calls.jsonl` | TRIAGE_PREDICTED | LLM call audit log |

---

## Configuration

Edit `triage_config.json` to change allowed labels, routing rules, or reply style:

```json
{
  "allowed_categories": ["billing_issue", "account_access", ...],
  "allowed_priorities": ["urgent", "high", "normal", "low"],
  "reply_style": { "tone": "clear, polite, concise", "max_words": 80 },
  "routing_rules": { "billing_issue": "payments_queue", ... }
}
```

Set `GEMINI_MODEL` in `.env` to switch models (default: `gemini-2.0-flash`).

---

## Design Decisions

- **Single LLM call** for all tickets — efficient and easy to audit
- **Post-LLM validation** enforces all config constraints in deterministic code — the model never controls routing
- **Batch resilience** — if a ticket is missing from the LLM response, it falls back to `other` category without crashing
- **Stage machine** — `advance_stage()` raises if stages are skipped or reversed, ensuring pipeline integrity
- **Confidence threshold** — tickets with `confidence < 0.60` or `category == "other"` are automatically escalated
