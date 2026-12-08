"""CreditAdverseActionGate: registered model, reason catalog, prohibited-basis screening, Layer 2 and the two-phase commit."""
from __future__ import annotations

import hashlib
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from ramen_foundry.core import SqliteBlockStore, render_shadow_report
from ramen_foundry.fintech import (
    AdverseActionDecision,
    CreditAdverseActionGate,
    JournalError,
    JsonlDecisionJournal,
    MemoryDecisionJournal,
    NoticeIndeterminate,
    SqliteBankingLedger,
    verify_journal,
)
from ramen_foundry.fintech.banking_evidence import attribute_tokens, build_notice_policy
from tests.banking_fixtures import (
    ATTRIBUTION,
    CATALOG,
    MODEL,
    PROHIBITED,
    UNREGISTERED_MODEL,
    RecordingSink,
    make_banking_ledger,
    notice,
)
from tests.fintech_fixtures import RaisingClient, ScriptedClient
from tests.receipt_fixtures import sign_receipt

BUNDLE = "ramen__fintech_banking_invariance"


@dataclass
class Rig:
    gate: CreditAdverseActionGate
    ledger: SqliteBankingLedger
    client: Any
    sink: RecordingSink
    store: SqliteBlockStore
    journal: JsonlDecisionJournal

    def outcomes(self) -> list[tuple[str, str]]:
        return [(entry["event"], entry["outcome"]) for entry in self.journal.entries()]

    def blocks(self) -> list[dict[str, Any]]:
        buffer = io.StringIO()
        self.store.export_candidates(buffer)
        return [json.loads(line) for line in buffer.getvalue().splitlines()]

    def sent(self, index: int = 0) -> dict[str, Any]:
        return json.loads(self.client.calls[index])["arguments"]


def build(
    tmp_path: Path,
    *,
    client: Any = None,
    sink: RecordingSink | None = None,
    ledger: Any = None,
    ledger_options: dict[str, Any] | None = None,
    **options: Any,
) -> Rig:
    ledger = ledger or make_banking_ledger(tmp_path, **(ledger_options or {}))
    client = client if client is not None else ScriptedClient()
    sink = sink or RecordingSink()
    store = SqliteBlockStore(tmp_path / "blocks.db")
    journal = JsonlDecisionJournal(tmp_path / "journal.jsonl")
    options.setdefault("reason_catalog", CATALOG)
    options.setdefault("prohibited_attributes", PROHIBITED)
    gate = CreditAdverseActionGate(client=client, ledger=ledger, sink=sink, block_store=store, journal=journal, **options)
    return Rig(gate, ledger, client, sink, store, journal)


def hold_of(rig: Rig, **overrides: Any) -> AdverseActionDecision:
    before = (len(rig.client.calls), len(rig.sink.calls))
    decision = rig.gate.submit(notice(**overrides))
    assert decision.status == "BLOCKED_LOCAL" and decision.layer == 1 and not decision.executed
    assert (len(rig.client.calls), len(rig.sink.calls)) == before
    return decision


# -- the verified ALLOW path ---------------------------------------------------------------------


def test_a_verified_allow_issues_the_notice_with_the_receipt_and_records_it(tmp_path: Path) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(notice())
    assert isinstance(decision, AdverseActionDecision)
    assert decision.status == "EXECUTED" and decision.executed and decision.receipt_verified and decision.layer is None
    sent = json.loads(rig.client.calls[0])
    assert sent["tool"] == "issue_credit_adverse_action" and rig.client.kwargs[0]["bundle_ids"] == [BUNDLE]
    assert rig.sent() == {
        "application_id": "APP-1",
        "decision": "DENIED",
        "reg_b_reason_codes": ["LOW_BALANCE", "LONG_TERM"],
        "model_hash": MODEL,
        "shap_attribution_summary": ATTRIBUTION,
    }
    instruction = rig.sink.calls[0]
    assert instruction.receipt_id == decision.receipt_id and instruction.receipt_verdict == "ALLOW" and not instruction.shadow_override
    assert instruction.payload_hash == hashlib.sha256(rig.client.calls[0].encode()).hexdigest() == decision.payload_hash
    assert instruction.request.application_id == "APP-1" and set(instruction.receipt) == {"kid", "signature", "canonical_payload"}
    record = rig.ledger.get_notice("NOTICE-1")
    assert record is not None and record.status == "issued" and record.notice_ref == "NOTICE-REF-1" and record.receipt_id == decision.receipt_id
    assert record.reason_codes == ("LOW_BALANCE", "LONG_TERM") and decision.execution_ref == "NOTICE-REF-1"
    assert rig.outcomes() == [("authorized", "ALLOWED"), ("execution", "EXECUTED")] and verify_journal(rig.journal.path).ok
    assert rig.blocks() == []


def test_the_catalog_spelling_is_what_is_evaluated_and_matching_ignores_case_and_space(tmp_path: Path) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(notice(reg_b_reason_codes=[" low_balance ", "Long_Term"]))
    assert decision.status == "EXECUTED" and rig.sent()["reg_b_reason_codes"] == ["LOW_BALANCE", "LONG_TERM"]


def test_one_reason_and_exactly_the_limit_are_both_allowed(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(notice(request_id="ONE", reg_b_reason_codes=["LOW_BALANCE"])).status == "EXECUTED"
    four = rig.gate.submit(notice(request_id="FOUR", reg_b_reason_codes=list(CATALOG)))
    assert four.status == "EXECUTED" and len(rig.sent(1)["reg_b_reason_codes"]) == 4


# -- Layer 1 -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"reg_b_reason_codes": []}, "REASON_CODES_MISSING"),
        ({"reg_b_reason_codes": ["LOW_BALANCE", "LONG_TERM", "LIMITED_SAVINGS", "SHORT_HISTORY", "LOW_BALANCE"]}, "TOO_MANY_REASON_CODES"),
        ({"reg_b_reason_codes": ["GENERAL_CONCERNS"]}, "REASON_CODE_NOT_IN_CATALOG"),
        ({"reg_b_reason_codes": [""]}, "REASON_CODE_NOT_IN_CATALOG"),
        ({"reg_b_reason_codes": ["   "]}, "REASON_CODE_NOT_IN_CATALOG"),
        ({"reg_b_reason_codes": ["LOW_BALANCE", "GENERAL_CONCERNS"]}, "REASON_CODE_NOT_IN_CATALOG"),
        ({"reg_b_reason_codes": ["LOW_BALANCE", "low_balance"]}, "DUPLICATE_REASON_CODE"),
        ({"model_hash": UNREGISTERED_MODEL}, "UNKNOWN_MODEL"),
        ({"shap_attribution_summary": {**ATTRIBUTION, "zipCode": -0.1}}, "PROHIBITED_BASIS"),
        ({"shap_attribution_summary": {**ATTRIBUTION, "Applicant-Age": -0.1}}, "PROHIBITED_BASIS"),
        ({"shap_attribution_summary": {**ATTRIBUTION, "marital status": 0.0}}, "PROHIBITED_BASIS"),
        ({"shap_attribution_summary": {**ATTRIBUTION, "zipcode": -0.1}}, "PROHIBITED_BASIS"),  # the same name spelled without a separator
    ],
)
def test_layer_one_holds_make_no_call_and_issue_nothing(tmp_path: Path, overrides: dict[str, Any], code: str) -> None:
    rig = build(tmp_path)
    decision = hold_of(rig, **overrides)
    assert decision.findings == (code,)
    assert rig.ledger.get_notice("NOTICE-1") is None and rig.outcomes() == [("decision", "BLOCKED_L1")]
    assert code in {row["finding"] for row in rig.blocks()}


def test_a_prohibited_term_matches_whole_words_only(tmp_path: Path) -> None:
    rig = build(tmp_path)
    clean = {**ATTRIBUTION, "usage_pattern": -0.1, "message_count": -0.1, "agency_flag": -0.1}  # "age" appears inside these words, not as one
    assert rig.gate.submit(notice(shap_attribution_summary=clean)).status == "EXECUTED"


def test_a_prohibited_basis_in_a_reason_code_is_caught_when_the_caller_lists_it_in_the_catalog(tmp_path: Path) -> None:
    rig = build(tmp_path, reason_catalog=(*CATALOG, "AGE_OF_APPLICANT"))
    assert hold_of(rig, reg_b_reason_codes=["AGE_OF_APPLICANT"]).findings == ("PROHIBITED_BASIS",)


def test_the_limit_on_reasons_is_configurable(tmp_path: Path) -> None:
    rig = build(tmp_path, max_reasons=2)
    assert hold_of(rig, reg_b_reason_codes=["LOW_BALANCE", "LONG_TERM", "LIMITED_SAVINGS"]).findings == ("TOO_MANY_REASON_CODES",)
    assert rig.gate.submit(notice(request_id="TWO", reg_b_reason_codes=["LOW_BALANCE", "LONG_TERM"])).status == "EXECUTED"
    wide = build(tmp_path / "wide", max_reasons=5, reason_catalog=(*CATALOG, "FIFTH"))
    assert wide.gate.submit(notice(reg_b_reason_codes=[*CATALOG, "FIFTH"])).status == "EXECUTED"


def test_the_default_limit_is_four(tmp_path: Path) -> None:
    rig = build(tmp_path, reason_catalog=(*CATALOG, "FIFTH"))
    assert hold_of(rig, reg_b_reason_codes=[*CATALOG, "FIFTH"]).findings == ("TOO_MANY_REASON_CODES",)


def test_an_empty_prohibited_list_is_an_explicit_choice_that_screens_nothing(tmp_path: Path) -> None:
    rig = build(tmp_path, prohibited_attributes=())
    assert rig.gate.submit(notice(shap_attribution_summary={**ATTRIBUTION, "zip_code": -0.1})).status == "EXECUTED"


@pytest.mark.parametrize(
    ("ledger_options", "code"),
    [({"model": False}, "UNKNOWN_MODEL"), ({"synced": False}, "LEDGER_NOT_SEEDED")],
)
def test_a_ledger_that_is_not_ready_blocks(tmp_path: Path, ledger_options: dict[str, Any], code: str) -> None:
    assert hold_of(build(tmp_path, ledger_options=ledger_options)).findings == (code,)


def test_a_repeated_request_id_is_a_duplicate(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(notice()).status == "EXECUTED"
    assert rig.gate.submit(notice()).findings == ("DUPLICATE_REQUEST",) and len(rig.sink.calls) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"reg_b_reason_codes": "LOW_BALANCE"},
        {"reg_b_reason_codes": [1, 2]},
        {"reg_b_reason_codes": None},
        {"shap_attribution_summary": {}},
        {"shap_attribution_summary": {"balance": float("nan")}},
        {"shap_attribution_summary": {"balance": True}},
        {"shap_attribution_summary": {"balance": "high"}},
        {"shap_attribution_summary": {" ": 1.0}},
        {"shap_attribution_summary": ["balance"]},
        {"decision": " "},
        {"application_id": ""},
        {"model_hash": None},
        {"reg_b_reason_codes_extra": 1},
        {"protected_class": "x"},
    ],
)
def test_an_invalid_request_is_a_local_block_with_no_call(tmp_path: Path, overrides: dict[str, Any]) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(notice(**overrides))
    assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("INVALID_REQUEST",) and rig.client.calls == []


def test_a_missing_field_is_invalid(tmp_path: Path) -> None:
    rig = build(tmp_path)
    request = notice()
    del request["reg_b_reason_codes"]
    assert rig.gate.submit(request).findings == ("INVALID_REQUEST",)
    assert rig.gate.submit("nope").findings == ("INVALID_REQUEST",)  # type: ignore[arg-type]


# -- Layer 2 and fail-closed paths ---------------------------------------------------------------


def test_a_verified_live_block_stops_before_the_sink_and_is_recorded(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    decision = rig.gate.submit(notice())
    assert decision.status == "BLOCKED_LIVE" and decision.layer == 2 and decision.receipt_verified and decision.findings == ("RULE-1",)
    assert rig.sink.calls == [] and rig.ledger.get_notice("NOTICE-1") is None
    assert [(row["layer"], row["finding"], row["bundle_id"]) for row in rig.blocks()] == [(2, "RULE-1", BUNDLE)]
    entry = next(iter(rig.journal.entries()))
    assert entry["outcome"] == "BLOCKED_L2" and entry["component"] == "credit_adverse_action_gate"


def test_a_replayed_block_receipt_presented_as_allowed_is_refused(tmp_path: Path) -> None:
    class Replay(ScriptedClient):
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super().evaluate_compliance(input_text, **kwargs)
            verdict["allowed"] = True
            verdict["data"] = {"receipt": sign_receipt(input_text, verdict=0)}
            return verdict

    rig = build(tmp_path, client=Replay())
    assert rig.gate.submit(notice()).status == "BLOCKED_UNVERIFIED" and rig.sink.calls == []


def test_an_unavailable_evaluation_never_issues(tmp_path: Path) -> None:
    rig = build(tmp_path, client=RaisingClient())
    decision = rig.gate.submit(notice())
    assert decision.status == "UNAVAILABLE" and rig.sink.calls == [] and rig.ledger.get_notice("NOTICE-1") is None


def test_a_trial_receipt_is_not_authority_to_issue_unless_allowed(tmp_path: Path) -> None:
    refused = build(tmp_path / "a", client=ScriptedClient(receipt_id="trial_abc"))
    decision = refused.gate.submit(notice())
    assert decision.status == "BLOCKED_UNVERIFIED" and decision.findings == ("TRIAL_RECEIPT",) and refused.sink.calls == []
    allowed = build(tmp_path / "b", client=ScriptedClient(receipt_id="trial_abc"), allow_trial_receipts=True)
    assert allowed.gate.submit(notice()).status == "EXECUTED" and allowed.sink.calls[0].receipt_class == "trial"


# -- two-phase commit ----------------------------------------------------------------------------


def test_a_sink_that_raises_releases_the_notice_and_the_request_id_stays_used(tmp_path: Path) -> None:
    rig = build(tmp_path, sink=RecordingSink(error=RuntimeError("down")))
    decision = rig.gate.submit(notice())
    assert decision.status == "EXECUTION_FAILED" and not decision.executed
    record = rig.ledger.get_notice("NOTICE-1")
    assert record is not None and record.status == "void"
    rig.sink.error = None
    assert rig.gate.submit(notice(request_id="NOTICE-2")).status == "EXECUTED"
    assert ("execution", "EXECUTION_FAILED") in rig.outcomes()


@pytest.mark.parametrize("sink", [RecordingSink(error=NoticeIndeterminate("unknown")), RecordingSink(bad_result=True)])
def test_an_indeterminate_sink_leaves_the_notice_pending(tmp_path: Path, sink: RecordingSink) -> None:
    rig = build(tmp_path, sink=sink)
    decision = rig.gate.submit(notice())
    assert decision.status == "EXECUTION_INDETERMINATE" and not decision.executed
    record = rig.ledger.get_notice("NOTICE-1")
    assert record is not None and record.status == "pending"


def test_a_journal_that_cannot_be_written_stops_the_notice_and_releases_it(tmp_path: Path) -> None:
    class Broken(MemoryDecisionJournal):
        def append(self, fields: Any) -> dict[str, Any]:
            raise JournalError("disk full")

    ledger = make_banking_ledger(tmp_path)
    sink = RecordingSink()
    gate = CreditAdverseActionGate(
        client=ScriptedClient(), ledger=ledger, sink=sink, reason_catalog=CATALOG, prohibited_attributes=PROHIBITED, journal=Broken()
    )
    decision = gate.submit(notice())
    assert decision.status == "UNAVAILABLE" and decision.findings == ("JOURNAL_UNAVAILABLE",) and sink.calls == []
    record = ledger.get_notice("NOTICE-1")
    assert record is not None and record.status == "void"


def test_an_unreadable_ledger_stops_the_notice(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    rig = build(tmp_path, ledger=ledger)
    ledger.close()
    decision = rig.gate.submit(notice())
    assert decision.status == "UNAVAILABLE" and decision.findings == ("LEDGER_UNAVAILABLE",) and rig.sink.calls == []


# -- shadow mode ---------------------------------------------------------------------------------


def test_shadow_mode_lets_a_layer_one_hold_through_and_flags_it(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rig = build(tmp_path, shadow_mode=True)
    with caplog.at_level(logging.WARNING, logger="ramen_foundry.shadow"):
        decision = rig.gate.submit(notice(reg_b_reason_codes=["GENERAL_CONCERNS"]))
    assert decision.status == "SHADOW_EXECUTED" and decision.shadow_overridden and decision.findings == ("REASON_CODE_NOT_IN_CATALOG",)
    instruction = rig.sink.calls[0]
    assert instruction.shadow_override and instruction.receipt_id is None and instruction.receipt_verdict is None
    assert rig.client.calls == []
    record = rig.ledger.get_notice("NOTICE-1")
    assert record is not None and record.shadow_override and record.status == "issued"
    first = next(iter(rig.journal.entries()))
    assert first["outcome"] == "SHADOW_OBSERVED" and first["enforced"] is False and first["layer"] == 1
    assert "GENERAL_CONCERNS" not in "\n".join(item.getMessage() for item in caplog.records)


def test_shadow_mode_logs_a_verified_block_and_still_issues_with_the_flag(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False), shadow_mode=True)
    decision = rig.gate.submit(notice())
    assert decision.status == "SHADOW_EXECUTED" and decision.findings == ("RULE-1",)
    assert rig.sink.calls[0].receipt_verdict == "BLOCK" and rig.sink.calls[0].shadow_override
    assert [row["layer"] for row in rig.blocks()] == [2]


def test_shadow_mode_never_overrides_an_unregistered_model(tmp_path: Path) -> None:
    rig = build(tmp_path, shadow_mode=True)
    decision = rig.gate.submit(notice(model_hash=UNREGISTERED_MODEL))
    assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("UNKNOWN_MODEL",) and rig.sink.calls == []


# -- personal data -------------------------------------------------------------------------------


def test_the_journal_holds_digests_of_the_application_not_the_attribution_or_the_reasons(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    rig.gate.submit(notice(application_id="APP-PRIVATE-77"))
    exported = io.StringIO()
    rig.store.export_candidates(exported)
    report = render_shadow_report(rig.store, journal=rig.journal).markdown
    corpus = "\n".join((rig.journal.path.read_text(), exported.getvalue(), report))
    assert "APP-PRIVATE-77" not in corpus and "-0.66" not in corpus and "LOW_BALANCE" not in rig.journal.path.read_text()
    entry = next(iter(rig.journal.entries()))
    assert entry["subject"]["application_digest"] == hashlib.sha256(b"APP-PRIVATE-77").hexdigest() and entry["subject"]["reason_count"] == 2


# -- construction --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {"reason_catalog": ()},
        {"reason_catalog": "LOW_BALANCE"},
        {"reason_catalog": ("A", "a")},
        {"reason_catalog": ("A", " ")},
        {"reason_catalog": ("A", 1)},
        {"prohibited_attributes": "age"},
        {"prohibited_attributes": ("age", "")},
        {"prohibited_attributes": ("age", "!!")},
        {"prohibited_attributes": ("age", None)},
        {"max_reasons": 0},
        {"max_reasons": True},
        {"max_reasons": 2.5},
        {"max_stale_retries": -1},
        {"shadow_mode": "yes"},
    ],
)
def test_the_gate_refuses_an_unusable_configuration(tmp_path: Path, options: dict[str, Any]) -> None:
    arguments: dict[str, Any] = {"reason_catalog": CATALOG, "prohibited_attributes": PROHIBITED, **options}
    with pytest.raises(ValueError):
        CreditAdverseActionGate(client=ScriptedClient(), ledger=make_banking_ledger(tmp_path), sink=RecordingSink(), **arguments)


def test_the_catalog_and_the_prohibited_list_have_no_defaults(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    with pytest.raises(TypeError):
        CreditAdverseActionGate(client=ScriptedClient(), ledger=ledger, sink=RecordingSink())  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        CreditAdverseActionGate(client=ScriptedClient(), ledger=object(), sink=RecordingSink(), reason_catalog=CATALOG, prohibited_attributes=())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        CreditAdverseActionGate(client=ScriptedClient(), ledger=ledger, sink=object(), reason_catalog=CATALOG, prohibited_attributes=())  # type: ignore[arg-type]


def test_attribute_names_split_the_same_way_in_every_style() -> None:
    for text in ("zipCode", "zip_code", "ZIP-CODE", "zip code", "Zip.Code"):
        assert attribute_tokens(text) == ("zip", "code"), text
    assert attribute_tokens("age2") == ("age", "2") and attribute_tokens("!!") == ()
    policy = build_notice_policy(["A_B"], ["x y"])
    assert policy.max_reasons == 4 and policy.catalog == {"a_b": "A_B"} and policy.prohibited == (("x", "y"),)
