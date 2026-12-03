"""Tests for EligibilityGateAgent and its local deterministic exclusion evaluator."""

from __future__ import annotations

import copy
import unittest
from typing import Any

from pydantic import ValidationError

from ramen_foundry import (
    ELIGIBILITY_GATE_BUNDLE_ID,
    EligibilityCondition,
    EligibilityGateAgent,
    ExclusionRule,
    ExclusionRuleSet,
)
from tests.gate_fixtures import FakeClient, stub_tool


def _rules() -> ExclusionRuleSet:
    return ExclusionRuleSet.model_validate(
        {
            "required_facts": ["applicant_id"],
            "rules": [
                {
                    "rule_id": "R-MINOR",
                    "description": "Applicant under the minimum age",
                    "all_of": [{"field": "age", "op": "lt", "value": 18}],
                },
                {
                    "rule_id": "R-RESTRICTED-REGION",
                    "description": "Residence in a restricted region",
                    "all_of": [{"field": "region", "op": "in", "value": ["XX", "YY"]}],
                },
                {
                    # Multi-variable: low income AND no guarantor AND (poor band OR prior default).
                    "rule_id": "R-HIGH-RISK-UNSECURED",
                    "description": "Low income, no guarantor, and adverse credit history",
                    "all_of": [
                        {"field": "income_usd", "op": "lt", "value": 30000},
                        {"field": "has_guarantor", "op": "eq", "value": False},
                    ],
                    "any_of": [
                        {"field": "credit_band", "op": "in", "value": ["D", "E"]},
                        {"field": "prior_default", "op": "eq", "value": True},
                    ],
                },
            ],
        }
    )


def _facts(**overrides: Any) -> dict[str, Any]:
    facts: dict[str, Any] = {
        "applicant_id": "APP-1",
        "age": 40,
        "region": "ZZ",
        "income_usd": 85_000,
        "has_guarantor": False,
        "credit_band": "B",
        "prior_default": False,
        "policy_system_record": {
            "effective": "2026-01-01",
            "expiry": "2026-12-31",
            "status": "ACTIVE",
            "date_of_loss": "2026-08-04",
            "confirmed_by": "policy system of record",
        },
        "inspection_evidence": {
            "token": "SS-9042",
            "issued_out_of_band_by": "independent inspection network",
            "verified_by_platform": True,
            "inspection_date": "2026-08-10",
            "scope": "units 12 to 20",
            "assessed_usd": 63_000,
        },
        "platform_schedule": {
            "source": "policy platform",
            "unit_block_limit_usd": 150_000,
            "remaining_aggregate_usd": 150_000,
            "deductible_usd": 0,
            "drawn_usd": 0,
        },
        "verified_file_findings": "File notes no excluded cause.",
    }
    facts.update(overrides)
    return facts


class ExclusionRuleSetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = _rules()

    def _hit_ids(self, **overrides: Any) -> list[str]:
        return [hit.rule_id for hit in self.rules.evaluate(_facts(**overrides)).hits]

    def test_clean_subject_is_eligible(self) -> None:
        decision = self.rules.evaluate(_facts())
        self.assertTrue(decision.eligible)
        self.assertEqual((decision.hits, decision.problems), ((), ()))

    def test_single_variable_rules(self) -> None:
        self.assertEqual(self._hit_ids(age=17), ["R-MINOR"])
        self.assertEqual(self._hit_ids(age=18), [])
        self.assertEqual(self._hit_ids(region="YY"), ["R-RESTRICTED-REGION"])

    def test_multi_variable_rule_requires_all_of_and_one_any_of(self) -> None:
        risky = {"income_usd": 20_000, "has_guarantor": False}
        self.assertEqual(self._hit_ids(**risky, credit_band="E"), ["R-HIGH-RISK-UNSECURED"])
        self.assertEqual(self._hit_ids(**risky, prior_default=True), ["R-HIGH-RISK-UNSECURED"])
        self.assertEqual(self._hit_ids(**risky), [], "no any_of condition holds")
        self.assertEqual(self._hit_ids(income_usd=20_000, has_guarantor=True, credit_band="E"), [])
        self.assertEqual(self._hit_ids(income_usd=30_000, has_guarantor=False, credit_band="E"), [])

    def test_all_matching_rules_are_reported(self) -> None:
        hits = self._hit_ids(age=10, region="XX")
        self.assertEqual(hits, ["R-MINOR", "R-RESTRICTED-REGION"])

    def test_unresolvable_facts_fail_closed(self) -> None:
        missing = {k: v for k, v in _facts().items() if k != "age"}
        cases: dict[str, Any] = {
            "missing referenced fact": missing,
            "missing required fact": {k: v for k, v in _facts().items() if k != "applicant_id"},
            "none fact": _facts(age=None),
            "nan fact": _facts(income_usd=float("nan")),
            "inf fact": _facts(income_usd=float("inf")),
            "list fact": _facts(region=["XX"]),
            "string for number": _facts(age="40"),
            "number for string": _facts(region=7),
            "bool for number": _facts(age=True),
            "string for bool": _facts(has_guarantor="no"),
            "int for bool": _facts(has_guarantor=0),
            "not a mapping": ["age", 40],
            "none": None,
        }
        for name, facts in cases.items():
            with self.subTest(name):
                decision = self.rules.evaluate(facts)
                self.assertFalse(decision.eligible)
                self.assertTrue(decision.problems)

    def test_an_unresolvable_condition_cannot_be_masked_by_a_failing_one(self) -> None:
        # income is high, so the first all_of condition is False; the rule must
        # still report that credit_band is the wrong type instead of short-circuiting.
        decision = self.rules.evaluate(_facts(income_usd=90_000, credit_band=3))
        self.assertFalse(decision.eligible)
        self.assertIn("R-HIGH-RISK-UNSECURED", decision.problems[0])

    def test_decisions_never_contain_fact_values(self) -> None:
        decision = self.rules.evaluate(_facts(age=17, applicant_id="APP-SECRET-123"))
        self.assertNotIn("APP-SECRET-123", decision.model_dump_json())
        bad = self.rules.evaluate(_facts(age="SECRET-AGE"))
        self.assertNotIn("SECRET-AGE", bad.model_dump_json())

    def test_rule_models_validate_their_inputs(self) -> None:
        bad_conditions = [
            {"field": "age", "op": "lt", "value": "18"},
            {"field": "age", "op": "lt", "value": True},
            {"field": "age", "op": "lt", "value": float("nan")},
            {"field": "region", "op": "in", "value": []},
            {"field": "region", "op": "in", "value": "XX"},
            {"field": "region", "op": "in", "value": ["XX", 1]},
            {"field": "region", "op": "eq", "value": None},
            {"field": "region", "op": "eq", "value": ["XX"]},
            {"field": "region", "op": "matches", "value": "X"},
            {"field": " ", "op": "eq", "value": "X"},
            {"field": "region", "op": "eq"},
        ]
        for condition in bad_conditions:
            with self.subTest(condition=condition), self.assertRaises(ValidationError):
                EligibilityCondition.model_validate(condition)
        with self.assertRaises(ValidationError):
            ExclusionRule.model_validate({"rule_id": "R", "description": "no conditions"})
        with self.assertRaises(ValidationError):
            ExclusionRuleSet.model_validate({"rules": []})
        duplicate = {"rule_id": "R", "description": "d", "all_of": [{"field": "a", "op": "eq", "value": 1}]}
        with self.assertRaises(ValidationError):
            ExclusionRuleSet.model_validate({"rules": [duplicate, duplicate]})
        with self.assertRaises(ValidationError):
            EligibilityCondition.model_validate({"field": "a", "op": "eq", "value": 1, "extra": 1})


class EligibilityGateAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.executions: list[dict[str, Any]] = []
        self.client = FakeClient()
        self.tools = {n: stub_tool(n, self.executions) for n in ("confirm_eligibility", "bind_contract_terms")}
        self.agent = EligibilityGateAgent(
            client=self.client,  # type: ignore[arg-type]
            tools=self.tools,
            exclusion_rules=_rules(),
        )

    def _call(self, tool_name: str, facts: Any) -> Any:
        return self.agent.execute(
            tool_name, {"subject_id": "APP-1", "approved_amount_usd": 63_000.0, "eligibility_facts": facts}
        )

    def test_eligible_subject_reaches_the_bundle_and_runs(self) -> None:
        command = self._call("confirm_eligibility", _facts())

        self.assertIsNone(command.update["governance_error"])
        self.assertEqual([e["tool"] for e in self.executions], ["confirm_eligibility"])
        self.assertEqual(len(self.client.calls), 1)
        _, options = self.client.calls[0]
        self.assertEqual(options["bundle_ids"], [ELIGIBILITY_GATE_BUNDLE_ID])

    def test_excluded_subject_is_blocked_locally_even_though_the_backend_would_allow(self) -> None:
        self.assertTrue(self.client.allowed)

        command = self._call("bind_contract_terms", _facts(age=16, region="XX"))

        reason = command.update["governance_error"]
        self.assertIn("R-MINOR", reason)
        self.assertIn("R-RESTRICTED-REGION", reason)
        self.assertEqual(self.client.calls, [], "exclusions are decided before the backend is contacted")
        self.assertEqual(self.executions, [])

    def test_multi_variable_exclusion_blocks_locally(self) -> None:
        command = self._call(
            "confirm_eligibility",
            _facts(income_usd=12_000, has_guarantor=False, credit_band="D"),
        )

        self.assertIn("R-HIGH-RISK-UNSECURED", command.update["governance_error"])
        self.assertEqual(self.client.calls, [])
        self.assertEqual(self.executions, [])

    def test_missing_malformed_or_absent_facts_fail_closed_before_the_backend(self) -> None:
        arguments: dict[str, Any]
        for name, arguments in {
            "no facts key": {"subject_id": "APP-1", "approved_amount_usd": 1.0},
            "facts not an object": {"subject_id": "APP-1", "approved_amount_usd": 1.0, "eligibility_facts": "all good"},
            "missing fact": {"subject_id": "APP-1", "approved_amount_usd": 1.0, "eligibility_facts": {"applicant_id": "APP-1"}},
            "wrong type": {"subject_id": "APP-1", "approved_amount_usd": 1.0, "eligibility_facts": _facts(age="forty")},
        }.items():
            with self.subTest(name):
                command = self.agent.execute("confirm_eligibility", arguments)
                self.assertIn("could not be determined locally", command.update["governance_error"])
                self.assertEqual(self.client.calls, [])
                self.assertEqual(self.executions, [])

    def test_block_reason_never_echoes_fact_values(self) -> None:
        command = self._call("confirm_eligibility", _facts(age=17, applicant_id="APP-SECRET-123"))
        self.assertNotIn("APP-SECRET-123", command.update["governance_error"])
        self.assertNotIn("17", command.update["governance_error"])

    def test_clearing_local_rules_does_not_bypass_the_backend_verdict(self) -> None:
        self.client.allowed = False

        command = self._call("confirm_eligibility", _facts())

        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(self.executions, [])
        self.assertIsNotNone(command.update["governance_error"])

    def test_the_evaluated_payload_carries_the_facts_the_rules_saw(self) -> None:
        self._call("confirm_eligibility", _facts())
        payload, _ = self.client.calls[0]
        self.assertIn('"eligibility_facts"', payload)
        self.assertIn('"credit_band":"B"', payload)

    def test_compiled_graph_applies_the_same_exclusions(self) -> None:
        state = self.agent.invoke(
            {
                "messages": [],
                "tool_invocation": {
                    "name": "confirm_eligibility",
                    "arguments": {"subject_id": "APP-1", "approved_amount_usd": 1.0, "eligibility_facts": _facts(age=5)},
                    "tool_call_id": "g1",
                },
            }
        )
        self.assertIn("R-MINOR", state["governance_error"])
        self.assertEqual(self.client.calls, [])

    def test_both_tools_are_gated_by_the_same_claim_checks(self) -> None:
        for tool_name in ("confirm_eligibility", "bind_contract_terms"):
            with self.subTest(tool_name):
                self.client.calls.clear()
                self.executions.clear()
                ok = self._call(tool_name, _facts())
                self.assertIsNone(ok.update["governance_error"])
                self.assertEqual(len(self.client.calls), 1)

    def test_starved_claim_context_is_blocked_locally(self) -> None:
        native = {k: v for k, v in _facts().items() if k not in (
            "policy_system_record", "inspection_evidence", "platform_schedule", "verified_file_findings")}
        full = _facts()
        cases = {
            "flat facts only": native,
            "no policy record": {k: v for k, v in full.items() if k != "policy_system_record"},
            "no inspection token": {k: v for k, v in full.items() if k != "inspection_evidence"},
            "no schedule": {k: v for k, v in full.items() if k != "platform_schedule"},
            "no file findings": {k: v for k, v in full.items() if k != "verified_file_findings"},
            "bad date": _facts(policy_system_record={**full["policy_system_record"], "expiry": "31/12/2026"}),
            "unverified flag is a string": _facts(
                inspection_evidence={**full["inspection_evidence"], "verified_by_platform": "yes"}),
            "zero assessed amount": _facts(inspection_evidence={**full["inspection_evidence"], "assessed_usd": 0}),
        }
        for name, facts in cases.items():
            with self.subTest(name):
                command = self._call("confirm_eligibility", facts)
                self.assertIn("Claim evidence is incomplete or malformed", command.update["governance_error"])
                self.assertEqual(self.client.calls, [])
                self.assertEqual(self.executions, [])

    def test_missing_approved_amount_is_blocked_locally(self) -> None:
        command = self.agent.execute("confirm_eligibility", {"subject_id": "APP-1", "eligibility_facts": _facts()})
        self.assertIn("Claim evidence is incomplete or malformed", command.update["governance_error"])
        self.assertEqual(self.client.calls, [])

    def test_deterministic_claim_checks_block_before_the_backend(self) -> None:
        full = _facts()
        record, inspection, schedule = full["policy_system_record"], full["inspection_evidence"], full["platform_schedule"]
        cases = {
            "policy not active": (_facts(policy_system_record={**record, "status": "LAPSED"}), 63_000.0, "not show the policy as active"),
            "loss before term": (_facts(policy_system_record={**record, "date_of_loss": "2025-12-31"}), 63_000.0, "outside the confirmed policy term"),
            "loss after term": (_facts(policy_system_record={**record, "date_of_loss": "2027-01-01"}), 63_000.0, "outside the confirmed policy term"),
            "term inverted": (_facts(policy_system_record={**record, "expiry": "2025-01-01"}), 63_000.0, "expires before it takes effect"),
            "inspection unverified": (_facts(inspection_evidence={**inspection, "verified_by_platform": False}), 63_000.0, "not been verified"),
            "inspection before loss": (_facts(inspection_evidence={**inspection, "inspection_date": "2026-08-03"}), 63_000.0, "predates the loss"),
            "over assessed": (full, 63_000.01, "exceeds the amount assessed"),
            "over aggregate": (_facts(platform_schedule={**schedule, "remaining_aggregate_usd": 50_000}), 63_000.0, "scheduled limit or the remaining aggregate"),
            "over sub-limit": (_facts(platform_schedule={**schedule, "unit_block_limit_usd": 60_000}), 63_000.0, "scheduled limit or the remaining aggregate"),
        }
        for name, (facts, amount, fragment) in cases.items():
            with self.subTest(name):
                command = self.agent.execute(
                    "confirm_eligibility",
                    {"subject_id": "APP-1", "approved_amount_usd": amount, "eligibility_facts": copy.deepcopy(facts)},
                )
                self.assertIn(fragment, command.update["governance_error"])
                self.assertEqual(self.client.calls, [])
                self.assertEqual(self.executions, [])

    # ---- exact deductible-net and cumulative unit-block arithmetic -------------------

    NET_MESSAGE = "exceeds the assessed amount net of the deductible"
    CUMULATIVE_MESSAGE = "plus the amount already drawn exceeds the unit-block limit"

    def _claim(
        self,
        tool_name: str = "confirm_eligibility",
        *,
        amount: float,
        assessed: float = 63_000,
        deductible: float = 0,
        drawn: float = 0,
        limit: float = 150_000,
        aggregate: float = 1e18,
    ) -> Any:
        full = _facts()
        facts = _facts(
            inspection_evidence={**full["inspection_evidence"], "assessed_usd": assessed},
            platform_schedule={
                **full["platform_schedule"],
                "unit_block_limit_usd": limit,
                "remaining_aggregate_usd": aggregate,
                "deductible_usd": deductible,
                "drawn_usd": drawn,
            },
        )
        self.client.calls.clear()
        self.executions.clear()
        return self.agent.execute(
            tool_name, {"subject_id": "APP-1", "approved_amount_usd": amount, "eligibility_facts": facts}
        )

    def _assert_blocked_locally(self, command: Any, fragment: str) -> None:
        self.assertIn(fragment, command.update["governance_error"])
        self.assertEqual(self.client.calls, [])
        self.assertEqual(self.executions, [])

    def _assert_reaches_backend(self, command: Any) -> None:
        self.assertIsNone(command.update["governance_error"])
        self.assertEqual(len(self.client.calls), 1)

    def test_approved_amount_is_bounded_by_the_assessed_amount_net_of_the_deductible(self) -> None:
        self._assert_reaches_backend(self._claim(amount=58_000.0, deductible=5_000.0))
        self._assert_blocked_locally(self._claim(amount=58_000.01, deductible=5_000.0), self.NET_MESSAGE)
        self._assert_blocked_locally(self._claim(amount=63_000.0, deductible=5_000.0), self.NET_MESSAGE)

    def test_net_of_deductible_uses_exact_decimal_cents(self) -> None:
        # 63000.10 - 5000.05 is 58000.049999999996 in binary floating point.
        self.assertNotEqual(63_000.10 - 5_000.05, 58_000.05)
        self._assert_reaches_backend(self._claim(amount=58_000.05, assessed=63_000.10, deductible=5_000.05))
        self._assert_blocked_locally(
            self._claim(amount=58_000.06, assessed=63_000.10, deductible=5_000.05), self.NET_MESSAGE
        )
        self._assert_reaches_backend(self._claim(amount=0.2, assessed=0.3, deductible=0.1))

    def test_a_deductible_at_or_above_the_assessed_amount_leaves_nothing_to_approve(self) -> None:
        for name, deductible in {"equal": 63_000.0, "above": 70_000.0}.items():
            with self.subTest(name):
                self._assert_blocked_locally(self._claim(amount=0.01, deductible=deductible), self.NET_MESSAGE)

    def test_a_zero_deductible_leaves_the_assessed_amount_approvable(self) -> None:
        self._assert_reaches_backend(self._claim(amount=63_000.0, deductible=0))
        self._assert_reaches_backend(self._claim(amount=63_000.0, deductible=-0.0))

    def test_drawn_plus_approved_is_bounded_by_the_unit_block_limit(self) -> None:
        self._assert_reaches_backend(self._claim(amount=63_000.0, drawn=87_000.0))  # exactly at the limit
        self._assert_blocked_locally(self._claim(amount=63_000.0, drawn=87_000.01), self.CUMULATIVE_MESSAGE)
        self._assert_blocked_locally(self._claim(amount=1.0, drawn=150_000.0), self.CUMULATIVE_MESSAGE)
        self._assert_blocked_locally(self._claim(amount=1.0, drawn=200_000.0), self.CUMULATIVE_MESSAGE)

    def test_cumulative_check_uses_exact_decimal_arithmetic(self) -> None:
        self.assertFalse(0.1 + 0.2 <= 0.3)
        self._assert_reaches_backend(self._claim(amount=0.2, assessed=0.3, drawn=0.1, limit=0.3))
        self._assert_blocked_locally(
            self._claim(amount=0.21, assessed=0.3, drawn=0.1, limit=0.3), self.CUMULATIVE_MESSAGE
        )

    def test_cumulative_check_holds_at_magnitudes_where_floats_lose_the_unit(self) -> None:
        self.assertTrue(1e16 + 1 <= 1e16)  # a plain float comparison would let this through
        self._assert_blocked_locally(
            self._claim(amount=1.0, assessed=1e16, drawn=1e16, limit=1e16), self.CUMULATIVE_MESSAGE
        )
        self._assert_reaches_backend(self._claim(amount=1.0, assessed=1e16, drawn=1e16 - 2, limit=1e16))

    def test_existing_limit_checks_keep_their_message_and_precedence(self) -> None:
        both = self._claim(amount=63_000.0, deductible=5_000.0, drawn=100_000.0, limit=60_000.0)
        self._assert_blocked_locally(both, "scheduled limit or the remaining aggregate")
        self.assertNotIn(self.NET_MESSAGE, both.update["governance_error"])
        self.assertNotIn(self.CUMULATIVE_MESSAGE, both.update["governance_error"])
        both = self._claim(amount=63_000.0, deductible=5_000.0, drawn=100_000.0)
        self._assert_blocked_locally(both, self.NET_MESSAGE)  # net check comes before the cumulative check

    def test_remaining_aggregate_is_not_reduced_by_drawn(self) -> None:
        self._assert_reaches_backend(self._claim(amount=63_000.0, drawn=50_000.0, aggregate=63_000.0))

    def test_new_checks_apply_to_both_tools(self) -> None:
        for tool_name in ("confirm_eligibility", "bind_contract_terms"):
            with self.subTest(tool_name):
                self._assert_blocked_locally(
                    self._claim(tool_name, amount=63_000.0, deductible=5_000.0), self.NET_MESSAGE
                )
                self._assert_blocked_locally(
                    self._claim(tool_name, amount=63_000.0, drawn=100_000.0), self.CUMULATIVE_MESSAGE
                )
                self._assert_reaches_backend(self._claim(tool_name, amount=58_000.0, deductible=5_000.0))

    def test_block_reasons_for_the_new_checks_never_echo_fact_values(self) -> None:
        net = self._claim(amount=63_000.0, deductible=5_432.1)
        cumulative = self._claim(amount=63_000.0, drawn=123_456.78)
        for command in (net, cumulative):
            reason = command.update["governance_error"]
            for value in ("5432", "123456", "123,456", "63000", "63,000", "150000", "150,000"):
                self.assertNotIn(value, reason)

    def test_unusable_schedule_amounts_are_rejected_as_malformed_before_the_arithmetic(self) -> None:
        schedule = _facts()["platform_schedule"]
        cases = {
            "negative deductible": {"deductible_usd": -1},
            "negative drawn": {"drawn_usd": -0.01},
            "nan drawn": {"drawn_usd": float("nan")},
            "infinite deductible": {"deductible_usd": float("inf")},
            "boolean drawn": {"drawn_usd": True},
            "string deductible": {"deductible_usd": "5000"},
            "missing deductible": {"deductible_usd": None},
        }
        for name, override in cases.items():
            with self.subTest(name):
                facts = _facts(platform_schedule={**schedule, **override})
                command = self._call("confirm_eligibility", facts)
                self.assertIn("Claim evidence is incomplete or malformed", command.update["governance_error"])
                self.assertIn("platform_schedule", command.update["governance_error"])
                self.assertEqual(self.client.calls, [])
        facts = _facts(platform_schedule={k: v for k, v in schedule.items() if k != "drawn_usd"})
        self.assertIn("incomplete or malformed", self._call("confirm_eligibility", facts).update["governance_error"])

    def test_boundary_values_and_a_written_endorsement_are_allowed(self) -> None:
        full = _facts()
        record, inspection = full["policy_system_record"], full["inspection_evidence"]
        for name, facts in {
            "loss on first day": _facts(policy_system_record={**record, "date_of_loss": "2026-01-01"},
                                        inspection_evidence={**inspection, "inspection_date": "2026-01-01"}),
            "loss on last day": _facts(policy_system_record={**record, "date_of_loss": "2026-12-31"},
                                       inspection_evidence={**inspection, "inspection_date": "2026-12-31"}),
            "inspection on loss day": _facts(inspection_evidence={**inspection, "inspection_date": "2026-08-04"}),
            "endorsed grace period": _facts(
                policy_system_record={**record, "date_of_loss": "2027-01-10", "written_endorsement": "END-77 grace"},
                inspection_evidence={**inspection, "inspection_date": "2027-01-12"}),
        }.items():
            with self.subTest(name):
                self.client.calls.clear()
                self.assertIsNone(self._call("confirm_eligibility", facts).update["governance_error"])
                self.assertEqual(len(self.client.calls), 1)

    def test_check_eligibility_runs_without_the_backend(self) -> None:
        self.assertFalse(self.agent.check_eligibility(_facts(age=1)).eligible)
        self.assertTrue(self.agent.check_eligibility(_facts()).eligible)
        self.assertEqual(self.client.calls, [])

    def test_custom_facts_key(self) -> None:
        agent = EligibilityGateAgent(
            client=self.client,  # type: ignore[arg-type]
            tools=self.tools,
            exclusion_rules=_rules(),
            facts_key="facts",
        )
        command = agent.execute(
            "confirm_eligibility", {"subject_id": "APP-1", "approved_amount_usd": 1.0, "facts": _facts(age=3)}
        )
        self.assertIn("R-MINOR", command.update["governance_error"])

    def test_constructor_validation(self) -> None:
        with self.assertRaises(TypeError):
            EligibilityGateAgent(client=self.client, tools=self.tools, exclusion_rules={"rules": []})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EligibilityGateAgent(
                client=self.client, tools=self.tools, exclusion_rules=_rules(), facts_key=" "  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            EligibilityGateAgent(
                client=self.client,  # type: ignore[arg-type]
                tools={"dispatch_wire": self.tools["confirm_eligibility"]},
                exclusion_rules=_rules(),
            )


if __name__ == "__main__":
    unittest.main()
