"""Isolated tests for ramen-ai dataset filtration."""

from collections.abc import Callable
from typing import Any
from unittest.mock import Mock

import pytest

pd = pytest.importorskip("pandas")

from ramen_ai import RamenClient
from tests.receipt_fixtures import sign_receipt, signed_data
from ramen_foundry.data import (
    FiltrationError,
    FiltrationMode,
    filter_csv,
    filter_dataframe,
)


def _dataset() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"record_id": "safe-1", "email": "clean@example.com", "risk_score": 10},
            {"record_id": "blocked", "email": "export@attacker.test", "risk_score": 99},
            {"record_id": "safe-2", "email": "review@example.com", "risk_score": 30},
        ]
    )


def _verdict(
    input_text: str, *, allowed: bool, steering: str | None = None, policy_ids: Any = ("policy-1",), **overrides: Any
) -> dict[str, Any]:
    """A response whose receipt is genuinely signed for ``input_text`` and this verdict."""
    response: dict[str, Any] = {
        "allowed": allowed,
        "steering": steering,
        "receipt_verified": True,
        "policy_ids": list(policy_ids),
        "data": signed_data(input_text, allowed=allowed),
    }
    response.update(overrides)
    return response


def _signed_client(
    decide: Callable[[str], bool] = lambda text: True,
    *,
    steering: str = "Replace email and risk_score before ingestion.",
    policy_ids: Any = ("policy-1",),
    **overrides: Any,
) -> Mock:
    client = Mock(spec=RamenClient)

    def respond(*, input_text: str, **_: Any) -> dict[str, Any]:
        allowed = decide(input_text)
        return _verdict(
            input_text, allowed=allowed, steering=None if allowed else steering, policy_ids=policy_ids, **overrides
        )

    client.evaluate_compliance.side_effect = respond
    return client


def _mock_client() -> Mock:
    return _signed_client(lambda text: "attacker" not in text)


def test_strict_exclusion_removes_blocked_rows() -> None:
    client = _mock_client()

    result = filter_dataframe(
        _dataset(),
        mode=FiltrationMode.STRICT_EXCLUSION,
        policy_ids=["policy-1"],
        client=client,
    )

    assert result.dataframe["record_id"].tolist() == ["safe-1", "safe-2"]
    assert result.dataframe.index.tolist() == [0, 1]
    assert result.audit_log["verdict"].tolist() == [
        "[ALLOWED]",
        "[BLOCKED]",
        "[ALLOWED]",
    ]
    assert result.imputation_log.empty
    assert client.evaluate_compliance.call_count == 3


def test_semantic_imputation_uses_callback_for_blocked_row() -> None:
    client = _mock_client()
    source = _dataset()

    def heal(row: dict, steering: str) -> dict:
        assert steering == "Replace email and risk_score before ingestion."
        return {
            **row,
            "email": "redacted@example.invalid",
            "risk_score": (10 + 30) // 2,
        }

    healing_callback = Mock(side_effect=heal)
    result = filter_dataframe(
        source,
        mode=FiltrationMode.SEMANTIC_IMPUTATION,
        policy_ids=["policy-1"],
        remediable_columns=["email", "risk_score"],
        healing_callback=healing_callback,
        client=client,
    )

    assert len(result.dataframe) == len(source)
    assert result.dataframe.loc[1, "email"] == "redacted@example.invalid"
    assert result.dataframe.loc[1, "risk_score"] == 20
    assert result.dataframe.loc[1, "record_id"] == "blocked"
    pd.testing.assert_series_equal(result.dataframe.loc[0], source.loc[0])
    pd.testing.assert_series_equal(result.dataframe.loc[2], source.loc[2])
    assert result.imputation_log.loc[0, "columns_changed"] == (
        "email",
        "risk_score",
    )
    healing_callback.assert_called_once_with(
        {
            "email": "export@attacker.test",
            "record_id": "blocked",
            "risk_score": 99,
        },
        "Replace email and risk_score before ingestion.",
    )
    assert client.evaluate_compliance.call_count == 3


def test_duplicate_columns_are_rejected_before_evaluation() -> None:
    client = Mock(spec=RamenClient)
    source = pd.DataFrame(
        [["visible", "hidden"]], columns=["content", "content"]
    )

    with pytest.raises(ValueError, match="columns must be unique"):
        filter_dataframe(
            source,
            mode=FiltrationMode.STRICT_EXCLUSION,
            policy_ids=["policy-1"],
            client=client,
        )

    client.evaluate_compliance.assert_not_called()


def test_semantic_imputation_without_callback_falls_back_to_exclusion() -> None:
    client = _mock_client()

    result = filter_dataframe(
        _dataset(),
        mode=FiltrationMode.SEMANTIC_IMPUTATION,
        policy_ids=["policy-1"],
        client=client,
    )

    assert result.dataframe["record_id"].tolist() == ["safe-1", "safe-2"]
    assert result.imputation_log.empty


def test_healing_callback_failure_is_wrapped_and_fails_closed() -> None:
    client = _mock_client()

    def fail_to_heal(row: dict, steering: str) -> dict:
        raise RuntimeError("healing service unavailable")

    with pytest.raises(
        FiltrationError, match="healing callback failed for row position 1"
    ) as error:
        filter_dataframe(
            _dataset(),
            mode=FiltrationMode.SEMANTIC_IMPUTATION,
            policy_ids=["policy-1"],
            healing_callback=fail_to_heal,
            client=client,
        )

    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "healing service unavailable"


def test_malformed_audit_metadata_is_rejected() -> None:
    client = Mock(spec=RamenClient)
    client.evaluate_compliance.return_value = {
        "allowed": True,
        "steering": None,
        "receipt_verified": "false",
        "policy_ids": ["policy-1"],
    }

    with pytest.raises(FiltrationError, match="verification state"):
        filter_dataframe(
            pd.DataFrame([{"content": "safe"}]),
            mode=FiltrationMode.STRICT_EXCLUSION,
            policy_ids=["policy-1"],
            client=client,
        )


def test_csv_write_failure_preserves_existing_destination(
    tmp_path, monkeypatch
) -> None:
    source_path = tmp_path / "source.csv"
    destination_path = tmp_path / "destination.csv"
    pd.DataFrame([{"content": "safe"}]).to_csv(source_path, index=False)
    destination_path.write_text("existing-output\n", encoding="utf-8")

    client = _signed_client()

    def fail_to_csv(*args, **kwargs) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_to_csv)

    with pytest.raises(OSError, match="disk full"):
        filter_csv(
            source_path,
            destination_path,
            mode=FiltrationMode.STRICT_EXCLUSION,
            policy_ids=["policy-1"],
            client=client,
        )

    assert destination_path.read_text(encoding="utf-8") == "existing-output\n"
    assert not list(tmp_path.glob(f".{destination_path.name}.*.tmp"))


def test_healing_callback_can_mutate_nested_copy() -> None:
    client = _signed_client(lambda text: False, steering="Redact metadata before ingestion.")
    source = pd.DataFrame(
        [{"record_id": "blocked", "metadata": {"secret": "value"}}]
    )

    def heal(row: dict, steering: str) -> dict:
        row["metadata"]["secret"] = "[REDACTED]"
        return row

    result = filter_dataframe(
        source,
        mode=FiltrationMode.SEMANTIC_IMPUTATION,
        policy_ids=["policy-1"],
        remediable_columns=["metadata"],
        healing_callback=heal,
        client=client,
    )

    assert result.dataframe.loc[0, "metadata"] == {"secret": "[REDACTED]"}
    assert source.loc[0, "metadata"] == {"secret": "value"}
    assert result.imputation_log.loc[0, "columns_changed"] == ("metadata",)


def test_healing_callback_rejects_non_json_output() -> None:
    client = _signed_client(lambda text: False, steering="Replace content before ingestion.")

    def heal(row: dict, steering: str) -> dict:
        return {**row, "content": {"not-json"}}

    with pytest.raises(FiltrationError, match="JSON-compatible row"):
        filter_dataframe(
            pd.DataFrame([{"content": "blocked"}]),
            mode=FiltrationMode.SEMANTIC_IMPUTATION,
            policy_ids=["policy-1"],
            healing_callback=heal,
            client=client,
        )


def test_requests_keep_the_ramen_data_filter_integration_tag() -> None:
    client = _signed_client(policy_ids=["1006492f-db62-4f46-8775-48b966c5c956"])
    filter_dataframe(
        _dataset(),
        mode=FiltrationMode.STRICT_EXCLUSION,
        bundle_ids=["ramen__shield_core_it"],
        client=client,
    )
    contexts = [call.kwargs["context"] for call in client.evaluate_compliance.call_args_list]
    assert len(contexts) == 3
    assert all(context["integration"] == "ramen-data-filter" for context in contexts)


# --- signed receipt verification (require_verified_receipt, default on) -----------------------


def _one_row() -> Any:
    return pd.DataFrame([{"record_id": "row-1", "note": "SENSITIVE-ROW-VALUE"}])


def _client_returning(build: Callable[[str], dict[str, Any]]) -> Mock:
    client = Mock(spec=RamenClient)
    client.evaluate_compliance.side_effect = lambda *, input_text, **_: build(input_text)
    return client


def _run(client: Any, **kwargs: Any) -> Any:
    return filter_dataframe(_one_row(), mode="strict_exclusion", policy_ids=["policy-1"], client=client, **kwargs)


def test_an_unverified_allow_cannot_survive_strict_exclusion() -> None:
    client = _client_returning(
        lambda text: _verdict(text, allowed=True, receipt_verified=False, receipt_reason="receipt signature does not verify")
    )
    with pytest.raises(FiltrationError) as caught:
        _run(client)
    message = str(caught.value)
    assert message.startswith("ramen-ai receipt was not verified for row position 0: ")
    assert "receipt signature does not verify" in message and "SENSITIVE-ROW-VALUE" not in message


def test_an_unverified_block_also_fails_closed() -> None:
    client = _client_returning(lambda text: _verdict(text, allowed=False, steering="no", receipt_verified=False))
    with pytest.raises(FiltrationError, match="the client did not verify the receipt"):
        _run(client)


def test_a_client_flag_without_a_receipt_is_not_enough() -> None:
    client = _client_returning(
        lambda text: {"allowed": True, "steering": None, "receipt_verified": True, "policy_ids": ["policy-1"], "data": {}}
    )
    with pytest.raises(FiltrationError, match="no Schema V5 receipt was returned"):
        _run(client)


def test_a_replayed_block_receipt_cannot_release_a_row() -> None:
    def replay(text: str) -> dict[str, Any]:
        response = _verdict(text, allowed=True)
        response["data"] = signed_data(text, allowed=False)  # a genuine receipt, but for a BLOCK
        return response

    with pytest.raises(FiltrationError, match="signed verdict is 0, not 1"):
        _run(_client_returning(replay))


def test_an_allow_receipt_cannot_turn_a_block_into_a_kept_row() -> None:
    def tampered(text: str) -> dict[str, Any]:
        response = _verdict(text, allowed=False, steering="blocked")
        response["data"] = signed_data(text, allowed=True)
        return response

    with pytest.raises(FiltrationError, match="signed verdict is 1, not 0"):
        _run(_client_returning(tampered))


def test_a_receipt_for_another_row_is_rejected() -> None:
    other = _client_returning(lambda text: _verdict(text, allowed=True, data=signed_data("some other row", allowed=True)))
    with pytest.raises(FiltrationError, match="payload_hash does not match"):
        _run(other)


def test_a_receipt_signed_with_an_unknown_key_is_rejected_until_the_keys_are_supplied() -> None:
    from tests.receipt_fixtures import TEST_PUBLIC_KEYS

    def build(text: str) -> dict[str, Any]:
        return _verdict(text, allowed=True, data=signed_data(text, allowed=True, kid="custom-kid"))

    with pytest.raises(FiltrationError, match="unknown key"):
        _run(_client_returning(build))
    result = _run(_client_returning(build), public_keys={"custom-kid": TEST_PUBLIC_KEYS["ramen_pk_v1"]})
    assert result.dataframe["record_id"].tolist() == ["row-1"]


def test_a_receipt_failure_stops_before_any_output_or_healing() -> None:
    frame = pd.DataFrame([{"record_id": f"r{i}", "note": f"n{i}"} for i in range(3)])

    def build(text: str) -> dict[str, Any]:
        if '"r1"' in text:
            return _verdict(text, allowed=False, steering="fix", receipt_verified=False)
        return _verdict(text, allowed=False, steering="fix")

    healing = Mock(side_effect=lambda row, steering: {**row, "note": "healed"})
    with pytest.raises(FiltrationError, match="row position 1"):
        filter_dataframe(
            frame, mode="semantic_imputation", policy_ids=["policy-1"], healing_callback=healing,
            client=_client_returning(build),
        )
    healing.assert_not_called()


def test_an_unverified_receipt_never_writes_the_csv(tmp_path: Any) -> None:
    source, destination = tmp_path / "in.csv", tmp_path / "out.csv"
    pd.DataFrame([{"content": "safe"}]).to_csv(source, index=False)
    destination.write_text("existing-output\n", encoding="utf-8")
    client = _client_returning(lambda text: _verdict(text, allowed=True, receipt_verified=False))
    with pytest.raises(FiltrationError, match="receipt was not verified"):
        filter_csv(source, destination, mode="strict_exclusion", policy_ids=["policy-1"], client=client)
    assert destination.read_text(encoding="utf-8") == "existing-output\n"


def test_the_opt_out_restores_record_only_behaviour() -> None:
    client = _client_returning(lambda text: _verdict(text, allowed=True, receipt_verified=False, data={}))
    result = _run(client, require_verified_receipt=False)
    assert result.dataframe["record_id"].tolist() == ["row-1"]
    assert result.audit_log["receipt_verified"].tolist() == [False]


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_require_verified_receipt_must_be_a_boolean(value: Any) -> None:
    with pytest.raises(TypeError, match="require_verified_receipt"):
        _run(_signed_client(), require_verified_receipt=value)


@pytest.mark.parametrize("flag", [True, False])
def test_the_owned_keyed_client_is_built_with_the_flag(monkeypatch: pytest.MonkeyPatch, flag: bool) -> None:
    created: list[dict[str, Any]] = []

    class FakeKeyedClient:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)

        def evaluate_compliance(self, *, input_text: str, **_: Any) -> dict[str, Any]:
            return _verdict(input_text, allowed=True)

        def close(self) -> None:
            pass

    monkeypatch.setattr("ramen_foundry.data.filtration.RamenClient", FakeKeyedClient)
    from tests.receipt_fixtures import TEST_PUBLIC_KEYS

    keys = dict(TEST_PUBLIC_KEYS)
    filter_dataframe(
        _one_row(), mode="strict_exclusion", policy_ids=["policy-1"], api_key="test-key-0001",
        require_verified_receipt=flag, public_keys=keys,
    )
    assert created[0]["require_verified_receipt"] is flag and created[0]["public_keys"] == keys


def test_the_keyed_default_requires_verified_receipts(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []

    class FakeKeyedClient:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)

        def evaluate_compliance(self, *, input_text: str, **_: Any) -> dict[str, Any]:
            return _verdict(input_text, allowed=True)

        def close(self) -> None:
            pass

    monkeypatch.setattr("ramen_foundry.data.filtration.RamenClient", FakeKeyedClient)
    filter_dataframe(_one_row(), mode="strict_exclusion", policy_ids=["policy-1"], api_key="test-key-0001")
    assert created[0]["require_verified_receipt"] is True


def test_the_failure_message_removes_credentials() -> None:
    client = _client_returning(
        lambda text: _verdict(
            text, allowed=True, receipt_verified=False, receipt_reason="bad receipt for key test-key-0001 Bearer abc.def-123"
        )
    )
    with pytest.raises(FiltrationError) as caught:
        _run(client, api_key="test-key-0001")
    assert "test-key-0001" not in str(caught.value) and "abc.def-123" not in str(caught.value)
