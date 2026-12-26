from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import FIELDS, read_batch
from fraudshield.schemas import MAX_BATCH
from fraudshield.train import train

HEADER = ",".join(FIELDS) + "\n"
ROW = "2025-06-15T09:30:00+03:00,120.5,55,2,360,5.2,TRUE,false,online,retail\n"


def test_read_batch_matches_transaction_types() -> None:
    [row] = read_batch(("\ufeff" + HEADER + ROW).encode())
    assert row["timestamp"] == "2025-06-15T06:30:00Z"
    assert row["amount"] == 120.5
    assert row["transactions_1h"] == 2
    assert row["new_device"] is True
    assert row["international"] is False


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (HEADER, "at least one transaction"),
        (HEADER.replace("channel", "new_device") + ROW, "exact column names"),
        (HEADER + ROW.replace(",retail", ""), "Line 2 has 9 values"),
        (HEADER + ROW.replace(",TRUE,", ",maybe,"), "Line 2, new_device"),
        (HEADER + ROW.replace(",2,", ",2.5,"), "Line 2, transactions_1h"),
        (HEADER + ROW.replace("120.5", "nan"), "Line 2, amount"),
        (HEADER + ROW.replace("+03:00", ""), "Line 2, timestamp"),
        (HEADER + ROW * (MAX_BATCH + 1), "at most 500 transactions"),
    ],
)
def test_read_batch_rejects_invalid_upload(payload: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_batch(payload.encode())


def test_dashboard_scores_form_and_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = tmp_path / "model.joblib"
    joblib.dump(train(5_000), artifact)
    monkeypatch.setenv("FRAUDSHIELD_MODEL_PATH", str(artifact))
    script = Path(__file__).resolve().parents[1] / "dashboard.py"
    app = AppTest.from_file(script, default_timeout=30).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Overview",
        "Score transaction",
        "Model comparison",
        "CSV batch",
    ]
    app.button(key="FormSubmitter:transaction-Flagged example-Score transaction").click().run()
    assert not app.exception
    assert app.metric[0].label == "Model score"
    upload = app.get("file_uploader")[0]
    upload.upload("transactions.csv", (HEADER + ROW * 2).encode(), "text/csv").run()
    assert not app.exception
    assert any(message.value.startswith("Scored 2 transactions.") for message in app.success)
    assert "Download scored CSV" in [button.proto.label for button in app.get("download_button")]
