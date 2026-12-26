"""Explore the FraudShield holdout and score transactions with Streamlit."""

import csv
import io
from datetime import timedelta
from html import escape
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pydantic import ValidationError

from fraudshield.model import FraudModel, load_model
from fraudshield.schemas import MAX_BATCH, Transaction

EMERALD = "#3be3ae"
BLUE = "#83a7ff"
MUTED = "#a9b7cd"
GRID = "#203049"
PALETTE = (MUTED, BLUE, "#ffbf7c", EMERALD)
FIELDS = list(Transaction.model_fields)
MAX_CSV_BYTES = 1024 * 1024
CSV_TYPES = {
    "amount": float,
    "avg_amount_30d": float,
    "distance_km": float,
    "transactions_1h": int,
    "account_age_days": int,
}
CSV_BOOLEANS = ("new_device", "international")

SHELL = """
<style>
.stApp { background: radial-gradient(ellipse at top right, #11223a 0, #0a1020 40%); }
[data-testid="stMainBlockContainer"] {max-width: 1440px; padding: 1.6rem 2.4rem 3.5rem;}
[data-testid="stDecoration"] {display: none;}
[data-testid="stHeader"] {display: none;}
[data-testid="stTabs"] [role="tablist"] {margin-bottom: 1rem; gap: 1.25rem;}
[data-testid="stTabs"] [role="tab"] {min-height: 2.75rem;}
[data-testid="stVerticalBlockBorderWrapper"] > div {border-color: #22324a;}
.fs-shell, .fs-brand, .fs-brand > div {display: flex;}
.fs-shell {justify-content: space-between; align-items: center; gap: 1rem; margin: .25rem 0 .6rem;}
.fs-brand {align-items: center; gap: .8rem;}
.fs-brand > div {flex-direction: column;}
.fs-brand strong {font-size: 1.4rem; line-height: 1.05; color: #f4f8ff; letter-spacing: -.045em;}
.fs-brand small {color: #a9b7cd; margin-top: .25rem; font-size: .78rem;}
.fs-chip {border-radius: 999px; border: 1px solid #24534d; background: #102b2b; color: #8bf0cd;
  padding: .35rem .69rem; font-size: .74rem; white-space: nowrap;}
.fs-dot {display: inline-block; width: .42rem; height: .42rem; margin-right: .4rem;
  border-radius: 50%; background: #3be3ae; vertical-align: 1px;}
.fs-hero {display: flex; justify-content: space-between; align-items: end; gap: .8rem; flex-wrap: wrap;}
.fs-hero h1 {font-size: clamp(2rem, 4vw, 3.25rem); letter-spacing: -.055em; line-height: 1.04;
  padding: .1rem 0 .55rem; margin: 0; color: #f4f8ff;}
.fs-hero p {color: #a9b7cd; margin: 0 0 .4rem;}
.fs-period {font-variant-numeric: tabular-nums; color: #a9b7cd; font-size: .83rem;
  white-space: nowrap; padding-bottom: .45rem;}
.fs-kpis {padding-bottom: 1rem; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .8rem;}
.fs-kpi {position: relative; overflow: hidden; border: 1px solid #24344e; border-radius: .85rem;
  background: linear-gradient(125deg, #151f35, #111b2d); padding: .95rem 1rem 1rem;}
.fs-kpi-label {color: #b9c7da; font-size: .84rem; line-height: 1.25;}
.fs-kpi-value {position: relative; z-index: 1; font-size: clamp(1.8rem, 3vw, 2.55rem);
  font-weight: 680; letter-spacing: -.06em; line-height: 1.13; margin: .25rem 0; color: #f4f8ff;
  font-variant-numeric: tabular-nums;}
.fs-kpi-detail {position: relative; z-index: 1; color: #a9b7cd; font-size: .77rem;}
.fs-kpi svg {position: absolute; right: .75rem; top: 1.25rem; width: 32%; min-width: 42px;
  max-width: 98px; height: 45px; opacity: .78;}
.fs-kpi:last-child .fs-kpi-value {color: #6be7bd;}
.fs-panel h2 {font-size: 1.05rem; letter-spacing: -.02em; margin: 0; padding: 0 0 .24rem;}
.fs-panel p {font-size: .82rem; color: #a9b7cd; margin: 0;}
@media (max-width: 850px) {
  [data-testid="stMainBlockContainer"] {padding: 1.25rem 1.1rem 2rem;}
  .fs-kpis {grid-template-columns: repeat(2, minmax(0, 1fr));}
  [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width: min(100%, 310px);}
}
@media (max-width: 440px) {
  [data-testid="stTabs"] [role="tablist"] {gap: .65rem;}
  .fs-kpi {padding: .75rem .7rem;}
  .fs-kpi svg {display: none;}
  .fs-brand small {display: none;}
}
</style>
<div class="fs-shell">
  <div class="fs-brand">
    <svg width="42" height="42" viewBox="0 0 42 42" aria-hidden="true">
      <rect width="42" height="42" rx="12" fill="#13352f"/>
      <path d="M21 8.5 31 12v8c0 6-4.3 9.7-10 13-5.7-3.3-10-7-10-13v-8z"
        fill="none" stroke="#3be3ae" stroke-width="1.7" stroke-linejoin="round"/>
      <path d="m16.5 20.2 3.2 3.2 5.8-6.3" stroke="#3be3ae" fill="none" stroke-width="1.7"
        stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
    <div><strong>FraudShield</strong><small>Transaction risk workspace</small></div>
  </div>
  <span class="fs-chip"><span class="fs-dot"></span>Synthetic benchmark</span>
</div>
"""

get_model = st.cache_resource(load_model)


def read_batch(payload: bytes) -> list[dict[str, Any]]:
    """Validate an entire UTF-8 CSV before any transactions are scored."""
    if len(payload) > MAX_CSV_BYTES:
        raise ValueError("Upload a CSV smaller than 1 MB.")
    try:
        reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if len(header) != len(FIELDS) or set(header) != set(FIELDS):
            raise ValueError("Use the exact column names in the downloadable template.")
        rows: list[dict[str, Any]] = []
        for values in reader:
            if not values:
                continue
            line = reader.line_num
            if len(rows) >= MAX_BATCH:
                raise ValueError(f"Upload at most {MAX_BATCH:,} transactions at a time.")
            if len(values) != len(header):
                raise ValueError(f"Line {line} has {len(values)} values. Expected {len(header)}.")
            data: dict[str, Any] = dict(zip(header, values, strict=True))
            for field_name, convert in CSV_TYPES.items():
                try:
                    data[field_name] = convert(data[field_name])
                except ValueError as exc:
                    raise ValueError(
                        f"Line {line}, {field_name} — expected a {convert.__name__} value."
                    ) from exc
            for field_name in CSV_BOOLEANS:
                value = data[field_name].strip().lower()
                if value not in {"true", "false"}:
                    raise ValueError(f"Line {line}, {field_name} — use true or false.")
                data[field_name] = value == "true"
            try:
                record = Transaction.model_validate(data)
            except ValidationError as exc:
                field = exc.errors()[0]
                raise ValueError(f"Line {line}, {field['loc'][0]} — {field['msg']}") from exc
            rows.append(record.model_dump(mode="json"))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Upload a valid UTF-8 CSV.") from exc
    if not rows:
        raise ValueError("Add at least one transaction to the CSV.")
    return rows


def sparkline(series: pd.Series, color: str) -> str:
    """Render decorative SVG from daily counts already shown in the activity chart."""
    values = series.to_numpy(dtype=float)
    span = max(float(values.max() - values.min()), 1)
    points = " ".join(
        f"{index * 96 / max(len(values) - 1, 1):.1f},{34 - 28 * (value - values.min()) / span:.1f}"
        for index, value in enumerate(values)
    )
    return (
        '<svg viewBox="0 0 96 40" aria-hidden="true">'
        f'<polygon points="0,40 {points} 96,40" fill="{color}" opacity=".10"/>'
        f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="1.7" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )


def kpi(label: str, value: str, detail: str, trend: str = "") -> str:
    return (
        f'<div class="fs-kpi"><div class="fs-kpi-label">{escape(label)}</div>'
        f'<div class="fs-kpi-value">{escape(value)}</div>'
        f'<div class="fs-kpi-detail">{escape(detail)}</div>{trend}</div>'
    )


def chart(fig: go.Figure, *, height: int = 255, key: str) -> None:
    fig.update_layout(
        height=height,
        margin={"l": 43, "r": 12, "t": 36, "b": 35},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "system-ui, sans-serif", "size": 12, "color": MUTED},
        legend={"orientation": "h", "y": 1.02, "x": 0, "yanchor": "bottom"},
        hoverlabel={"bgcolor": "#192841", "font_color": "#eef4ff", "bordercolor": GRID},
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True, fixedrange=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True, fixedrange=True)
    st.plotly_chart(fig, config={"displayModeBar": False}, theme=None, width="stretch", key=key)


def panel(title: str, detail: str) -> None:
    st.html(f'<div class="fs-panel"><h2>{escape(title)}</h2><p>{escape(detail)}</p></div>')


def activity(daily: pd.DataFrame) -> None:
    fig = go.Figure()
    for name, values, color, fill in (
        ("Flagged for review", daily.flagged, EMERALD, "tozeroy"),
        ("Labeled fraud", daily.fraud, BLUE, None),
    ):
        fig.add_scatter(
            x=daily.index,
            y=values,
            name=name,
            mode="lines+markers",
            line={"color": color, "width": 2.6},
            marker={"size": 4},
            fill=fill,
            fillcolor="rgba(59,227,174,.12)",
            hovertemplate="%{y:,}",
        )
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(
        tickformat="%b %d",
        showgrid=False,
        range=[
            daily.index[0].to_pydatetime() - timedelta(hours=8),
            daily.index[-1].to_pydatetime() + timedelta(hours=8),
        ],
    )
    fig.update_yaxes(rangemode="tozero", tickformat="d", title="Transactions")
    chart(fig, key="daily-activity")


def score_distribution(holdout: pd.DataFrame, threshold: float) -> None:
    fig = go.Figure(
        go.Histogram(
            x=holdout.risk_score,
            xbins={"start": 0, "end": 1, "size": 0.05},
            marker_color=BLUE,
            marker_line_width=0,
            name="Risk scores",
            hovertemplate="Score band %{x:.0%}<br>%{y:,} transactions<extra></extra>",
        )
    )
    fig.add_vline(x=threshold, line={"color": EMERALD, "width": 2, "dash": "dash"})
    fig.add_scatter(
        x=[None],
        y=[None],
        name=f"Threshold {threshold:.1%}",
        mode="lines",
        line={"color": EMERALD, "width": 2, "dash": "dash"},
    )
    fig.update_layout(bargap=0.13, showlegend=True)
    fig.update_xaxes(range=[0, 1.01], tickformat=".0%", showgrid=False, title="Model score")
    fig.update_yaxes(
        type="log",
        title="Transactions · log scale",
        tickvals=[10, 20, 50, 100, 200, 500, 1000, 2000],
        tickformat=",d",
    )
    chart(fig, key="score-distribution")


def overview(holdout: pd.DataFrame, report: dict[str, Any]) -> None:
    daily = holdout.resample("D", on="timestamp").agg(
        total=("is_fraud", "size"), fraud=("is_fraud", "sum"), flagged=("flagged", "sum")
    )
    champion = report["champion"]
    start = daily.index[0].strftime("%b %d")
    end = daily.index[-1].strftime("%b %d, %Y")
    rate = float(holdout.is_fraud.mean())
    review_rate = float(holdout.flagged.mean())
    st.html(
        '<div class="fs-hero"><div><h1>Risk overview</h1>'
        "<p>Review activity and model performance on the latest 20% of synthetic transactions.</p>"
        f'</div><span class="fs-period">{start} – {end} · UTC</span></div>'
    )
    cards = (
        kpi(
            "Transactions",
            f"{len(holdout):,}",
            "Chronological holdout",
            sparkline(daily.total, BLUE),
        ),
        kpi(
            "Flagged for review",
            f"{holdout.flagged.sum():,}",
            f"{review_rate:.1%} of transactions",
            sparkline(daily.flagged, EMERALD),
        ),
        kpi(
            "Labeled fraud",
            f"{holdout.is_fraud.sum():,}",
            f"{rate:.2%} observed rate",
            sparkline(daily.fraud, BLUE),
        ),
        kpi(
            "Precision-recall AUC",
            f"{report['models'][champion]['pr_auc']:.3f}",
            f"{champion} · baseline {rate:.3f}",
        ),
    )
    st.markdown(f'<div class="fs-kpis">{"".join(cards)}</div>', unsafe_allow_html=True)
    left, right = st.columns([1.55, 1], gap="medium")
    with left, st.container(border=True):
        panel("Review activity", "Daily flags and fraud labels on the holdout")
        activity(daily)
    with right, st.container(border=True):
        panel("Score distribution", "Review starts at the validation-selected threshold")
        score_distribution(holdout, report["threshold"])

    left, right = st.columns([2, 1], vertical_alignment="center")
    with left:
        panel("Holdout transactions", "Highest scores first. Sort any column to explore.")
    with right:
        scope = st.selectbox("Review filter", ["All transactions", "Flagged", "Below threshold"])
    visible = holdout
    if scope != "All transactions":
        visible = holdout[holdout.flagged == (scope == "Flagged")]
    visible = visible.sort_values("risk_score", ascending=False)
    display = visible[
        ["timestamp", "amount", "channel", "merchant_category", "risk_score", "flagged", "is_fraud"]
    ].assign(
        risk_score=visible.risk_score * 100,
        flagged=visible.flagged.map({True: "Review", False: "Below threshold"}),
        is_fraud=visible.is_fraud.map({1: "Fraud", 0: "Legitimate"}),
    )
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        height=320,
        column_config={
            "timestamp": st.column_config.DatetimeColumn("Time (UTC)", format="MMM D, HH:mm"),
            "amount": st.column_config.NumberColumn("Amount (USD)", format="dollar"),
            "channel": "Channel",
            "merchant_category": "Merchant",
            "risk_score": st.column_config.ProgressColumn(
                "Risk score", format="%.1f%%", max_value=100
            ),
            "flagged": "Decision",
            "is_fraud": "Synthetic label",
        },
    )


def score_transaction(model: FraudModel, holdout: pd.DataFrame, threshold: float) -> None:
    st.header("Score a transaction")
    st.write("Start with an example from the holdout or enter transaction details.")
    preset = st.selectbox(
        "Example",
        ["Flagged example", "Below-threshold example"],
        on_change=lambda: st.session_state.pop("transaction_score", None),
    )
    matching = holdout[holdout.flagged == (preset == "Flagged example")]
    source = matching if not matching.empty else holdout
    sample = source.iloc[len(source) // 2]
    with st.form(f"transaction-{preset}"):
        left, right = st.columns(2)
        with left:
            amount = st.number_input(
                "Amount (USD)", min_value=0.01, max_value=1_000_000.0, value=float(sample.amount)
            )
            average = st.number_input(
                "Average amount in prior 30 days (USD)",
                min_value=0.01,
                max_value=1_000_000.0,
                value=float(sample.avg_amount_30d),
            )
            velocity = st.number_input(
                "Transactions in prior hour", 0, 10_000, int(sample.transactions_1h)
            )
            age = st.number_input("Account age (days)", 0, 50_000, int(sample.account_age_days))
            distance = st.number_input(
                "Distance from home (km)", 0.0, 20_100.0, float(sample.distance_km)
            )
        with right:
            timestamp = st.text_input(
                "Transaction timestamp",
                sample.timestamp.isoformat(),
                help="ISO 8601 with an explicit timezone, such as 2025-06-15T09:30:00Z.",
            )
            channels = ["online", "store", "atm"]
            categories = ["retail", "travel", "grocery", "electronics", "services"]
            channel = st.selectbox("Channel", channels, index=channels.index(sample.channel))
            category = st.selectbox(
                "Merchant category", categories, index=categories.index(sample.merchant_category)
            )
            device = st.checkbox("New device", value=bool(sample.new_device))
            international = st.checkbox(
                "International transaction", value=bool(sample.international)
            )
        score = st.form_submit_button("Score transaction", type="primary")
    if score:
        st.session_state.pop("transaction_score", None)
        try:
            record = Transaction.model_validate(
                {
                    "timestamp": timestamp,
                    "amount": amount,
                    "avg_amount_30d": average,
                    "transactions_1h": velocity,
                    "account_age_days": age,
                    "distance_km": distance,
                    "new_device": device,
                    "international": international,
                    "channel": channel,
                    "merchant_category": category,
                }
            )
        except ValidationError as exc:
            for error in exc.errors():
                st.error(f"{error['loc'][0]} — {error['msg']}")
        else:
            st.session_state.transaction_score = (
                preset,
                model.predict([record.model_dump(mode="json")])[0],
            )
    saved = st.session_state.get("transaction_score")
    if saved and saved[0] == preset:
        result = saved[1]
        with st.container(border=True):
            score_col, threshold_col = st.columns(2)
            with score_col:
                st.metric("Model score", f"{result['risk_score']:.1%}")
            with threshold_col:
                st.metric("Review threshold", f"{threshold:.1%}")
            if result["flagged"]:
                st.warning("Decision — flag for review")
            else:
                st.success("Decision — below the review threshold")
            st.subheader("Score drivers")
            st.caption(
                "Each value compares the original score with the score after replacing that input "
                "with its training reference. Effects are local and do not add up to the score."
            )
            effects = pd.DataFrame(
                {
                    "Input": effect["feature"].replace("_", " ").capitalize(),
                    "Impact (percentage points)": round(effect["impact"] * 100, 2),
                }
                for effect in result["factors"]
            )
            st.dataframe(effects, hide_index=True, width="stretch")


def compare_models(report: dict[str, Any], baseline: float) -> None:
    st.header("Model comparison")
    st.write("Held-out scores and threshold metrics for four models trained on the same data.")
    models = report["models"]
    champion = report["champion"]
    st.caption(f"Selected model — {champion}, ranked first on validation average precision.")
    table = pd.DataFrame(
        [
            {
                "Model": name,
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1": m["f1"],
                "ROC AUC": m["roc_auc"],
                "PR AUC (AP)": m["pr_auc"],
                "Latency (ms)": m["latency_ms"],
            }
            for name, m in models.items()
        ]
    ).sort_values("PR AUC (AP)", ascending=False)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(column, format="%.3f")
            for column in table.columns
            if column != "Model"
        },
    )
    st.caption("Median single-row feature engineering and score latency, measured locally.")
    left, right = st.columns(2)
    for column, curve, x, y, title, detail in (
        (left, "pr", "recall", "precision", "Precision–recall", "Focus on the rare positive class"),
        (right, "roc", "fpr", "tpr", "ROC", "True-positive rate versus false-positive rate"),
    ):
        with column, st.container(border=True):
            panel(title, detail)
            fig = go.Figure()
            ordered = sorted(models, key=lambda name: name == champion)
            for index, name in enumerate(ordered):
                points = models[name]["curves"][curve]
                fig.add_scatter(
                    x=points[x],
                    line_shape="hv" if curve == "pr" else "linear",
                    y=points[y],
                    name=name,
                    mode="lines",
                    line={"color": EMERALD if name == champion else PALETTE[index], "width": 2},
                    hovertemplate="%{x:.2f}, %{y:.2f}<extra>%{fullData.name}</extra>",
                )
            if curve == "pr":
                fig.add_hline(y=baseline, line_dash="dot", line_color=MUTED)
            else:
                fig.add_shape(
                    type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dot", "color": MUTED}
                )
            fig.update_xaxes(
                range=[0, 1], title="Recall" if curve == "pr" else "False-positive rate"
            )
            fig.update_yaxes(
                range=[0, 1.02], title="Precision" if curve == "pr" else "True-positive rate"
            )
            chart(fig, height=285, key=curve)


def score_csv(model: FraudModel, holdout: pd.DataFrame) -> None:
    st.header("Score a CSV")
    st.write(
        f"Upload up to {MAX_BATCH:,} transactions. The entire file is validated before scoring."
    )
    template = holdout.head(3)[FIELDS].copy()
    template["timestamp"] = template.timestamp.map(lambda value: value.isoformat())
    st.download_button(
        "Download example CSV",
        template.to_csv(index=False),
        file_name="fraudshield-example.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader(
        "Transactions CSV", type=["csv"], help="Use the example column names and UTF-8 encoding."
    )
    if uploaded is None:
        return
    try:
        rows = read_batch(uploaded.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return
    with st.spinner("Scoring transactions…"):
        results = model.predict(rows)
    scores = pd.DataFrame(
        [
            {**row, "risk_score": result["risk_score"], "flagged": result["flagged"]}
            for row, result in zip(rows, results, strict=True)
        ]
    )
    st.success(f"Scored {len(scores):,} transactions. {scores.flagged.sum():,} flagged for review.")
    st.dataframe(
        scores,
        hide_index=True,
        width="stretch",
        column_config={"risk_score": st.column_config.NumberColumn("Risk score", format="percent")},
    )
    st.download_button(
        "Download scored CSV",
        scores.to_csv(index=False),
        file_name="fraudshield-predictions.csv",
        mime="text/csv",
        type="primary",
    )


def main() -> None:
    st.set_page_config(page_title="FraudShield", page_icon=":material/shield:", layout="wide")
    st.markdown(SHELL, unsafe_allow_html=True)
    try:
        model = get_model()
    except FileNotFoundError:
        st.error("Model artifact missing. Run `uv run python -m fraudshield.train` and reload.")
        st.stop()
    report = model.report
    holdout = model.holdout.assign(timestamp=pd.to_datetime(model.holdout.timestamp, utc=True))
    tabs = st.tabs(["Overview", "Score transaction", "Model comparison", "CSV batch"])
    with tabs[0]:
        overview(holdout, report)
    with tabs[1]:
        score_transaction(model, holdout, report["threshold"])
    with tabs[2]:
        compare_models(report, float(holdout.is_fraud.mean()))
    with tabs[3]:
        score_csv(model, holdout)


if __name__ == "__main__":
    main()
