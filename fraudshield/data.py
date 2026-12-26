"""Generate point-in-time inputs for a synthetic card authorization experiment."""

import numpy as np
import pandas as pd

CHANNELS = ("online", "store", "atm")
CATEGORIES = ("retail", "travel", "grocery", "electronics", "services")


def generate(n: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """Return UTC-ordered synthetic transactions with overlapping classes."""
    if n < 1:
        raise ValueError("Generate at least one transaction.")
    rng = np.random.default_rng(seed)
    hours = np.arange(24)
    hour_weights = 0.2 + np.exp(-0.5 * ((hours - 14) / 5) ** 2)
    seconds = np.sort(
        rng.integers(0, 120, n) * 86_400
        + rng.choice(hours, n, p=hour_weights / hour_weights.sum()) * 3_600
        + rng.integers(0, 3_600, n)
    )
    timestamp = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(seconds, unit="s")
    timestamp += pd.to_timedelta(np.arange(n), unit="us")
    day = seconds / 86_400

    online_share = 0.55 + 0.10 * day / 120
    selector = rng.random(n)
    channel = np.where(selector < online_share, "online", np.where(selector < 0.94, "store", "atm"))
    online = channel == "online"
    category = rng.choice(CATEGORIES, n, p=[0.29, 0.09, 0.25, 0.13, 0.24])
    category = np.where(channel == "atm", "services", category)
    account_history = rng.normal(0, 1, n)
    typical_amount = np.clip(np.exp(3.9 + 0.65 * account_history), 5, 2_000)
    merchant_multiplier = np.select(
        [category == "travel", category == "electronics", category == "grocery"],
        [2.35, 1.75, 0.62],
        default=1.0,
    )
    amount = np.clip(typical_amount * merchant_multiplier * rng.lognormal(0, 0.9, n), 0.5, 20_000)
    amount = np.where(channel == "atm", np.clip(np.round(amount / 20) * 20, 20, 800), amount)
    international = rng.random(n) < (0.05 + 0.07 * (category == "travel") + 0.035 * online)
    distance = np.clip(rng.lognormal(2.1, 1.4, n) * np.where(international, 115, 1), 0, 20_000)
    new_device = rng.random(n) < (0.04 + 0.10 * online)
    velocity = rng.poisson(np.exp(-0.52 + 0.55 * account_history) * np.where(online, 1.8, 1.0))
    age = np.clip(rng.lognormal(5.7, 1.6, n).astype(int), 1, 7_300)

    ratio = amount / typical_amount
    off_hours = (seconds // 3_600 % 24) < 6
    # Draw the label last, with interaction effects and noise shared across both classes.
    log_odds = (
        -6.5
        + 0.35 * day / 120
        + 1.1 * new_device
        + 0.8 * international
        + 0.55 * off_hours
        + 0.55 * (age < 35)
        + 0.24 * np.minimum(velocity, 8)
        + 0.40 * np.clip(np.log(ratio), -1, 3)
        + 2.25 * (new_device & (ratio > 2.5))
        + 2.15 * (online & (velocity >= 4) & (ratio < 0.65))
        + 1.65 * (international & (distance > 1_000) & (category != "travel"))
        + rng.normal(0, 0.65, n)
    )
    return pd.DataFrame(
        {
            "timestamp": timestamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "amount": amount.round(2),
            "avg_amount_30d": typical_amount.round(2),
            "transactions_1h": velocity,
            "account_age_days": age,
            "distance_km": distance.round(2),
            "new_device": new_device,
            "international": international,
            "channel": channel,
            "merchant_category": category,
            "is_fraud": (rng.random(n) < 1 / (1 + np.exp(-log_odds))).astype(np.int8),
        }
    )
