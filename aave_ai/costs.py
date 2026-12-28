def pip_size(pair):
    """Conventional FX pip size for major currency pairs."""
    quote = pair.replace("/", "").upper()[-3:]
    return 0.01 if quote == "JPY" else 0.0001


def estimate_round_trip_cost_pips(
    spread_pips=1.5,
    slippage_pips_per_side=0.2,
    commission_pips=0.0,
    swap_pips_per_day=0.0,
    holding_hours=0.0,
):
    """Transparent user-configured estimate, not a broker quote."""
    return (
        max(0.0, float(spread_pips))
        + 2 * max(0.0, float(slippage_pips_per_side))
        + max(0.0, float(commission_pips))
        + max(0.0, float(swap_pips_per_day)) * max(0.0, float(holding_hours)) / 24.0
    )


def cost_in_r(pair, risk_price, **costs):
    if risk_price <= 0:
        return 0.0
    return estimate_round_trip_cost_pips(**costs) * pip_size(pair) / float(risk_price)
