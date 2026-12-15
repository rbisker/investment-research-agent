"""Deterministic Python financial compute layer using exact Decimal arithmetic."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from research_agent.schemas import (
    AdjustmentLineItem,
    NormalizedFinancials,
    ResearchState,
)
from research_agent.tools import verify_ebit_bridge

logger = logging.getLogger(__name__)

TreatmentType = Literal["ADDED_BACK", "DEDUCTED_AS_REAL_COST", "EXCLUDED"]
VALID_TREATMENTS: frozenset[str] = frozenset(
    {"ADDED_BACK", "DEDUCTED_AS_REAL_COST", "EXCLUDED"}
)

_SBC_PATTERN = re.compile(r"\b(sbc|stock[- ]based|share[- ]based)\b", re.IGNORECASE)
_CAP_SOFTWARE_AMORT_PATTERN = re.compile(
    r"amortization.*(software|internal[- ]use|development)|"
    r"(software|internal[- ]use|development).*amortization",
    re.IGNORECASE,
)

_CONTEXT_METRIC_KEYS: tuple[str, ...] = (
    "revenue_millions",
    "revenue_ytd_millions",
    "revenue",
    "dso_days",
    "prior_dso_days",
    "dso_prior_days",
    "ar_yoy_pct",
    "revenue_yoy_pct",
    "sbc_millions",
    "sbc_ytd_millions",
    "ocf_millions",
    "capex_millions",
    "capitalized_software_millions",
)


def _is_ytd_cash_flow_basis(basis: Any) -> bool:
    """Return True when ``cash_flow_period_basis`` indicates a multi-quarter YTD period."""
    if not isinstance(basis, str):
        return False
    normalized = basis.strip().upper()
    if not normalized or normalized in {"3M", "QUARTERLY", "STANDALONE"}:
        return False
    return "YTD" in normalized or normalized in {"6M", "9M", "12M"}


def _to_decimal(value: float | str | Decimal, field_name: str = "value") -> Decimal:
    """Convert a numeric value to a finite ``Decimal``."""
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be numeric, got bool.")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{field_name} must be finite, got {value!r}.")
        return value
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    try:
        dec = Decimal(str(value))
    except Exception as exc:
        raise ValueError(f"{field_name} could not be converted to Decimal: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    return dec


def _quantize_float(value: Decimal, places: int = 2) -> float:
    """Round a ``Decimal`` half-up to ``places`` decimal digits and return ``float``."""
    quant = Decimal(1) if places <= 0 else Decimal(f"1.{'0' * places}")
    return float(value.quantize(quant, rounding=ROUND_HALF_UP))


def _is_sbc_item(item_name: str) -> bool:
    """Return True if ``item_name`` represents stock-based compensation."""
    return bool(_SBC_PATTERN.search(item_name))


def _is_cap_software_amort_item(item_name: str) -> bool:
    """Return True if ``item_name`` represents capitalized software amortization."""
    return bool(_CAP_SOFTWARE_AMORT_PATTERN.search(item_name))


def recompute_house_adjusted_ebit(
    gaap_operating_income: float,
    adjustments: Sequence[AdjustmentLineItem],
) -> float:
    """Deterministically compute ``house_adjusted_ebit`` using ``verify_ebit_bridge``.

    Uses exact ``Decimal`` arithmetic (via ``verify_ebit_bridge``) with all values
    denominated in ``$M`` under a signed pre-tax EBIT bridge convention:

    - ``gaap_operating_income``: Reported GAAP operating income (EBIT) in ``$M``
      (``+`` operating profit, ``-`` operating loss).
    - ``AdjustmentLineItem.amount_millions``: Signed pre-tax EBIT bridge impact
      in ``$M`` (``+`` for expenses management adds back to increase Non-GAAP
      EBIT, ``-`` for non-operating gains or expense reversals/credits).
    - Only items with ``treatment == 'ADDED_BACK'`` are added to
      ``gaap_operating_income``. Items classified as ``DEDUCTED_AS_REAL_COST``
      or ``EXCLUDED`` contribute ``$0`` to the bridge because GAAP operating
      income already reflects those expenses.
    """
    allowed_add_backs = [
        float(_to_decimal(item.amount_millions, f"adjustments[{idx}].amount_millions"))
        for idx, item in enumerate(adjustments)
        if item.treatment == "ADDED_BACK"
    ]
    gaap_clean = float(_to_decimal(gaap_operating_income, "gaap_operating_income"))
    return float(
        verify_ebit_bridge.invoke(
            {"gaap_ebit": gaap_clean, "adjustments": allowed_add_backs}
        )
    )


def recompute_house_free_cash_flow(
    operating_cash_flow: float,
    capex: float,
    sbc: float = 0.0,
    capitalized_software: float = 0.0,
) -> float:
    """Compute ``house_free_cash_flow`` in ``$M`` using exact ``Decimal`` arithmetic.

    Follows strict GAAP Cash Flow Statement sign conventions without ``abs()``
    coercion so legitimate reversals and disposal inflows are preserved:

    - ``operating_cash_flow``: Signed cash flow from operating activities in
      ``$M`` (``+`` inflow, ``-`` outflow).
    - ``capex``: Signed investing cash flow in ``$M`` (``-`` for capital
      expenditure outflows, ``+`` for rare net disposal or reimbursement
      inflows).
    - ``capitalized_software``: Signed investing cash flow in ``$M`` (``-`` for
      capitalized software development outflows, ``+`` for rare net disposal
      inflows).
    - ``sbc``: Signed GAAP OCF non-cash reconciliation line in ``$M`` (``+``
      for net SBC expense added back in OCF, ``-`` for rare net SBC forfeiture
      reversals).

    Formula:
        ``House FCF = operating_cash_flow + capex + capitalized_software - sbc``
    """
    ocf_dec = _to_decimal(operating_cash_flow, "operating_cash_flow")
    capex_dec = _to_decimal(capex, "capex")
    cap_sw_dec = _to_decimal(capitalized_software, "capitalized_software")
    sbc_dec = _to_decimal(sbc, "sbc")
    return float(ocf_dec + capex_dec + cap_sw_dec - sbc_dec)


def enforce_house_addback_rules(
    adjustments: Sequence[AdjustmentLineItem],
) -> tuple[list[AdjustmentLineItem], list[str]]:
    """Enforce mandatory house accounting rules on LLM-extracted adjustments.

    Preserves each item's signed ``amount_millions`` (in ``$M``) while
    enforcing classification discipline:

    - Stock-based compensation (SBC) can never be ``ADDED_BACK``; any SBC item
      marked ``ADDED_BACK`` is coerced to ``DEDUCTED_AS_REAL_COST``.
    - Amortization of capitalized internal-use or development software can never
      be ``ADDED_BACK``; any matching item marked ``ADDED_BACK`` is coerced to
      ``EXCLUDED``.

    Returns ``(validated_adjustments, audit_messages)``.
    """
    updated: list[AdjustmentLineItem] = []
    audit_log: list[str] = []

    for item in adjustments:
        if _is_sbc_item(item.item_name) and item.treatment == "ADDED_BACK":
            coerced = item.model_copy(
                update={
                    "treatment": "DEDUCTED_AS_REAL_COST",
                    "rationale": (
                        f"{item.rationale} [House Rule Enforcement: SBC coerced from "
                        "ADDED_BACK to DEDUCTED_AS_REAL_COST]"
                    ),
                }
            )
            updated.append(AdjustmentLineItem.model_validate(coerced))
            audit_log.append(
                f"House rule enforced on '{item.item_name}': reclassified "
                "ADDED_BACK -> DEDUCTED_AS_REAL_COST."
            )
        elif (
            _is_cap_software_amort_item(item.item_name)
            and item.treatment == "ADDED_BACK"
            and item.amount_millions > 0
        ):
            coerced = item.model_copy(
                update={
                    "treatment": "EXCLUDED",
                    "rationale": (
                        f"{item.rationale} [House Rule Enforcement: Capitalized software "
                        "amortization coerced from ADDED_BACK to EXCLUDED]"
                    ),
                }
            )
            updated.append(AdjustmentLineItem.model_validate(coerced))
            audit_log.append(
                f"House rule enforced on '{item.item_name}': reclassified "
                "ADDED_BACK -> EXCLUDED."
            )
        else:
            updated.append(AdjustmentLineItem.model_validate(item))

    return updated, audit_log


def _find_adjustment_index(adjustments: Sequence[AdjustmentLineItem], item_name: str) -> int:
    """Locate a single adjustment index by exact or unique substring match."""
    target = item_name.strip().lower()
    if not target:
        raise ValueError("Adjustment item_name must be non-empty.")

    for idx, item in enumerate(adjustments):
        if item.item_name.strip().lower() == target:
            return idx

    partial_matches = [
        idx for idx, item in enumerate(adjustments) if target in item.item_name.strip().lower()
    ]
    if len(partial_matches) == 1:
        return partial_matches[0]
    if len(partial_matches) > 1:
        matched_names = [adjustments[idx].item_name for idx in partial_matches]
        raise ValueError(
            f"Ambiguous adjustment override '{item_name}' matched multiple items: {matched_names}"
        )
    raise KeyError(f"Adjustment line item '{item_name}' not found.")


def override_adjustment_item(
    adjustments: Sequence[AdjustmentLineItem],
    item_name: str,
    *,
    amount_millions: float | None = None,
    treatment: TreatmentType | None = None,
    rationale: str | None = None,
    filing_citation: str | None = None,
) -> tuple[list[AdjustmentLineItem], list[str]]:
    """Override fields on a matching adjustment line item and return an audit trail.

    Matches ``item_name`` case-insensitively (exact match first, otherwise unique
    substring match). ``amount_millions`` uses the signed pre-tax EBIT bridge
    convention in ``$M`` (``+`` expense add-back, ``-`` gain/reversal). Raises
    ``KeyError`` if no item matches and ``ValueError`` if ``item_name`` is empty,
    ambiguous, or ``treatment`` is invalid.
    """
    updated = [AdjustmentLineItem.model_validate(item) for item in adjustments]
    idx = _find_adjustment_index(updated, item_name)
    existing = updated[idx]

    changes: dict[str, Any] = {}
    diff_notes: list[str] = []

    if amount_millions is not None:
        clean_amount = float(_to_decimal(amount_millions, f"{item_name}.amount_millions"))
        if clean_amount != existing.amount_millions:
            diff_notes.append(f"amount_millions {existing.amount_millions} -> {clean_amount}")
        changes["amount_millions"] = clean_amount

    if treatment is not None:
        if treatment not in VALID_TREATMENTS:
            raise ValueError(
                f"Invalid treatment '{treatment}' for '{item_name}'. "
                f"Expected one of {sorted(VALID_TREATMENTS)}."
            )
        if treatment != existing.treatment:
            diff_notes.append(f"treatment {existing.treatment} -> {treatment}")
        changes["treatment"] = treatment

    if filing_citation is not None:
        changes["filing_citation"] = filing_citation
        if filing_citation != existing.filing_citation:
            diff_notes.append(f"filing_citation updated to '{filing_citation}'")

    if rationale is not None:
        changes["rationale"] = rationale
    elif diff_notes:
        changes["rationale"] = (
            f"{existing.rationale} [Programmatic Override: {', '.join(diff_notes)}]"
        )

    if changes:
        updated[idx] = AdjustmentLineItem.model_validate(existing.model_copy(update=changes))

    audit_log: list[str] = []
    if diff_notes:
        audit_log.append(
            f"Programmatic override on '{existing.item_name}': {', '.join(diff_notes)}."
        )
    elif changes:
        audit_log.append(f"Programmatic override on '{existing.item_name}': metadata updated.")

    return updated, audit_log


def reclassify_adjustment(
    adjustments: Sequence[AdjustmentLineItem],
    item_name: str,
    treatment: TreatmentType,
    rationale: str | None = None,
) -> tuple[list[AdjustmentLineItem], list[str]]:
    """Reclassify an adjustment item's accounting treatment and record an audit entry.

    Valid treatments are ``ADDED_BACK`` (included in EBIT bridge),
    ``DEDUCTED_AS_REAL_COST`` (``$0`` EBIT bridge impact), and ``EXCLUDED``
    (``$0`` EBIT bridge impact). Returns ``(updated_adjustments, audit_messages)``.
    """
    return override_adjustment_item(
        adjustments,
        item_name,
        treatment=treatment,
        rationale=rationale,
    )


def compute_derived_metrics(
    financials: NormalizedFinancials,
    context_metrics: Mapping[str, float | str] | None = None,
) -> dict[str, float | str]:
    """Compute deterministic derived financial ratios and deltas via ``Decimal``.

    Monetary amounts are denominated in ``$M``, margins and SBC intensity in
    percentage points (rounded half-up to 2 decimal places), DSO deltas in days
    (2 decimal places), and AR-vs-revenue growth spreads in basis points (1
    decimal place). Preserves signed values for ``ebit_adjustment_delta``,
    ``total_allowed_addbacks``, ``total_excluded_addbacks``, and ``sbc_millions``,
    as well as string metadata such as ``cash_flow_period_basis``.
    """
    metrics: dict[str, float | str] = {}
    for key, val in financials.extra_metrics.items():
        if isinstance(val, str):
            metrics[key] = val
        else:
            metrics[key] = float(_to_decimal(val, f"extra_metrics[{key}]"))

    if context_metrics:
        for key, val in context_metrics.items():
            if isinstance(val, str):
                metrics[key] = val
            else:
                metrics[key] = float(_to_decimal(val, f"context_metrics[{key}]"))

    gaap_dec = _to_decimal(financials.gaap_operating_income, "gaap_operating_income")
    house_ebit_dec = _to_decimal(financials.house_adjusted_ebit, "house_adjusted_ebit")
    house_fcf_dec = _to_decimal(financials.house_free_cash_flow, "house_free_cash_flow")

    metrics["ebit_adjustment_delta"] = float(house_ebit_dec - gaap_dec)

    excluded_total = Decimal(0)
    allowed_total = Decimal(0)
    sbc_from_items = Decimal(0)
    found_sbc_item = False

    for item in financials.adjustments:
        amt = _to_decimal(item.amount_millions, f"adjustment[{item.item_name}]")
        if item.treatment == "ADDED_BACK":
            allowed_total += amt
        else:
            excluded_total += amt
        if _is_sbc_item(item.item_name):
            sbc_from_items += amt
            found_sbc_item = True

    metrics["total_allowed_addbacks"] = float(allowed_total)
    metrics["total_excluded_addbacks"] = float(excluded_total)

    if "sbc_millions" not in metrics and found_sbc_item:
        metrics["sbc_millions"] = float(sbc_from_items)

    cf_basis = metrics.get("cash_flow_period_basis")
    is_ytd_cf = _is_ytd_cash_flow_basis(cf_basis)

    revenue_val = metrics.get("revenue_millions", metrics.get("revenue"))
    if revenue_val is not None and not isinstance(revenue_val, str):
        rev_dec = _to_decimal(revenue_val, "revenue_millions")
        if rev_dec > Decimal(0):
            hundred = Decimal(100)
            metrics["gaap_operating_margin_pct"] = _quantize_float(
                (gaap_dec / rev_dec) * hundred, 2
            )
            metrics["house_adjusted_ebit_margin_pct"] = _quantize_float(
                (house_ebit_dec / rev_dec) * hundred, 2
            )

            if not is_ytd_cf:
                metrics["house_fcf_margin_pct"] = _quantize_float(
                    (house_fcf_dec / rev_dec) * hundred, 2
                )

            if found_sbc_item:
                metrics["sbc_pct_of_revenue"] = _quantize_float(
                    (sbc_from_items / rev_dec) * hundred, 2
                )
            elif "sbc_millions" in metrics and not isinstance(metrics["sbc_millions"], str) and not is_ytd_cf:
                sbc_dec = _to_decimal(metrics["sbc_millions"], "sbc_millions")
                metrics["sbc_pct_of_revenue"] = _quantize_float(
                    (sbc_dec / rev_dec) * hundred, 2
                )

    if is_ytd_cf:
        ytd_rev_val = metrics.get("revenue_ytd_millions", metrics.get("ytd_revenue_millions"))
        if ytd_rev_val is not None and not isinstance(ytd_rev_val, str):
            ytd_rev_dec = _to_decimal(ytd_rev_val, "revenue_ytd_millions")
            if ytd_rev_dec > Decimal(0):
                hundred = Decimal(100)
                metrics["house_fcf_margin_pct"] = _quantize_float(
                    (house_fcf_dec / ytd_rev_dec) * hundred, 2
                )
                if not found_sbc_item and "sbc_millions" in metrics and not isinstance(metrics["sbc_millions"], str):
                    sbc_dec = _to_decimal(metrics["sbc_millions"], "sbc_millions")
                    metrics["sbc_pct_of_revenue"] = _quantize_float(
                        (sbc_dec / ytd_rev_dec) * hundred, 2
                    )
            else:
                metrics.pop("house_fcf_margin_pct", None)
        else:
            # Never divide YTD Free Cash Flow by 3-month quarterly revenue
            metrics.pop("house_fcf_margin_pct", None)
            if not found_sbc_item:
                metrics.pop("sbc_pct_of_revenue", None)

    prior_dso = metrics.get("prior_dso_days", metrics.get("dso_prior_days"))
    if "dso_days" in metrics and prior_dso is not None:
        dso_delta = _to_decimal(metrics["dso_days"], "dso_days") - _to_decimal(
            prior_dso, "prior_dso_days"
        )
        metrics["dso_delta_days"] = _quantize_float(dso_delta, 2)

    if "ar_yoy_pct" in metrics and "revenue_yoy_pct" in metrics:
        spread = (
            _to_decimal(metrics["ar_yoy_pct"], "ar_yoy_pct")
            - _to_decimal(metrics["revenue_yoy_pct"], "revenue_yoy_pct")
        ) * Decimal(100)
        metrics["ar_vs_revenue_growth_spread_bps"] = _quantize_float(spread, 1)

    return metrics


def _coerce_ad_hoc_adjustment(raw: AdjustmentLineItem | Mapping[str, Any]) -> AdjustmentLineItem:
    """Convert a dict or ``AdjustmentLineItem`` into a validated ``AdjustmentLineItem``."""
    if isinstance(raw, AdjustmentLineItem):
        return AdjustmentLineItem.model_validate(raw)
    payload = dict(raw)
    payload.setdefault("rationale", "Programmatic ad-hoc adjustment applied by compute layer.")
    payload.setdefault("filing_citation", "Programmatic Override")
    return AdjustmentLineItem.model_validate(payload)


def apply_financial_overrides(
    financials: NormalizedFinancials | Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
    *,
    enforce_house_rules: bool = True,
) -> tuple[NormalizedFinancials, list[str]]:
    """Apply house rules, programmatic overrides, and deterministic EBIT/FCF math.

    All monetary quantities are in ``$M`` and computed via exact ``Decimal``
    operations:

    - Recomputes ``house_adjusted_ebit`` using ``recompute_house_adjusted_ebit``
      (signed pre-tax bridge impact on ``ADDED_BACK`` items only).
    - When ``house_free_cash_flow`` is not explicitly overridden and any cash-flow
      input (``ocf_millions``, ``capex_millions``,
      ``capitalized_software_millions``, or ``sbc_millions``) is supplied in
      ``overrides``, recomputes ``house_free_cash_flow`` via
      ``recompute_house_free_cash_flow`` whenever ``ocf_millions`` is available
      (either from ``overrides`` or already stored in ``extra_metrics``), using
      GAAP Cash Flow Statement sign conventions (``+`` OCF inflows, ``-`` CapEx
      and capitalized software investing outflows, ``+`` SBC non-cash OCF
      add-back or ``-`` net SBC forfeiture reversal).

    Returns:
        tuple[NormalizedFinancials, list[str]]: The finalized financial model
        and the list of human-readable audit trail messages.
    """
    model = NormalizedFinancials.model_validate(financials)
    audit_trail: list[str] = []

    adjustments = [AdjustmentLineItem.model_validate(item) for item in model.adjustments]
    if enforce_house_rules:
        adjustments, rule_audit = enforce_house_addback_rules(adjustments)
        audit_trail.extend(rule_audit)

    period = model.period
    gaap_ebit = model.gaap_operating_income
    house_fcf = model.house_free_cash_flow
    red_flags = list(model.accounting_red_flags)
    extra_metrics = dict(model.extra_metrics)
    override_dict = dict(overrides) if overrides else {}

    if "period" in override_dict and override_dict["period"] is not None:
        new_period = str(override_dict["period"])
        if new_period != period:
            audit_trail.append(f"Programmatic override on 'period': {period} -> {new_period}.")
        period = new_period

    if (
        "gaap_operating_income" in override_dict
        and override_dict["gaap_operating_income"] is not None
    ):
        new_gaap = float(
            _to_decimal(override_dict["gaap_operating_income"], "gaap_operating_income")
        )
        if new_gaap != gaap_ebit:
            audit_trail.append(
                f"Programmatic override on 'gaap_operating_income': {gaap_ebit} -> {new_gaap}."
            )
        gaap_ebit = new_gaap

    if "extra_metrics" in override_dict and isinstance(override_dict["extra_metrics"], Mapping):
        for k, v in override_dict["extra_metrics"].items():
            metric_key = str(k)
            new_val: float | str = (
                v if isinstance(v, str) else float(_to_decimal(v, f"extra_metrics[{metric_key}]"))
            )
            old_val = extra_metrics.get(metric_key)
            if old_val != new_val:
                audit_trail.append(
                    f"Programmatic override on 'extra_metrics[{metric_key}]': {old_val} -> {new_val}."
                )
            extra_metrics[metric_key] = new_val

    for key in _CONTEXT_METRIC_KEYS:
        if key in override_dict and override_dict[key] is not None:
            new_val = float(_to_decimal(override_dict[key], key))
            old_val = extra_metrics.get(key)
            if old_val != new_val:
                audit_trail.append(
                    f"Programmatic override on '{key}': {old_val} -> {new_val}."
                )
            extra_metrics[key] = new_val

    adj_overrides = override_dict.get("adjustment_overrides")
    if isinstance(adj_overrides, Mapping):
        for item_name, spec in adj_overrides.items():
            if isinstance(spec, Mapping):
                adjustments, item_audit = override_adjustment_item(
                    adjustments,
                    str(item_name),
                    amount_millions=spec.get("amount_millions"),
                    treatment=spec.get("treatment"),
                    rationale=spec.get("rationale"),
                    filing_citation=spec.get("filing_citation"),
                )
            elif isinstance(spec, str) and spec in VALID_TREATMENTS:
                adjustments, item_audit = reclassify_adjustment(
                    adjustments,
                    str(item_name),
                    treatment=spec,  # type: ignore[arg-type]
                )
            elif isinstance(spec, (int, float, Decimal)) and not isinstance(spec, bool):
                adjustments, item_audit = override_adjustment_item(
                    adjustments,
                    str(item_name),
                    amount_millions=float(_to_decimal(spec, str(item_name))),
                )
            else:
                raise ValueError(
                    f"Unsupported adjustment override spec for '{item_name}': {spec!r}"
                )
            audit_trail.extend(item_audit)
    elif isinstance(adj_overrides, Sequence) and not isinstance(adj_overrides, (str, bytes)):
        for entry in adj_overrides:
            if not isinstance(entry, Mapping) or "item_name" not in entry:
                raise ValueError(
                    f"List entry in adjustment_overrides must be a mapping with 'item_name': {entry!r}"
                )
            adjustments, item_audit = override_adjustment_item(
                adjustments,
                str(entry["item_name"]),
                amount_millions=entry.get("amount_millions"),
                treatment=entry.get("treatment"),
                rationale=entry.get("rationale"),
                filing_citation=entry.get("filing_citation"),
            )
            audit_trail.extend(item_audit)

    reclassify_map = override_dict.get("reclassify")
    if isinstance(reclassify_map, Mapping):
        for item_name, new_treatment in reclassify_map.items():
            adjustments, item_audit = reclassify_adjustment(
                adjustments,
                str(item_name),
                treatment=new_treatment,
            )
            audit_trail.extend(item_audit)

    ad_hoc_items = override_dict.get("add_adjustments") or override_dict.get(
        "ad_hoc_adjustments"
    )
    if ad_hoc_items:
        for raw_item in ad_hoc_items:
            coerced_item = _coerce_ad_hoc_adjustment(raw_item)
            adjustments.append(coerced_item)
            audit_trail.append(
                f"Added ad-hoc adjustment '{coerced_item.item_name}' "
                f"({coerced_item.amount_millions}M, {coerced_item.treatment})."
            )

    if (
        "house_free_cash_flow" in override_dict
        and override_dict["house_free_cash_flow"] is not None
    ):
        new_fcf = float(
            _to_decimal(override_dict["house_free_cash_flow"], "house_free_cash_flow")
        )
        if new_fcf != house_fcf:
            audit_trail.append(
                f"Programmatic override on 'house_free_cash_flow': {house_fcf} -> {new_fcf}."
            )
        house_fcf = new_fcf
    elif "ocf_millions" in extra_metrics and not isinstance(extra_metrics["ocf_millions"], str):
        ocf_val = extra_metrics["ocf_millions"]
        capex_val = extra_metrics.get("capex_millions", 0.0)
        cap_sw_val = extra_metrics.get("capitalized_software_millions", 0.0)
        cf_basis_raw = extra_metrics.get("cash_flow_period_basis")
        is_ytd_cf = _is_ytd_cash_flow_basis(cf_basis_raw)
        sbc_from_adjustments = sum(
            (
                _to_decimal(a.amount_millions, a.item_name)
                for a in adjustments
                if _is_sbc_item(a.item_name)
            ),
            Decimal(0),
        )
        has_explicit_ytd_sbc = "sbc_ytd_millions" in extra_metrics
        has_explicit_cf_sbc = has_explicit_ytd_sbc or ("sbc_millions" in extra_metrics)

        if not is_ytd_cf or has_explicit_cf_sbc:
            sbc_val: float | Decimal = (
                extra_metrics.get("sbc_ytd_millions", extra_metrics.get("sbc_millions", 0.0))
                if is_ytd_cf
                else extra_metrics.get("sbc_millions", sbc_from_adjustments)
            )
            recomputed_fcf = recompute_house_free_cash_flow(
                operating_cash_flow=ocf_val,
                capex=0.0 if isinstance(capex_val, str) else capex_val,
                sbc=0.0 if isinstance(sbc_val, str) else sbc_val,
                capitalized_software=0.0 if isinstance(cap_sw_val, str) else cap_sw_val,
            )
            if recomputed_fcf != house_fcf:
                msg = f"Recomputed house_free_cash_flow from {house_fcf} to {recomputed_fcf}."
                logger.warning("%s", msg)
                audit_trail.append(msg)
            house_fcf = recomputed_fcf

            # Genuine math sanity checks on extracted Cash Flow inputs
            if (
                not isinstance(capex_val, str)
                and _to_decimal(capex_val, "capex_millions") > Decimal(0)
                and "capex_millions" not in override_dict
            ):
                sign_msg = (
                    f"Math check warning: capex_millions is positive (+{capex_val}M); "
                    "verify whether this is a rare net disposal/reimbursement inflow or a sign error."
                )
                logger.warning("%s", sign_msg)
                audit_trail.append(sign_msg)

            if (
                not isinstance(cap_sw_val, str)
                and _to_decimal(cap_sw_val, "capitalized_software_millions") > Decimal(0)
                and "capitalized_software_millions" not in override_dict
            ):
                sw_sign_msg = (
                    f"Math check warning: capitalized_software_millions is positive (+{cap_sw_val}M); "
                    "verify whether outflows were omitted as negative GAAP investing cash flows."
                )
                logger.warning("%s", sw_sign_msg)
                audit_trail.append(sw_sign_msg)

            if is_ytd_cf and not has_explicit_ytd_sbc and sbc_from_adjustments > Decimal(0):
                rev_3m = extra_metrics.get("revenue_millions")
                rev_ytd = extra_metrics.get("revenue_ytd_millions", extra_metrics.get("ytd_revenue_millions"))
                sbc_cf_raw = extra_metrics.get("sbc_millions")
                if (
                    isinstance(rev_3m, (int, float))
                    and isinstance(rev_ytd, (int, float))
                    and rev_3m > 0
                    and rev_ytd > rev_3m * 1.5
                    and isinstance(sbc_cf_raw, (int, float))
                    and abs(_to_decimal(sbc_cf_raw, "sbc_millions") - sbc_from_adjustments)
                    <= Decimal("0.01")
                ):
                    mix_msg = (
                        f"Math check warning: cash_flow_period_basis is {cf_basis_raw}, but "
                        f"extra_metrics['sbc_millions'] ({sbc_cf_raw}M) equals 3M Income Statement SBC "
                        f"while YTD revenue ({rev_ytd}M) > 1.5x 3M revenue ({rev_3m}M); "
                        "verify YTD Cash Flow Statement SBC."
                    )
                    logger.warning("%s", mix_msg)
                    audit_trail.append(mix_msg)
        else:
            missing_sbc_msg = (
                f"Math check note: cash_flow_period_basis is {cf_basis_raw} with ocf_millions={ocf_val}M, "
                "but no YTD Cash Flow SBC (`sbc_millions` / `sbc_ytd_millions`) was provided; "
                "skipping FCF recomputation to avoid mixing 3M SBC with YTD OCF."
            )
            logger.warning("%s", missing_sbc_msg)
            audit_trail.append(missing_sbc_msg)

    if "accounting_red_flags" in override_dict and isinstance(
        override_dict["accounting_red_flags"], Sequence
    ):
        red_flags = [str(flag) for flag in override_dict["accounting_red_flags"]]
        audit_trail.append("Replaced accounting_red_flags via programmatic override.")

    if "add_red_flags" in override_dict and isinstance(
        override_dict["add_red_flags"], Sequence
    ):
        for flag in override_dict["add_red_flags"]:
            flag_str = str(flag)
            if flag_str not in red_flags:
                red_flags.append(flag_str)
                audit_trail.append(f"Added accounting red flag: {flag_str}")

    recomputed_ebit = recompute_house_adjusted_ebit(gaap_ebit, adjustments)
    if recomputed_ebit != model.house_adjusted_ebit:
        audit_trail.append(
            f"Recomputed house_adjusted_ebit from {model.house_adjusted_ebit} "
            f"to {recomputed_ebit} via verify_ebit_bridge."
        )

    for entry in audit_trail:
        audit_flag = f"[Audit] {entry}"
        if audit_flag not in red_flags:
            red_flags.append(audit_flag)

    preliminary = NormalizedFinancials(
        ticker=model.ticker,
        period=period,
        gaap_operating_income=gaap_ebit,
        house_adjusted_ebit=recomputed_ebit,
        house_free_cash_flow=house_fcf,
        adjustments=adjustments,
        accounting_red_flags=red_flags,
        extra_metrics=extra_metrics,
    )
    derived_metrics = compute_derived_metrics(preliminary)

    finalized = preliminary.model_copy(update={"extra_metrics": derived_metrics})
    return NormalizedFinancials.model_validate(finalized), audit_trail


def compute_financials_node(state: ResearchState) -> dict[str, Any]:
    """LangGraph node that deterministically normalizes and verifies financials.

    Reads ``state['financials']`` and optional ``state['financial_overrides']``,
    applies house rules, signed ``Decimal`` EBIT/FCF recomputation, and derived
    metrics without LLM calls, and writes the validated ``NormalizedFinancials``
    to ``state['financials']`` (or records a readable error in ``state['errors']``).
    """
    if state.get("halted_reason"):
        return {}

    financials = state.get("financials")
    if financials is None:
        msg = "compute_financials_node skipped: state['financials'] is None."
        logger.warning("%s", msg)
        return {
            "errors": [msg]
        }

    try:
        overrides = state.get("financial_overrides")
        normalized, audit_trail = apply_financial_overrides(financials, overrides)
        result: dict[str, Any] = {"financials": normalized}
        if audit_trail:
            result["audit_trail"] = audit_trail
        return result
    except Exception as exc:  # noqa: BLE001
        msg = f"compute_financials_node failed: {exc}"
        logger.error("%s", msg)
        return {
            "errors": [msg],
        }
