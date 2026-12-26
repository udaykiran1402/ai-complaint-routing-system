"""Responsive, escaped metric cards for the Streamlit dashboard."""
from html import escape


METRIC_CARD_CSS = """
.complaint-metrics {
    display: flex;
    flex-wrap: wrap;
    align-items: stretch;
    gap: 0.75rem;
    margin: 0 0 0.35rem;
    padding: 0;
    width: 100%;
    min-width: 0;
}
.complaint-metric {
    box-sizing: border-box;
    flex: 1 1 10.25rem;
    min-width: 0;
    max-width: 100%;
    border: 1px solid rgba(125,145,170,.30);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
}
.complaint-metric-label,
.complaint-metric-value {
    margin: 0;
    max-width: 100%;
    white-space: normal;
    overflow-wrap: anywhere;
    word-break: normal;
    overflow: visible;
    text-overflow: clip;
}
.complaint-metric-label {
    font-size: 0.875rem;
    font-weight: 500;
    line-height: 1.35;
}
.complaint-metric-value {
    font-size: 1.375rem;
    font-weight: 650;
    line-height: 1.25;
    font-variant-numeric: tabular-nums;
}
"""


def metric_cards_html(cards):
    """Return accessible label/value pairs; never interpret values as HTML."""
    items = []
    for label, value in cards:
        label = escape(str(label), quote=True)
        value = escape(str(value), quote=True)
        items.append(
            f'<div class="complaint-metric">'
            f'<dt class="complaint-metric-label">{label}</dt>'
            f'<dd class="complaint-metric-value">{value}</dd></div>'
        )
    return '<dl class="complaint-metrics">' + "".join(items) + "</dl>"


def render_metric_cards(cards):
    """Use the available column width, wrapping whole cards and long text."""
    import streamlit as st
    st.markdown(
        f"<style>{METRIC_CARD_CSS}</style>{metric_cards_html(cards)}",
        unsafe_allow_html=True,
    )
