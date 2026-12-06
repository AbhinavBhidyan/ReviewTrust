"""Metric cards, section headers, badges, and readable warning callout components."""

from __future__ import annotations

import html
import streamlit as st


def render_hero_header(title: str, subtitle: str, eyebrow: str = "ReviewTrust Analytics") -> None:
    """Render compact, balanced top hero header with escaped text."""
    safe_eyebrow = html.escape(eyebrow)
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="rt-hero">
          <div class="rt-hero-eyebrow">{safe_eyebrow}</div>
          <h1>{safe_title}</h1>
          <p>{safe_sub}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str) -> None:
    """Render a consistent section heading across all pages."""
    st.markdown(
        f'<div class="rt-section-hdr">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int | float, help_text: str = "") -> None:
    """Render a styled metric card with truncation protection against awkward wrapping."""
    safe_label = html.escape(str(label))
    safe_val = html.escape(str(value))
    safe_help = html.escape(str(help_text))
    help_html = f'<div class="rt-kpi-help" title="{safe_help}">{safe_help}</div>' if safe_help else ""
    st.markdown(
        f"""
        <div class="rt-kpi-card">
          <div class="rt-kpi-label" title="{safe_label}">{safe_label}</div>
          <div class="rt-kpi-value" title="{safe_val}">{safe_val}</div>
          {help_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_domain_shift_banner(warning_text: str | None) -> None:
    """Render readable, unobtrusive domain-shift warning whenever non-hotel categories are analyzed."""
    if not warning_text:
        return
    safe_text = html.escape(warning_text)
    st.markdown(
        f"""
        <div class="rt-banner-warn">
          <strong>Domain-Shift &amp; Calibration Note:</strong> {safe_text}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badge(text: str, variant: str = "slate") -> str:
    """Return safe HTML span for status badge."""
    allowed = {"teal", "amber", "red", "slate"}
    cls_variant = variant if variant in allowed else "slate"
    return f'<span class="rt-badge rt-badge-{cls_variant}">{html.escape(text)}</span>'
