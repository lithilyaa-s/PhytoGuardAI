"""Actionable agronomic recommendations component."""

from __future__ import annotations

import streamlit as st

from utils.classes import DiseaseInfo


def render_recommendation(info: DiseaseInfo) -> None:
    """Display structured treatment, organic, chemical, and prevention recommendations."""
    is_healthy = info["status"] == "Healthy"

    with st.card(
        "Step 3 — Actionable treatment & care plan"
        if not is_healthy
        else "Step 3 — Ongoing care & prevention plan",
        icon=":material/healing:" if not is_healthy else ":material/yard:",
    ):
        tab_now, tab_organic, tab_chemical, tab_prevent = st.tabs(
            [
                ":material/priority_high: Immediate actions",
                ":material/eco: Organic options",
                ":material/science: Fungicide / chemical",
                ":material/shield: Prevention",
            ]
        )

        with tab_now:
            st.markdown("**What to do first:**")
            for step in info["immediate_actions"]:
                st.markdown(f"- {step}")
            st.space("xsmall")
            st.markdown("**Key visual symptoms to double-check:**")
            for symptom in info["symptoms"]:
                st.markdown(f"- {symptom}")

        with tab_organic:
            for item in info["organic_treatment"]:
                st.markdown(f"- {item}")

        with tab_chemical:
            for item in info["chemical_treatment"]:
                st.markdown(f"- {item}")
            if not is_healthy:
                st.caption(
                    "Always verify product registration for your region, rotate active ingredients "
                    "by FRAC/IRAC group to prevent resistance, and follow label pre-harvest intervals (PHI)."
                )

        with tab_prevent:
            for tip in info["prevention"]:
                st.markdown(f"- {tip}")

        st.caption(
            "Advisory note: Recommendations are general agronomic guidance for educational and "
            "early-screening use. Confirm severe or spreading outbreaks with your local agricultural extension office."
        )
