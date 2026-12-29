"""ReviewSense AI — Understand Every Customer Opinion.

Main Streamlit entrypoint that connects the modular UI layer (ui/)
with the reusable Scikit-learn ML package (ml/).
"""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from ml.analytics import load_project_dataset
from ml.model_manager import ModelManager
from ui.components import render_sidebar
from ui.pages import (
    render_about_page,
    render_analyzer_page,
    render_bulk_analysis_page,
    render_business_insights_page,
    render_explorer_page,
    render_model_performance_page,
    render_overview_page,
)
from ui.styles import inject_global_styles


st.set_page_config(
    page_title="ReviewSense AI — Understand Every Customer Opinion",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_model_manager(_version: int) -> ModelManager:
    """Return a cached ModelManager instance, refreshed when _version increments."""
    return ModelManager()


@st.cache_data(show_spinner=False)
def get_project_dataset(_version: int):
    """Return the cached prepared project dataset if a CSV exists in data/."""
    return load_project_dataset()


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "active_page": "Overview",
        "theme_mode": "dark",
        "activity_log": [],
        "model_version": 0,
        "data_version": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _record_activity(event: Dict[str, Any]) -> None:
    st.session_state["activity_log"].append(event)


def _refresh_artifacts() -> None:
    st.session_state["model_version"] += 1
    st.session_state["data_version"] += 1


def _navigate_to(page_name: str) -> None:
    st.session_state["active_page"] = page_name
    st.rerun()


def main() -> None:
    _init_session_state()

    model_manager = get_model_manager(st.session_state["model_version"])
    df, schema, dataset_path, dataset_err = get_project_dataset(
        st.session_state["data_version"]
    )

    dataset_ready = df is not None and not df.empty
    dataset_count = len(df) if dataset_ready else 0

    # Expose live model status for the global top header indicator
    st.session_state["rs_model_status"] = {
        "ready": model_manager.is_ready,
        "name": model_manager.model_name,
    }

    # Inject current theme styles before rendering sidebar & main content
    inject_global_styles(st.session_state["theme_mode"])

    selected_page, selected_theme = render_sidebar(
        active_page=st.session_state["active_page"],
        theme_mode=st.session_state["theme_mode"],
        model_ready=model_manager.is_ready,
        dataset_ready=dataset_ready,
        dataset_count=dataset_count,
    )

    state_changed = False
    if selected_page != st.session_state["active_page"]:
        st.session_state["active_page"] = selected_page
        state_changed = True
    if selected_theme != st.session_state["theme_mode"]:
        st.session_state["theme_mode"] = selected_theme
        state_changed = True
    if state_changed:
        st.rerun()

    if dataset_err:
        st.warning(dataset_err)
    if model_manager.load_error:
        st.warning(model_manager.load_error)

    page = st.session_state["active_page"]
    theme_mode = st.session_state["theme_mode"]

    try:
        if page == "Overview":
            render_overview_page(
                df=df,
                model_manager=model_manager,
                activity_log=st.session_state["activity_log"],
                theme_mode=theme_mode,
                dataset_path=dataset_path,
                schema=schema,
                on_navigate=_navigate_to,
            )
        elif page == "AI Review Analyzer":
            render_analyzer_page(
                model_manager=model_manager,
                on_record_activity=_record_activity,
                theme_mode=theme_mode,
            )
        elif page == "Bulk Analysis":
            render_bulk_analysis_page(
                model_manager=model_manager,
                on_record_activity=_record_activity,
                theme_mode=theme_mode,
            )
        elif page == "Sentiment Explorer":
            render_explorer_page(df=df)
        elif page == "Model Performance":
            render_model_performance_page(
                model_manager=model_manager,
                df=df,
                on_model_updated=_refresh_artifacts,
                on_record_activity=_record_activity,
                theme_mode=theme_mode,
            )
        elif page == "Business Insights":
            render_business_insights_page(df=df, theme_mode=theme_mode)
        elif page == "About Project":
            render_about_page()
    except Exception as exc:
        st.error(
            f"An unexpected error occurred while rendering '{page}': {exc}. "
            "Verify your dataset and model artifacts or switch to another view."
        )


if __name__ == "__main__":
    main()
