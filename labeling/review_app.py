"""Web page to label holdout issues by hand.

It never shows what the big model answered. Seeing a suggestion first pulls
people toward it, and then the answer key would favor the big model.

Usage: streamlit run labeling/review_app.py
"""

from datetime import UTC, datetime

import streamlit as st

from labeling import config, store
from labeling.schema import FIELDS, RULES


@st.cache_data
def load_issues():
    return store.read_issues("eval").head(config.HAND_CHECK_ISSUES).to_dict("records")


def next_unlabeled(issues: list[dict], done: dict, start: int) -> int:
    """Position of the next issue without a label, looking from `start` and
    wrapping around, so a skipped issue comes back at the end."""
    for step in range(len(issues)):
        position = (start + step) % len(issues)
        if issues[position]["issue_id"] not in done:
            return position
    return min(start, len(issues) - 1)


def show_guide() -> None:
    with st.sidebar:
        for field, choices in FIELDS.items():
            st.markdown(f"**{field}**")
            for name, meaning in choices.items():
                st.caption(f"**{name}**: {meaning}")
        st.markdown("**rules**")
        for rule in RULES:
            st.caption(rule)


def show_form(issue: dict, saved: dict) -> dict | None:
    """Show the choices. Returns the answer once Save is pressed and it is complete."""
    issue_id = issue["issue_id"]
    with st.form(f"form-{issue_id}"):
        answer = {}
        for field, choices in FIELDS.items():
            options = list(choices)
            # Nothing is selected at first, so every answer is a real decision.
            index = options.index(saved[field]) if saved.get(field) else None
            answer[field] = st.radio(
                field, options, index=index, horizontal=True, key=f"{field}-{issue_id}"
            )
        not_english = st.checkbox(
            "Not in English (leave the rest empty)",
            value=saved.get("is_english") is False,
            key=f"language-{issue_id}",
        )
        pressed = st.form_submit_button("Save and next", type="primary")

    if not pressed:
        return None
    if not_english:
        return {field: None for field in FIELDS} | {"is_english": False}
    if None in answer.values():
        st.error("Pick a type, a priority and a component.")
        return None
    return answer | {"is_english": True}


def main() -> None:
    st.set_page_config(page_title="Understudy hand check", layout="wide")
    show_guide()

    issues = load_issues()
    done = store.read_hand_labels()
    if "position" not in st.session_state:
        st.session_state.position = next_unlabeled(issues, done, 0)
    position = st.session_state.position
    issue = issues[position]

    labeled = sum(row["issue_id"] in done for row in issues)
    st.progress(labeled / len(issues), text=f"{labeled} of {len(issues)} labeled")
    if labeled == len(issues):
        st.success("All done. You can still go back and change answers.")

    back, forward, _ = st.columns([1, 1, 6])
    if back.button("Back", disabled=position == 0):
        st.session_state.position -= 1
        st.rerun()
    if forward.button("Skip", disabled=position == len(issues) - 1):
        st.session_state.position += 1
        st.rerun()

    st.subheader(issue["title"])
    st.caption(f"{issue['repo']} (issue {position + 1} of {len(issues)})")
    text_side, form_side = st.columns([3, 2])
    # Plain text on purpose: this is exactly what the models get to read.
    with text_side, st.container(height=520):
        st.code(issue["body"], language=None, wrap_lines=True)
    with form_side:
        answer = show_form(issue, done.get(issue["issue_id"], {}))
    if answer:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        store.save_hand_label({"issue_id": issue["issue_id"], **answer, "labeled_at": now})
        done = store.read_hand_labels()
        st.session_state.position = next_unlabeled(issues, done, position + 1)
        st.rerun()


main()
