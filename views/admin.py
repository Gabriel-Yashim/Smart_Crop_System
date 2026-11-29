"""Admin page: password protected view, export and clean up of the stored data."""

import hmac
import time

import pandas as pd
import streamlit as st

import charts
import db
import ui
from views import disease as disease_page

MAX_ATTEMPTS = 5      # wrong passwords allowed per browser session before a short lock
LOCK_SECONDS = 300


# ==== access
PLACEHOLDER_PASSWORD = "change-this-to-a-long-passphrase"   # the text in secrets.toml.example
MIN_PASSWORD_LENGTH = 10


def _password_problem(expected):
    """Why the configured admin password cannot be used, or None when it is fine."""
    if not expected:
        return "No admin password has been set."
    value = str(expected)
    if value == PLACEHOLDER_PASSWORD:
        return "The admin password is still the example text from secrets.toml.example."
    if len(value) < MIN_PASSWORD_LENGTH:
        return f"The admin password is too short. Use at least {MIN_PASSWORD_LENGTH} characters."
    return None


def _setup_instructions(problem):
    ui.card(
        '<div class="as-card-label">Admin access is not set up</div>'
        "<h3>Add an admin password</h3>"
        f'<p class="as-muted">{ui.esc(problem)} For safety there is no default password. Add your own to your '
        "Streamlit secrets, then restart the app.</p>"
        '<p class="as-muted"><b>On your computer:</b> open <code>.streamlit/secrets.toml</code> and set '
        "<code>ADMIN_PASSWORD = \"a long passphrase\"</code>.<br>"
        "<b>On Streamlit Community Cloud:</b> open the app settings, choose Secrets, and add the same line.</p>"
    )


def _login():
    expected = db.get_secret("ADMIN_PASSWORD")
    problem = _password_problem(expected)
    if problem:
        _setup_instructions(problem)
        return
    wait = st.session_state.get("admin_locked_until", 0) - time.time()
    if wait > 0:
        st.error(f"Too many wrong attempts. Try again in {int(wait) + 1} seconds.")
        return
    with st.form("admin_login"):
        entered = st.text_input("Admin password", type="password")
        go = st.form_submit_button("Sign in", type="primary")
    if go:
        if hmac.compare_digest(entered.encode(), str(expected).encode()):
            st.session_state["admin_ok"] = True
            st.session_state["admin_attempts"] = 0
            st.rerun()
        else:
            attempts = st.session_state.get("admin_attempts", 0) + 1
            st.session_state["admin_attempts"] = attempts
            time.sleep(1)
            if attempts >= MAX_ATTEMPTS:
                st.session_state["admin_locked_until"] = time.time() + LOCK_SECONDS
                st.session_state["admin_attempts"] = 0
                st.rerun()   # show the lock message straight away
            st.error("Wrong password.")


# ==== helpers
def _filter(df, key):
    mode = st.selectbox("Show", ["All records", "With feedback", "Corrected only", "No feedback yet"], key=key)
    if mode == "With feedback":
        return df[df["feedback_status"].notna()]
    if mode == "Corrected only":
        return df[df["feedback_status"] == "corrected"]
    if mode == "No feedback yet":
        return df[df["feedback_status"].isna()]
    return df


def _csv(df):
    return df.to_csv(index=False).encode("utf-8")


def _top_share_chart(series, title, label_fn=lambda x: x):
    if series.empty:
        ui.card(f'<div class="as-card-label">{ui.esc(title)}</div><p class="as-muted">No data yet.</p>')
        return
    share = (series.value_counts(normalize=True).head(8))
    items = [(label_fn(str(k)), float(v)) for k, v in share.items()]
    ui.chart_card(title, charts.hbar(items, xlabel="Share of predictions (%)"), title)


def _corrections_table(df, pred_col, correct_col, label_fn=lambda x: x):
    fixed = df[df["feedback_status"] == "corrected"]
    if fixed.empty:
        return '<p class="as-muted">No corrections yet.</p>'
    top = fixed.groupby([pred_col, correct_col]).size().sort_values(ascending=False).head(8)
    rows = [(label_fn(a), label_fn(b), int(n)) for (a, b), n in top.items()]
    return ui.table_html(["Model said", "Correct answer", "Times"], rows)


def _disease_label(name):
    return "Something else (not listed)" if name == db.NOT_LISTED else disease_page.pretty(name)


# ==== tabs
def render_overview(crop_df, dis_df):
    fb_crop = int(crop_df["feedback_status"].notna().sum())
    fb_dis = int(dis_df["feedback_status"].notna().sum())
    corrected = int((crop_df["feedback_status"] == "corrected").sum() + (dis_df["feedback_status"] == "corrected").sum())
    photos = int(dis_df["image_saved"].fillna(False).astype(bool).sum())
    st.markdown(ui.kpis([
        ("Crop predictions", len(crop_df), f"{fb_crop} with feedback"),
        ("Disease predictions", len(dis_df), f"{fb_dis} with feedback"),
        ("Corrections", corrected, "model was wrong"),
        ("Photos saved", photos, "shared by users"),
    ]), unsafe_allow_html=True)

    def agreement(df):
        rated = df[df["feedback_status"].isin(db.VERIFIED)]
        return None if rated.empty else (rated["feedback_status"] == "confirmed").mean(), len(rated)

    notes = []
    for name, df in (("crop", crop_df), ("disease", dis_df)):
        rate, n = agreement(df)
        if rate is not None:
            notes.append(f"{name.title()}: users said the model was right in {rate * 100:.0f}% of {n} answers.")
    if notes:
        ui.card('<div class="as-card-label">What users told us</div><p>' + " ".join(ui.esc(n) for n in notes)
                + '</p><p class="as-small">Only some users give feedback, and people who see a wrong answer are '
                  "more likely to say so. Treat this as a hint, not as the model's accuracy.</p>")

    a, b = st.columns(2, gap="large")
    with a:
        _top_share_chart(crop_df["predicted_crop"], "Most recommended crops", lambda x: x.title())
        ui.card('<div class="as-card-label">Most common crop corrections</div>'
                + _corrections_table(crop_df, "predicted_crop", "correct_crop", lambda x: str(x).title()))
    with b:
        _top_share_chart(dis_df["predicted_class"], "Most detected conditions", disease_page.pretty)
        ui.card('<div class="as-card-label">Most common disease corrections</div>'
                + _corrections_table(dis_df, "predicted_class", "correct_class", _disease_label))


def render_crop(crop_df):
    shown = _filter(crop_df, "admin_crop_filter")
    st.caption(f"{len(shown)} of {len(crop_df)} records. Times are UTC.")
    st.dataframe(shown, hide_index=True)


def render_disease(dis_df):
    shown = _filter(dis_df, "admin_dis_filter")
    st.caption(f"{len(shown)} of {len(dis_df)} records. Times are UTC. Photos are not shown in the table.")
    st.dataframe(shown, hide_index=True)

    with st.expander("View a saved photo"):
        with_photo = dis_df[dis_df["image_saved"].fillna(False).astype(bool)]
        if with_photo.empty:
            st.markdown('<p class="as-muted">No photos have been shared yet.</p>', unsafe_allow_html=True)
        else:
            record_id = st.selectbox("Record", with_photo["id"].tolist(), key="admin_photo_id")
            row = with_photo[with_photo["id"] == record_id].iloc[0]
            data = db.safe(db.get_image, record_id)
            if data:
                st.image(data)
            correct = row["correct_class"] if row["feedback_status"] == "corrected" else None
            st.markdown(
                f"**Model said:** {_disease_label(row['predicted_class'])} ({row['confidence'] * 100:.0f}%)  \n"
                f"**User feedback:** {row['feedback_status'] or 'none'}"
                + (f"  \n**Correct answer:** {_disease_label(correct)}" if correct else "")
            )


def render_export(crop_df, dis_df):
    ui.card(
        '<div class="as-card-label">For retraining</div>'
        "<p>Only answers a person confirmed or corrected count as labels. Unreviewed predictions are the model's "
        "own guesses, so they are left out of the training exports.</p>"
    )
    a, b = st.columns(2, gap="large")

    with a:
        st.markdown("#### Crop recommendation")
        training = db.crop_training_frame(crop_df)
        st.download_button("Verified labels for retraining (CSV)", _csv(training), "crop_training_labels.csv",
                           "text/csv", disabled=training.empty, key="dl_crop_train")
        st.caption(f"{len(training)} verified rows. Columns match your inputs, with a label column.")
        st.download_button("All crop records (CSV)", _csv(crop_df), "crop_predictions.csv", "text/csv",
                           key="dl_crop_all")

    with b:
        st.markdown("#### Disease detection")
        if st.button("Prepare verified photos (ZIP)", key="prep_zip"):
            data, n = db.safe(db.disease_training_zip) or (None, 0)
            st.session_state["admin_zip"] = (data, n)
        prepared = st.session_state.get("admin_zip")
        if prepared and prepared[0] is not None:
            st.download_button(f"Download {prepared[1]} photos (ZIP)", prepared[0], "disease_training_photos.zip",
                               "application/zip", key="dl_zip")
            st.caption("Folders are named after the classes, ready to merge into your training data. "
                       "labels.csv lists every file.")
        else:
            st.caption("Includes only photos users agreed to share and a person confirmed or corrected.")
        st.download_button("All disease records (CSV, no photos)", _csv(dis_df), "disease_predictions.csv",
                           "text/csv", key="dl_dis_all")


def render_database(crop_df, dis_df):
    info = db.safe(db.backend_info) or {}
    rows = [("Type", info.get("type", "unknown"), "")]
    rows.append(("Location", info.get("location", "unknown"), ""))
    if "size_kb" in info:
        rows.append(("File size", f"{info['size_kb']} KB", ""))
    rows.append(("Crop records", len(crop_df), ""))
    rows.append(("Disease records", len(dis_df), ""))
    ui.card('<div class="as-card-label">Database</div>' + ui.kv_rows(rows))

    if info.get("type") == "sqlite":
        ui.card('<div class="as-card-label">Heads up</div><p>This app is using a local SQLite file. On Streamlit '
                "Community Cloud local files are deleted when the app restarts or is redeployed. For a deployed app, "
                "set DATABASE_URL to a hosted database such as PostgreSQL.</p>")
        path = info.get("file")
        if path:
            with open(path, "rb") as f:
                st.download_button("Download a backup of the SQLite file", f.read(), "app_backup.db",
                                   "application/octet-stream", key="dl_sqlite")

    error = st.session_state.get("db_last_error")
    if error:
        st.warning(f"Last database error in this session: {error}")

    with st.expander("Delete a record"):
        table = st.selectbox("Table", list(db.TABLES), key="admin_del_table")
        record_id = st.number_input("Record id", min_value=1, step=1, key="admin_del_id")
        confirm = st.checkbox("I understand this cannot be undone", key="admin_del_confirm")
        if st.button("Delete record", disabled=not confirm, key="admin_del_go"):
            removed = db.safe(db.delete_record, table, record_id)
            if removed:
                st.success(f"Deleted record {int(record_id)} from {table}.")
            elif removed == 0:
                st.info("No record with that id.")
            else:
                st.error("The record could not be deleted.")


# ==== page
def render():
    ui.page_header(
        "Admin",
        "Data and feedback",
        "See what users entered, how the models answered, and what people said about the answers. Export "
        "verified labels for retraining.",
    )
    ui.sidebar_brand("Admin")

    if not st.session_state.get("admin_ok"):
        _login()
        return

    if st.sidebar.button("Sign out", key="admin_signout"):
        st.session_state["admin_ok"] = False
        st.rerun()

    crop_df = db.safe(db.read_table, "crop_predictions")
    dis_df = db.safe(db.read_table, "disease_predictions")
    if crop_df is None or dis_df is None:
        st.error("The database could not be read. " + (st.session_state.get("db_last_error") or ""))
        return

    t_over, t_crop, t_dis, t_export, t_db = st.tabs(["Overview", "Crop data", "Disease data", "Export", "Database"])
    with t_over:
        render_overview(crop_df, dis_df)
    with t_crop:
        render_crop(crop_df)
    with t_dis:
        render_disease(dis_df)
    with t_export:
        render_export(crop_df, dis_df)
    with t_db:
        render_database(crop_df, dis_df)
