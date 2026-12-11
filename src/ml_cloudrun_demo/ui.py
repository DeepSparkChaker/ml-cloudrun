
"""Thin Streamlit client: all prediction and SHAP calculation lives in the API."""

import os
from uuid import uuid4

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from google.auth.transport.requests import Request
from google.oauth2 import id_token
from google.auth.exceptions import GoogleAuthError

from ml_cloudrun_demo.ui_auth import render_auth, user_token
from ml_cloudrun_demo.firebase_client import AuthenticationError


# ============================================================
# 1. API configuration and authentication
# ============================================================

API_URL = os.getenv(
    "API_URL", "http://localhost:8080"
).rstrip("/")



def api_headers() -> dict[str, str]:

    headers = {
        "X-Client-Channel": "ui"
    }

    # 1. Service authentication — Cloud Run IAM
    if os.getenv("K_SERVICE"):
        token = id_token.fetch_id_token(Request(), API_URL)
        headers["Authorization"] = f"Bearer {token}"

    # 2. User authentication — Firebase
    token = user_token()

    if token is not None:
        headers["X-User-ID-Token"] = token

    else:
        if "guest_id" not in st.session_state:
            st.session_state.guest_id = str(uuid4())

        headers["X-Guest-ID"] = st.session_state.guest_id

    return headers



# ============================================================
# 2. Streamlit page configuration
# ============================================================

st.set_page_config(
    page_title="Bank Marketing | CVR",
    layout="wide",
)

st.title("Bank Marketing — Conversion prediction")
st.caption("Deployment demo · Predicted subscription probability")

# Firebase authentication sidebar
render_auth()


# ============================================================
# 3. Customer input form
# ============================================================

with st.form("customer"):

    a, b, c = st.columns(3)

    with a:
        st.subheader("Customer")

        age = st.number_input("Age", 1, 120, 45)

        job = st.selectbox(
            "Job",
            [
                "management",
                "admin.",
                "blue-collar",
                "entrepreneur",
                "housemaid",
                "retired",
                "self-employed",
                "services",
                "student",
                "technician",
                "unemployed",
                "unknown",
            ],
        )

        marital = st.selectbox(
            "Marital status",
            ["married", "single", "divorced", "unknown"],
        )

        education = st.selectbox(
            "Education",
            [
                "university.degree",
                "basic.4y",
                "basic.6y",
                "basic.9y",
                "high.school",
                "illiterate",
                "professional.course",
                "unknown",
            ],
        )

        default = st.selectbox(
            "Credit default", ["no", "yes", "unknown"]
        )

        housing = st.selectbox(
            "Housing loan", ["yes", "no", "unknown"]
        )

        loan = st.selectbox(
            "Personal loan", ["no", "yes", "unknown"]
        )

    with b:
        st.subheader("Campaign history")

        previous = st.number_input(
            "Previous contacts",
            min_value=0,
            value=2,
        )

        pdays = st.number_input(
            "Days since prior contact (999 = never)",
            min_value=0,
            value=6,
        )

        poutcome = st.selectbox(
            "Previous outcome",
            ["success", "failure", "nonexistent"],
        )

        explain = st.checkbox(
            "Include SHAP explanation",
            value=True,
        )

    with c:
        st.subheader("Economic conditions")

        emp = st.number_input(
            "Employment variation rate", value=-1.8
        )

        price = st.number_input(
            "Consumer price index",
            value=92.893,
            format="%.3f",
        )

        confidence = st.number_input(
            "Consumer confidence index", value=-46.2
        )

        euribor = st.number_input(
            "Euribor 3m",
            value=1.299,
            format="%.3f",
        )

        employed = st.number_input(
            "Number employed", value=5099.1
        )

    submitted = st.form_submit_button(
        "Predict CVR", type="primary"
    )


# ============================================================
# 4. Send prediction request to FastAPI
# ============================================================

if submitted:

    payload = {
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "previous": previous,
        "pdays": pdays,
        "poutcome": poutcome,
        "euribor3m": euribor,
        "emp.var.rate": emp,
        "cons.price.idx": price,
        "cons.conf.idx": confidence,
        "nr.employed": employed,
    }

    try:
        with st.spinner("Scoring customer..."):

            response = requests.post(
                f"{API_URL}/api/v1/predict",
                params={"explain": explain},
                json=payload,
                headers=api_headers(),
                timeout=30,
            )

            response.raise_for_status()
            result = response.json()

    except requests.HTTPError as error:
        status = error.response.status_code

        if status in (401, 403, 429):
            # FastAPI supplies the applicable quota or authentication message.
            try:
                detail = error.response.json().get("detail")
            except (ValueError, AttributeError):
                detail = None

            defaults = {
                401: "Please sign in again.",
                403: "Access denied.",
                429: "Daily prediction limit reached. Come back tomorrow.",
            }
            st.warning(detail if isinstance(detail, str) else defaults[status])

        elif status == 503:
            st.error("Prediction service temporarily unavailable. Try again later.")
        else:
            st.error("Prediction failed. Please try again later.")

        st.stop()

    except (
        requests.RequestException,
        GoogleAuthError,
        AuthenticationError,
        ValueError,
    ):
        st.error(
            "Prediction failed. Check your connection or sign in again."
        )
        st.stop()

    # ========================================================
    # 5. Display prediction
    # ========================================================

    quota = result["quota"]
    a, b = st.columns(2)

    a.metric("Predicted CVR", f"{result['cvr']:.2%}")
    b.metric(
        "Remaining personal predictions",
        f"{quota['remaining']} / {quota['limit']}",
    )

    st.caption(f"Model: {result['model_version']} · Role: {quota['role'].title()}")

    st.progress(
        quota["used"] / max(quota["limit"], 1),
        text=f"{quota['used']} of {quota['limit']} daily credits used",
    )

    if quota["remaining"] == 0:
        st.warning("Your personal daily quota is exhausted. Come back tomorrow.")

    st.caption(
        "Daily credits reset at midnight (Europe/Madrid). "
        "Shared guest and application limits also apply."
    )

    # ========================================================
    # 6. Display SHAP explanation
    # ========================================================

    if e := result.get("explanation"):

        st.subheader("Why this prediction?")

        a, b = st.columns(2)

        a.metric(
            "SHAP reference probability",
            f"{e['reference_cvr']:.2%}",
        )

        b.metric(
            "Original model CVR",
            f"{e['raw_cvr']:.2%}",
        )

        st.write(e["summary"])

        effects = sorted(
            e["shap_values"].items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )

        names, values = zip(*effects)

        fig = go.Figure(
            go.Waterfall(
                orientation="h",
                y=["Reference", *names, "Raw score"],
                x=[e["base_value"], *values, 0],
                measure=[
                    "absolute",
                    *(["relative"] * len(names)),
                    "total",
                ],
                increasing={
                    "marker": {"color": "#16805b"}
                },
                decreasing={
                    "marker": {"color": "#c2413b"}
                },
                totals={
                    "marker": {"color": "#52637a"}
                },
            )
        )

        fig.update_layout(
            template="plotly_white",
            height=max(450, 25 * len(names) + 130),
            xaxis_title="Log-odds",
            yaxis={"autorange": "reversed"},
            showlegend=False,
        )

        st.plotly_chart(fig, width="stretch")

        st.dataframe(
            pd.DataFrame(
                effects,
                columns=[
                    "Transformed feature",
                    "SHAP (log-odds)",
                ],
            ),
            hide_index=True,
        )

        st.caption(
            "SHAP explains the original score before calibration. "
            "Contributions are model associations, not causal effects. "
            "The reference is the sigmoid of the SHAP base score, "
            "not the observed average CVR."
        )
