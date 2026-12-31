from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


FEATURE_COLUMNS = [
    "Year",
    "Present_Price",
    "Driven_kms",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Owner",
]
CATEGORICAL_COLUMNS = ["Fuel_Type", "Selling_type", "Transmission"]


def load_model_artifact(path: Path) -> tuple[float, list[str], list[float]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("The model file is not valid JSON.") from error

    if not isinstance(payload, dict):
        raise ValueError("The model file must contain a JSON object.")

    columns = payload.get("columns")
    if not isinstance(columns, list) or not all(
        isinstance(column, str) for column in columns
    ):
        raise ValueError("The model file has invalid feature columns.")

    try:
        intercept = float(payload["intercept"])
        coefficients = [float(value) for value in payload["coefficients"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("The model file has invalid coefficients.") from error

    if not columns or len(columns) != len(coefficients):
        raise ValueError("The model's feature columns and coefficients do not match.")
    if not np.isfinite([intercept, *coefficients]).all():
        raise ValueError("The model file contains non-finite values.")

    return intercept, columns, coefficients


st.set_page_config(
    page_title="Car resale value estimator",
    page_icon=":material/directions_car:",
    layout="centered",
)

st.title("Car resale value estimator")
st.caption("Estimate a car's selling price from its age, condition, and specifications.")

model_path = Path(__file__).with_name("car_price_model.json")
model_parameters: tuple[float, list[str], list[float]] | None = None

with st.sidebar:
    st.header("Notebook model")
    st.caption("The estimator uses the model exported from your notebook.")

if model_path.is_file():
    try:
        model_parameters = load_model_artifact(model_path)
    except (OSError, UnicodeDecodeError, ValueError) as error:
        st.error(f"Could not load the notebook model: {error}", title="Model file error")
else:
    st.info(
        "Run the model-training cell in your notebook once. It saves "
        "car_price_model.json automatically. The file must be beside app.py."
    )

st.subheader("Enter car details")
st.caption(
    "Use the same units as your notebook. Present price and predicted selling price "
    "are in lakhs."
)

with st.form("car_details"):
    first_row = st.columns(2)
    with first_row[0]:
        year = st.number_input(
            "Manufacturing year",
            min_value=1980,
            max_value=date.today().year,
            value=min(2018, date.today().year),
            step=1,
        )
    with first_row[1]:
        owner = st.number_input(
            "Previous owners",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
        )

    second_row = st.columns(2)
    with second_row[0]:
        present_price = st.number_input(
            "Present price (lakhs)",
            min_value=0.0,
            value=5.0,
            step=0.1,
            format="%.2f",
        )
    with second_row[1]:
        driven_kms = st.number_input(
            "Kilometers driven",
            min_value=0,
            value=30_000,
            step=1_000,
        )

    third_row = st.columns(3)
    with third_row[0]:
        fuel_type = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG"])
    with third_row[1]:
        selling_type = st.selectbox("Seller type", ["Dealer", "Individual"])
    with third_row[2]:
        transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

    submitted = st.form_submit_button(
        "Estimate selling price",
        type="primary",
        icon=":material/calculate:",
        width="stretch",
    )

if submitted:
    if model_parameters is None:
        st.error(
            "Run the model export cell in your notebook, then refresh this page.",
            title="Notebook model not available",
        )
    else:
        intercept, model_columns, coefficients = model_parameters
        car = pd.DataFrame(
            [
                {
                    "Year": year,
                    "Present_Price": present_price,
                    "Driven_kms": driven_kms,
                    "Fuel_Type": fuel_type,
                    "Selling_type": selling_type,
                    "Transmission": transmission,
                    "Owner": owner,
                }
            ],
            columns=FEATURE_COLUMNS,
        )
        car_encoded = pd.get_dummies(
            car, columns=CATEGORICAL_COLUMNS, dtype=float
        ).reindex(columns=model_columns, fill_value=0)
        estimate = float(
            np.dot(car_encoded.iloc[0].to_numpy(dtype=float), coefficients)
            + intercept
        )

        with st.container(border=True):
            st.metric("Predicted car selling price", f"{estimate:,.2f} lakhs")
            st.caption(
                "This estimate uses the linear regression model from your notebook. "
                "The actual selling price may differ."
            )
        if estimate < 0:
            st.warning(
                "The model returned a value below zero. This can happen when the "
                "car details are outside the range of its training data."
            )
