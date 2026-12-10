"""Streamlit app: hotel booking cancellation risk prediction.

Run locally:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocessing import CATEGORICAL_COLUMNS, MONTHS, UNKNOWN_COUNTRY, apply_fitted_transforms

ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "model_bundle.joblib"
OTHER_COUNTRY = "Autre"

MONTHS_FR = [
    "Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
    "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre",
]

st.set_page_config(page_title="Prédiction d'annulation hôtelière", page_icon="🏨", layout="wide")


@st.cache_resource
def load_bundle(path: Path = ARTIFACT_PATH) -> dict:
    return joblib.load(path)


def categorical_options(pipeline) -> dict:
    """Categories seen during training, read from the fitted OneHotEncoder."""
    encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    return {col: [str(v) for v in cats] for col, cats in zip(CATEGORICAL_COLUMNS, encoder.categories_)}


def select(label: str, options: list, default=None, **kwargs):
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index, **kwargs)


def risk_level(probability: float) -> tuple:
    if probability < 0.30:
        return (
            "Faible", "#1e8e3e",
            "Réservation fiable : aucune action particulière. Un e-mail de confirmation standard suffit.",
        )
    if probability <= 0.60:
        return (
            "Modéré", "#f29900",
            "Envoyer un rappel avant l'arrivée et proposer des services additionnels "
            "(parking, demandes spéciales) pour renforcer l'engagement du client.",
        )
    return (
        "Élevé", "#d93025",
        "Contacter le client pour confirmer le séjour, envisager un acompte ou un tarif non remboursable, "
        "et intégrer cette chambre dans la stratégie de surréservation.",
    )


# --------------------------------------------------------------------------- UI
st.title("🏨 Prédiction d'annulation de réservation")
st.caption("Estimez la probabilité qu'une réservation d'hôtel soit annulée (modèle XGBoost).")

try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error(
        f"Modèle introuvable : `{ARTIFACT_PATH.name}`. Lancez d'abord `python train.py` "
        "pour générer `artifacts/model_bundle.joblib`."
    )
    st.stop()

pipeline = bundle["pipeline"]
options = categorical_options(pipeline)
countries = sorted(c for c in bundle["country_freq_map"] if c != UNKNOWN_COUNTRY) + [OTHER_COUNTRY]

with st.form("booking_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📅 Détails du séjour")
        hotel = select("Type d'hôtel", options["hotel"], "City Hotel")
        lead_time = st.number_input("Délai de réservation (jours avant l'arrivée)", 0, 800, 60)
        month_label = st.selectbox("Mois d'arrivée", MONTHS_FR, index=7)
        c1, c2 = st.columns(2)
        week_number = c1.number_input("Semaine de l'année", 1, 53, 27)
        day_of_month = c2.number_input("Jour du mois", 1, 31, 15)
        c1, c2 = st.columns(2)
        weekend_nights = c1.number_input("Nuits de week-end", 0, 20, 1)
        week_nights = c2.number_input("Nuits en semaine", 0, 50, 2)

        st.subheader("👥 Voyageurs & Chambre")
        c1, c2, c3 = st.columns(3)
        adults = c1.number_input("Adultes", 1, 10, 2)
        children = c2.number_input("Enfants", 0, 5, 0)
        babies = c3.number_input("Bébés", 0, 5, 0)
        meal = select("Formule repas", options["meal"], "BB", help="BB = petit-déjeuner, HB = demi-pension, FB = pension complète, SC/Undefined = sans repas")
        room_type = select("Type de chambre réservée", options["reserved_room_type"], "A")
        country = select("Pays d'origine (code ISO)", countries, "PRT")

    with col2:
        st.subheader("💳 Réservation & Tarif")
        market_segment = select("Segment de marché", options["market_segment"], "Online TA")
        distribution_channel = select("Canal de distribution", options["distribution_channel"], "TA/TO")
        deposit_type = select("Type de dépôt", options["deposit_type"], "No Deposit")
        customer_type = select("Type de client", options["customer_type"], "Transient")
        adr = st.number_input("Prix moyen par nuit (ADR, €)", 0.0, 1000.0, 95.0, step=5.0)
        c1, c2 = st.columns(2)
        waiting_days = c1.number_input("Jours en liste d'attente", 0, 400, 0)
        booking_changes = c2.number_input("Modifications de la réservation", 0, 20, 0)

        st.subheader("🕘 Historique & Demandes")
        is_repeated_guest = st.radio("Client fidèle (déjà venu) ?", ["Non", "Oui"], horizontal=True)
        c1, c2 = st.columns(2)
        previous_cancellations = c1.number_input("Annulations précédentes", 0, 30, 0)
        previous_not_canceled = c2.number_input("Réservations précédentes non annulées", 0, 80, 0)
        c1, c2 = st.columns(2)
        parking_spaces = c1.number_input("Places de parking demandées", 0, 8, 0)
        special_requests = c2.number_input("Demandes spéciales", 0, 5, 0)

    submitted = st.form_submit_button("🔮 Prédire le risque d'annulation", type="primary", use_container_width=True)

if submitted:
    raw = pd.DataFrame([{
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_month": MONTHS_FR.index(month_label) + 1,
        "arrival_date_week_number": week_number,
        "arrival_date_day_of_month": day_of_month,
        "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": week_nights,
        "adults": adults,
        "children": float(children),
        "babies": babies,
        "meal": meal,
        "country": None if country == OTHER_COUNTRY else country,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": 1 if is_repeated_guest == "Oui" else 0,
        "previous_cancellations": previous_cancellations,
        "previous_bookings_not_canceled": previous_not_canceled,
        "reserved_room_type": room_type,
        "booking_changes": booking_changes,
        "deposit_type": deposit_type,
        "days_in_waiting_list": waiting_days,
        "customer_type": customer_type,
        "adr": float(adr),
        "required_car_parking_spaces": parking_spaces,
        "total_of_special_requests": special_requests,
    }])

    features = apply_fitted_transforms(
        raw,
        bundle["country_freq_map"],
        bundle["default_country_freq"],
        bundle["adr_median"],
    )[bundle["feature_columns"]]

    probability = float(pipeline.predict_proba(features)[0, 1])
    level, color, recommendation = risk_level(probability)

    st.divider()
    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Probabilité d'annulation", f"{probability:.1%}")
        st.markdown(
            f"<span style='background-color:{color}; color:white; padding:6px 14px; "
            f"border-radius:12px; font-weight:600;'>Risque {level}</span>",
            unsafe_allow_html=True,
        )
    with r2:
        st.progress(probability)
        st.markdown(f"**Recommandation :** {recommendation}")
