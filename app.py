import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import joblib
import time

from scipy.signal import hilbert
from scipy.stats import entropy, skew, kurtosis

# =====================================================
# LOAD MODELS
# =====================================================

brand_model = joblib.load("brand_model.pkl")
brand_scaler = joblib.load("brand_scaler.pkl")

model_model = joblib.load("model_model.pkl")
model_scaler = joblib.load("model_scaler.pkl")

user_model = joblib.load("user_model.pkl")
user_scaler = joblib.load("user_scaler.pkl")


# =====================================================
# FEATURE EXTRACTION
# =====================================================

def extract_features(transient):

    transient = np.asarray(transient)

    analytic = hilbert(transient)

    envelope = np.abs(analytic)

    phase = np.unwrap(np.angle(analytic))

    instantaneous_frequency = np.diff(phase)
    instantaneous_frequency = np.append(
        instantaneous_frequency,
        instantaneous_frequency[-1]
    )

    energy = transient ** 2

    cumulative_energy = np.cumsum(energy)

    x = np.arange(len(transient))

    phase_hist, _ = np.histogram(
        phase,
        bins=50
    )

    phase_hist = phase_hist.astype(float)
    phase_hist /= (phase_hist.sum() + 1e-12)
    phase_hist += 1e-12

    freq_hist, _ = np.histogram(
        instantaneous_frequency,
        bins=50
    )

    freq_hist = freq_hist.astype(float)
    freq_hist /= (freq_hist.sum() + 1e-12)
    freq_hist += 1e-12

    poly = np.polyfit(
        x,
        cumulative_energy,
        3
    )

    curve_length = np.sum(
        np.sqrt(
            1 +
            np.diff(cumulative_energy) ** 2
        )
    )

    slope = np.polyfit(
        x,
        cumulative_energy,
        1
    )[0]

    rms = np.sqrt(np.mean(transient ** 2))

    peak_amplitude = np.max(np.abs(transient))

    peak_to_peak = np.ptp(transient)

    signal_std = np.std(transient)

    signal_var = np.var(transient)

    signal_mean = np.mean(transient)

    signal_skew = skew(transient)

    signal_kurt = kurtosis(transient)

    envelope_std = np.std(envelope)

    envelope_skew = skew(envelope)

    envelope_kurt = kurtosis(envelope)

    zero_crossing_rate = (
        np.sum(np.diff(np.sign(transient)) != 0)
        / len(transient)
    )

    crest_factor = peak_amplitude / (rms + 1e-12)

    frequency_range = (
        np.max(instantaneous_frequency)
        -
        np.min(instantaneous_frequency)
    )

    energy_norm = energy / (
        np.sum(energy) + 1e-12
    )

    energy_entropy = entropy(
        energy_norm + 1e-12
    )

    features = {

        "Duration": len(transient),

        "TransientEnergy": np.sum(energy),

        "EnvelopeEnergy": np.sum(envelope ** 2),

        "EnvelopeVariance": np.var(envelope),

        "PhaseSTD": np.std(phase),

        "PhaseEntropy": entropy(phase_hist),

        "EnergyDistributionLength": curve_length,

        "EnergyDistributionSlope": slope,

        "CumulativeEnergyVariance": np.var(cumulative_energy),

        "CumulativeEnergyMaximum": np.max(cumulative_energy),

        "PolynomialCoeff3": poly[0],

        "PolynomialCoeff2": poly[1],

        "PolynomialCoeff1": poly[2],

        "PeakAmplitude": peak_amplitude,

        "RMS": rms,

        "PeakToPeak": peak_to_peak,

        "SignalSTD": signal_std,

        "SignalVariance": signal_var,

        "SignalMean": signal_mean,

        "SignalSkewness": signal_skew,

        "SignalKurtosis": signal_kurt,

        "EnvelopeSTD": envelope_std,

        "EnvelopeSkewness": envelope_skew,

        "EnvelopeKurtosis": envelope_kurt,

        "ZeroCrossingRate": zero_crossing_rate,

        "CrestFactor": crest_factor,

        "FrequencyMean": np.mean(instantaneous_frequency),

        "FrequencySTD": np.std(instantaneous_frequency),

        "FrequencyVariance": np.var(instantaneous_frequency),

        "FrequencySkewness": skew(instantaneous_frequency),

        "FrequencyKurtosis": kurtosis(instantaneous_frequency),

        "FrequencyEntropy": entropy(freq_hist),

        "FrequencyRange": frequency_range,

        "AmplitudeMean": np.mean(envelope),

        "AmplitudeMedian": np.median(envelope),

        "AmplitudeMAD": np.mean(
            np.abs(
                envelope -
                np.mean(envelope)
            )
        ),

        "EnvelopeEnergyRatio":
            np.sum(envelope ** 2) /
            (np.sum(energy) + 1e-12),

        "SignalEnergyEntropy": energy_entropy

    }

    return features
# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Bluetooth RF Fingerprinting",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Bluetooth RF Fingerprinting")

st.markdown(
    """
Upload a Bluetooth signal (.txt) and the application will:

- Detect the transient exactly like the training notebook
- Extract RF Fingerprinting features
- Predict **Brand**
- Predict **Model**
- Predict **User**
"""
)

# =====================================================
# FILE UPLOADER
# =====================================================

uploaded_file = st.file_uploader(
    "Upload Bluetooth Signal (.txt)",
    type=["txt"]
)

if uploaded_file is not None:

    # ============================================
    # LOAD SIGNAL
    # ============================================

    signal = np.loadtxt(uploaded_file)

    signal = np.asarray(signal)

    st.success("Signal Loaded Successfully!")

    # ============================================
    # SAME PREPROCESSING AS TRAINING NOTEBOOK
    # ============================================

    noise = signal[:200]

    noise_mean = np.mean(np.abs(noise))

    noise_std = np.std(np.abs(noise))

    threshold = noise_mean + 5 * noise_std

    indices = np.where(np.abs(signal) > threshold)[0]

    if len(indices) == 0:

        st.error("No transient detected.")

        st.stop()

    transient_start = indices[0]

    transient = signal[
        transient_start:
        min(transient_start + 400, len(signal))
    ]

    if len(transient) < 400:

        transient = np.pad(
            transient,
            (0, 400 - len(transient)),
            mode="constant"
        )

    # ============================================
    # FEATURE EXTRACTION
    # ============================================

    features = extract_features(transient)

    # ============================================
    # SIGNAL INFORMATION
    # ============================================

    st.subheader("Detected Bluetooth Transient")

    fig = px.line(
        x=np.arange(len(transient)),
        y=transient,
        labels={
            "x": "Samples",
            "y": "Amplitude"
        },
        title="Detected 400-Sample Transient"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Samples",
        len(transient)
    )

    col2.metric(
        "Transient Start",
        transient_start
    )

    col3.metric(
        "Mean",
        f"{np.mean(transient):.6f}"
    )

    col4.metric(
        "Std",
        f"{np.std(transient):.6f}"
    )

    # ============================================
    # FEATURE TABLE
    # ============================================

    st.subheader("Extracted Features")

    feature_df = pd.DataFrame(
        features.items(),
        columns=[
            "Feature",
            "Value"
        ]
    )

    st.dataframe(
        feature_df,
        use_container_width=True
    )

    st.markdown("---")

    # ============================================
    # PREDICT BUTTON
    # ============================================

    if st.button("Predict Device"):

        with st.spinner("Running Bluetooth RF Fingerprinting..."):

            time.sleep(1)
                        # ============================================
            # BRAND FEATURES
            # ============================================

            brand_features = [
                "SignalMean",
                "EnvelopeSkewness",
                "EnvelopeKurtosis",
                "SignalKurtosis",
                "CrestFactor",
                "PolynomialCoeff1",
                "PhaseEntropy",
                "PhaseSTD",
                "PeakToPeak",
                "ZeroCrossingRate",
                "PeakAmplitude",
                "SignalSTD",
                "EnvelopeEnergy",
                "SignalVariance",
                "RMS"
            ]

            brand_df = pd.DataFrame(
                [[features[f] for f in brand_features]],
                columns=brand_features
            )

            brand_scaled = brand_scaler.transform(brand_df)

            brand_prediction = brand_model.predict(
                brand_scaled
            )[0]

            # ============================================
            # MODEL FEATURES
            # ============================================

            model_features = [
                "TransientEnergy",
                "EnvelopeEnergy",
                "EnergyDistributionLength",
                "EnvelopeVariance",
                "PhaseSTD",
                "PhaseEntropy",
                "EnergyDistributionSlope",
                "CumulativeEnergyVariance",
                "CumulativeEnergyMaximum",
                "PolynomialCoeff1",
                "PeakAmplitude",
                "RMS",
                "PeakToPeak",
                "SignalSTD",
                "SignalVariance",
                "SignalMean",
                "SignalSkewness",
                "SignalKurtosis",
                "EnvelopeSTD",
                "EnvelopeSkewness",
                "EnvelopeKurtosis",
                "ZeroCrossingRate",
                "CrestFactor"
            ]

            model_df = pd.DataFrame(
                [[features[f] for f in model_features]],
                columns=model_features
            )

            model_scaled = model_scaler.transform(
                model_df
            )

            model_prediction = model_model.predict(
                model_scaled
            )[0]

            # ============================================
            # USER FEATURES
            # ============================================

            user_features = [
                "SignalMean",
                "EnvelopeSkewness",
                "EnvelopeKurtosis",
                "PolynomialCoeff1",
                "PhaseSTD",
                "SignalKurtosis",
                "ZeroCrossingRate",
                "CrestFactor",
                "EnvelopeSTD",
                "PeakToPeak",
                "PhaseEntropy",
                "SignalSTD",
                "PeakAmplitude",
                "TransientEnergy",
                "EnvelopeEnergy",
                "RMS"
            ]

            user_df = pd.DataFrame(
                [[features[f] for f in user_features]],
                columns=user_features
            )

            user_scaled = user_scaler.transform(
                user_df
            )

            user_prediction = user_model.predict(
                user_scaled
            )[0]

            # ============================================
            # RESULTS
            # ============================================

            st.success("Prediction Completed Successfully!")

            st.markdown("## Prediction Results")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "📱 Brand",
                    str(brand_prediction)
                )

            with col2:
                st.metric(
                    "📟 Model",
                    str(model_prediction)
                )

            with col3:
                st.metric(
                    "👤 User",
                    str(user_prediction)
                )

            st.markdown("---")

            st.subheader("Prediction Summary")

            summary = pd.DataFrame(
                {
                    "Category": [
                        "Brand",
                        "Model",
                        "User"
                    ],
                    "Prediction": [
                        brand_prediction,
                        model_prediction,
                        user_prediction
                    ]
                }
            )

            st.table(summary)
