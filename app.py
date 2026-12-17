import streamlit as st
import pandas as pd
import joblib
import re
from datetime import datetime
from urllib.parse import urlparse

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Phishing Detection System",
    page_icon="🛡️",
    layout="wide"
)

# ==========================================
# 2. LOAD MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("phishing_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# IMPORTANT:
# Confirm your model.py labels:
# 0 = Legitimate, 1 = Suspicious
SUSPICIOUS_LABEL = 1

# ==========================================
# 3. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ==========================================
# 4. SUSPICIOUS WORDS
# ==========================================

SUSPICIOUS_WORDS = [
    "login",
    "verify",
    "update",
    "secure",
    "account",
    "banking",
    "password",
    "confirm",
    "free",
    "urgent"
]

# ==========================================
# 5. FEATURE EXTRACTION
# ==========================================

def extract_features(url):

    clean_url = url.strip()

    if not clean_url.startswith(("http://", "https://")):
        clean_url = "https://" + clean_url

    parsed = urlparse(clean_url)

    if not parsed.netloc:
        raise ValueError("Please enter a valid website URL.")

    features = {
        "url_length": len(clean_url),
        "https": int(parsed.scheme == "https"),
        "dots": clean_url.count("."),
        "hyphens": clean_url.count("-"),
        "digits": sum(char.isdigit() for char in clean_url),
        "suspicious_words": sum(
            word in clean_url.lower()
            for word in SUSPICIOUS_WORDS
        )
    }

    return features

# ==========================================
# 6. MATCH MODEL FEATURES
# ==========================================

def prepare_input(url):

    values = extract_features(url)

    def normalize(name):
        return re.sub(
            r"[^a-z0-9]",
            "",
            str(name).strip().lower()
        )

    feature_lookup = {
        normalize(name): value
        for name, value in values.items()
    }

    if hasattr(model, "feature_names_in_"):

        expected = list(model.feature_names_in_)

    else:
        expected = [
            "url_length",
            "https",
            "dots",
            "hyphens",
            "digits",
            "suspicious_words"
        ]

    missing = [
        name for name in expected
        if normalize(name) not in feature_lookup
    ]

    if missing:
        raise ValueError(
            f"Unknown model features: {missing}. "
            "Check model.py feature generation."
        )

    row = [
        feature_lookup[normalize(name)]
        for name in expected
    ]

    return pd.DataFrame(
        [row],
        columns=expected
    )

# ==========================================
# 7. PREDICTION FUNCTION
# ==========================================

def predict_url(url):

    input_data = prepare_input(url)

    prediction = model.predict(input_data)[0]

    classes = list(getattr(model, "classes_", []))

    # Identify suspicious class
    if str(prediction).lower() in [
        "phishing", "suspicious", "malicious"
    ]:
        suspicious = True

    elif str(prediction).lower() in [
        "legitimate", "safe", "benign"
    ]:
        suspicious = False

    else:
        suspicious = (
            str(prediction) == str(SUSPICIOUS_LABEL)
        )

    confidence = None
    suspicious_probability = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        predicted_index = classes.index(prediction)

        confidence = float(
            probabilities[predicted_index] * 100
        )

        suspicious_indices = [
            i for i, label in enumerate(classes)
            if str(label).lower() in [
                "1", "phishing", "suspicious", "malicious"
            ]
        ]

        if suspicious_indices:
            suspicious_probability = float(
                probabilities[suspicious_indices[0]] * 100
            )

    if suspicious_probability is None:
        suspicious_probability = (
            confidence if suspicious else
            (100 - confidence if confidence is not None else None)
        )

    if suspicious:
        result = "Suspicious"
    else:
        result = "Legitimate"

    if suspicious_probability is None:
        risk = "Unknown"
    elif suspicious_probability >= 70:
        risk = "High Risk"
    elif suspicious_probability >= 40:
        risk = "Medium Risk"
    else:
        risk = "Low Risk"

    return result, confidence, risk

# ==========================================
# 8. DASHBOARD HEADER
# ==========================================

st.title("🛡️ AI-Based Phishing Detection System")

st.markdown(
    "### Intelligent URL Security and Threat Analysis"
)

st.caption(
    "Machine Learning Powered Cyber Security Dashboard"
)

st.divider()

# ==========================================
# 9. DASHBOARD METRICS
# ==========================================

history = st.session_state.history

total_scans = len(history)

legitimate_count = sum(
    item["Result"] == "Legitimate"
    for item in history
)

suspicious_count = sum(
    item["Result"] == "Suspicious"
    for item in history
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Scans", total_scans)

c2.metric("Legitimate URLs", legitimate_count)

c3.metric("Suspicious URLs", suspicious_count)

c4.metric(
    "Model Features",
    len(getattr(model, "feature_names_in_", []))
    or 6
)

st.divider()

# ==========================================
# 10. URL DETECTION
# ==========================================

st.header("🔍 URL Phishing Detection")

with st.form("url_scan_form"):

    url = st.text_input(
        "Enter Website URL",
        placeholder="https://example.com"
    )

    scan_button = st.form_submit_button(
        "🚀 Scan URL",
        use_container_width=True
    )

if scan_button:

    if not url.strip():

        st.warning("Please enter a URL.")

    else:

        try:

            result, confidence, risk = predict_url(url)

            scan_data = {
                "URL": url.strip(),
                "Result": result,
                "Confidence": (
                    round(confidence, 2)
                    if confidence is not None else None
                ),
                "Risk Level": risk,
                "Scan Date": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            }

            st.session_state.history.insert(
                0, scan_data
            )

            st.session_state.last_result = scan_data

        except Exception as e:

            st.error(f"Prediction Error: {e}")

# ==========================================
# 11. DETECTION RESULT
# ==========================================

if st.session_state.last_result is not None:

    result_data = st.session_state.last_result

    st.divider()

    st.header("📊 Detection Result")

    r1, r2, r3 = st.columns(3)

    r1.metric(
        "Detection Result",
        result_data["Result"]
    )

    r2.metric(
        "Confidence Score",
        (
            f'{result_data["Confidence"]:.2f}%'
            if result_data["Confidence"] is not None
            else "Not available"
        )
    )

    r3.metric(
        "Risk Level",
        result_data["Risk Level"]
    )

    if result_data["Result"] == "Suspicious":

        st.error(
            "⚠️ Suspicious URL detected. "
            "Avoid sharing personal information."
        )

    else:

        st.success(
            "✅ URL classified as Legitimate. "
            "Always verify the website before sharing information."
        )

    if result_data["Confidence"] is not None:

        st.write("AI Confidence Score")

        st.progress(
            min(
                100,
                max(0, int(result_data["Confidence"]))
            )
        )

# ==========================================
# 12. SCAN ANALYTICS
# ==========================================

st.divider()

st.header("📈 Scan Analytics")

if st.session_state.history:

    df = pd.DataFrame(
        st.session_state.history
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        st.subheader("URL Classification")

        result_counts = (
            df["Result"]
            .value_counts()
            .reindex(
                ["Legitimate", "Suspicious"],
                fill_value=0
            )
        )

        st.bar_chart(result_counts)

    with chart2:

        st.subheader("Confidence Score Analysis")

        confidence_df = df.dropna(
            subset=["Confidence"]
        )

        if not confidence_df.empty:

            st.bar_chart(
                confidence_df.set_index("Scan Date")[
                    ["Confidence"]
                ]
            )

        else:

            st.info("Confidence data unavailable.")

    # Classification distribution
    st.subheader("📊 Classification Distribution")

    if total_scans > 0:

        distribution = pd.DataFrame({
            "Category": ["Legitimate", "Suspicious"],
            "Count": [
                legitimate_count,
                suspicious_count
            ]
        })

        st.dataframe(
            distribution,
            use_container_width=True,
            hide_index=True
        )

    # ======================================
    # 13. SCAN HISTORY
    # ======================================

    st.divider()

    st.header("📋 Scan History")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # ======================================
    # 14. DOWNLOAD HISTORY
    # ======================================

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Scan History",
        data=csv_data,
        file_name="phishing_scan_history.csv",
        mime="text/csv"
    )

else:

    st.info(
        "No scan history available. "
        "Enter a URL and scan to view analytics."
    )

# ==========================================
# 15. CLEAR HISTORY
# ==========================================

st.divider()

st.header("🗑️ Manage Scan History")

if st.button("Clear History"):

    st.session_state.history = []

    st.session_state.last_result = None

    st.success("Scan history cleared successfully!")

    st.rerun()

# ==========================================
# 16. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Based Phishing Detection System | "
    "Machine Learning | Cyber Security"
)