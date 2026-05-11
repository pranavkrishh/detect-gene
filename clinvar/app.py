import joblib

joblib.dump(model, "dna_model.pkl")
joblib.dump(le_type, "le_type.pkl")
joblib.dump(le_chrom, "le_chrom.pkl")
joblib.dump(le_label, "le_label.pkl")

import streamlit as st
import joblib
import pandas as pd

# ----------------------------
# LOAD MODEL + ENCODERS
# ----------------------------
model = joblib.load("dna_model.pkl")
le_type = joblib.load("le_type.pkl")
le_chrom = joblib.load("le_chrom.pkl")
le_label = joblib.load("le_label.pkl")

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(
    page_title="DNA Mutation AI",
    page_icon="🧬",
    layout="centered"
)

# ----------------------------
# HEADER
# ----------------------------
st.title("🧬 DNA Mutation Classification AI")
st.markdown("### Predict whether a mutation is **Pathogenic** or **Benign**")
st.markdown("---")

# ----------------------------
# INPUT SECTION
# ----------------------------
st.subheader("🔬 Enter Mutation Details")

col1, col2 = st.columns(2)

with col1:
    variant_type = st.selectbox("Variant Type", le_type.classes_)
    chromosome = st.selectbox("Chromosome", le_chrom.classes_)

with col2:
    length = st.slider("Mutation Length", 0, 10000, 1000)
    submitters = st.slider("Number of Submitters", 0, 100, 5)

# ----------------------------
# ENCODE INPUT
# ----------------------------
type_enc = le_type.transform([variant_type])[0]
chrom_enc = le_chrom.transform([chromosome])[0]

input_data = pd.DataFrame([{
    "Type_enc": type_enc,
    "Chrom_enc": chrom_enc,
    "Length": length,
    "NumberSubmitters": submitters
}])

# ----------------------------
# PREDICTION BUTTON
# ----------------------------
st.markdown("---")

if st.button("🧠 Analyze Mutation", use_container_width=True):

    prediction = model.predict(input_data)
    result = le_label.inverse_transform(prediction)[0]

    st.subheader("🧾 Result")

    if result == "Pathogenic":
        st.error("⚠️ Pathogenic Mutation Detected")
        st.write("This mutation may be associated with disease risk.")
    else:
        st.success("✅ Benign Mutation")
        st.write("This mutation is likely harmless.")

    # Optional probability (nice upgrade)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(input_data)[0]
        st.write("### 🔎 Confidence")
        st.write(f"Benign: {prob[0]:.2%}")
        st.write(f"Pathogenic: {prob[1]:.2%}")

# ----------------------------
# FOOTER
# ----------------------------
st.markdown("---")
st.caption("🧬 Built using Machine Learning on ClinVar Dataset | Science Symposium Project")