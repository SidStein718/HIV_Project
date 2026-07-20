import os
from datetime import datetime
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from groq import Groq
except ImportError:  # pragma: no cover - optional dependency for offline runs
    Groq = None

st.set_page_config(page_title="HIV Resistance Tracker", layout="wide")

MUTATION_LIBRARY = {
    "M184V": {"drug_classes": ["NRTI"], "drug": "Lamivudine", "severity": "High"},
    "K103N": {"drug_classes": ["NNRTI"], "drug": "Efavirenz", "severity": "Critical"},
    "L100I": {"drug_classes": ["NNRTI"], "drug": "Nevirapine", "severity": "Moderate"},
    "T215Y": {"drug_classes": ["NRTI"], "drug": "Zidovudine", "severity": "High"},
    "Y181C": {"drug_classes": ["NNRTI"], "drug": "Etravirine", "severity": "High"},
    "N155H": {"drug_classes": ["INSTI"], "drug": "Raltegravir", "severity": "High"},
    "G48V": {"drug_classes": ["INSTI"], "drug": "Dolutegravir", "severity": "Moderate"},
    "I54V": {"drug_classes": ["PI"], "drug": "Darunavir", "severity": "Moderate"},
}


def normalize_sequence(sequence: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", sequence).upper()


def parse_mutations(raw_text: str) -> list[str]:
    normalized = normalize_sequence(raw_text)
    matches = re.findall(r"[A-Z]\d+[A-Z]", normalized)
    if matches:
        return sorted(dict.fromkeys(matches))

    compact = re.sub(r"\s+", "", normalized)
    short_matches = [token for token in compact.split(",") if token]
    return [token for token in short_matches if token][:10]


def build_resistance_table(mutations: list[str], selected_drugs: list[str]) -> pd.DataFrame:
    rows = []
    for mutation in mutations:
        entry = MUTATION_LIBRARY.get(mutation)
        if not entry:
            continue
        if any(cl in entry["drug_classes"] for cl in selected_drugs):
            rows.append(
                {
                    "Mutation": mutation,
                    "Drug": entry["drug"],
                    "Class": ", ".join(entry["drug_classes"]),
                    "Severity": entry["severity"],
                }
            )
    if not rows:
        rows.append(
            {
                "Mutation": "No matching callouts",
                "Drug": "Review manual annotation",
                "Class": "—",
                "Severity": "Low",
            }
        )
    return pd.DataFrame(rows)


def build_risk_profile(mutations: list[str], selected_drugs: list[str]) -> dict[str, object]:
    table = build_resistance_table(mutations, selected_drugs)
    severity_order = {"Low": 1, "Moderate": 2, "High": 3, "Critical": 4}
    highest = max(table["Severity"], key=lambda item: severity_order.get(item, 0)) if len(table) else "Low"
    resistance_probability = min(92, 24 + len(table) * 13 + severity_order.get(highest, 0) * 5)
    fitness_score = round(max(0.2, 0.9 - len(table) * 0.04), 2)
    return {
        "fitness_score": fitness_score,
        "resistance_probability": int(resistance_probability),
        "mutation_count": len(mutations),
        "summary": highest,
        "table": table,
    }


def build_guidance(mutations: list[str], selected_drugs: list[str]) -> str:
    table = build_resistance_table(mutations, selected_drugs)
    if table.iloc[0]["Mutation"] == "No matching callouts":
        return "The current input does not match the built-in mutation catalogue. Add a known mutation code or upload a variant list for a more specific recommendation."

    dominant = table.loc[table["Severity"].idxmax()]
    if dominant["Severity"] in {"Critical", "High"}:
        return (
            f"Prioritize a regimen review around {dominant['Mutation']} because it is associated with {dominant['Drug']} and a {dominant['Severity'].lower()} resistance signal."
        )
    return (
        f"The observed markers are moderate, so keep the active regimen under review and confirm the mutation list before changing therapy."
    )


def render_ai_response(prompt: str, assistant_log: list[dict[str, str]]) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or Groq is None:
        return (
            "The AI assistant is running in offline mode. Use the structured resistance summary below for a clinician-facing overview."
        )

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You are a concise HIV resistance assistant for a clinical dashboard. Do not make treatment decisions.",
            },
            {"role": "user", "content": prompt},
        ] + assistant_log,
        temperature=0.2,
        max_tokens=400,
    )
    return response.choices[0].message.content.strip()


st.title("HIV Resistance Tracker")
st.caption("A compact, original dashboard for reviewing mutation clusters and therapy risk signals.")

with st.sidebar:
    st.header("Clinical Inputs")
    patient_id = st.text_input("Patient ID", "PAT-9921")
    gene_sequence = st.text_area("Sequence / Mutation Notes", "METLLDT... M184V K103N")
    uploaded_file = st.file_uploader("Upload FASTA or CSV", type=["fasta", "csv"])
    drug_classes = st.multiselect("Relevant Drug Classes", ["NNRTI", "NRTI", "PI", "INSTI"], default=["NNRTI", "NRTI"])

if uploaded_file is not None:
    if uploaded_file.name.endswith(".csv"):
        frame = pd.read_csv(uploaded_file)
        mutation_candidates = []
        for column in frame.columns:
            if frame[column].dtype == object:
                mutation_candidates.extend(parse_mutations(" ".join(frame[column].astype(str).tolist())))
        mutations = sorted(dict.fromkeys(mutation_candidates))
    else:
        sequence_text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        mutations = parse_mutations(sequence_text)
else:
    mutations = parse_mutations(gene_sequence)

profile = build_risk_profile(mutations, drug_classes)

col1, col2, col3 = st.columns(3)
col1.metric("Fitness score", f"{profile['fitness_score']:.2f}", "Stable range")
col2.metric("Resistance probability", f"{profile['resistance_probability']}%", "Escalated")
col3.metric("Observed markers", profile["mutation_count"], "Signal count")

st.divider()
left, right = st.columns([0.65, 0.35])

with left:
    st.subheader("Mutation impact map")
    heatmap_data = np.array([[1.2, 0.8, 0.6, 0.4], [0.7, 1.0, 0.9, 0.5], [0.6, 0.8, 0.7, 0.4]])
    fig = go.Figure(data=go.Heatmap(z=heatmap_data, x=["NRTI", "NNRTI", "PI", "INSTI"], y=["Resistance", "Fitness", "Sensitivity"], colorscale="Viridis"))
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Resistance table")
    st.dataframe(profile["table"], use_container_width=True)

st.divider()
st.subheader("Clinical guidance")
st.warning(build_guidance(mutations, drug_classes))
report_name = f"clinical-summary-{datetime.now().strftime('%Y%m%d-%H%M%S')}.txt"
st.download_button(
    "Export summary",
    data=(
        f"Patient: {patient_id}\n"
        f"Mutations: {', '.join(mutations) or 'none identified'}\n"
        f"Recommendation: {build_guidance(mutations, drug_classes)}"
    ),
    file_name=report_name,
)

st.divider()
st.subheader("Clinical AI assistant")
if "assistant_log" not in st.session_state:
    st.session_state.assistant_log = []

for item in st.session_state.assistant_log:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

prompt = st.chat_input("Ask about the resistance pattern...")
if prompt:
    st.session_state.assistant_log.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response = render_ai_response(prompt, st.session_state.assistant_log)
        st.markdown(response)

    st.session_state.assistant_log.append({"role": "assistant", "content": response})



