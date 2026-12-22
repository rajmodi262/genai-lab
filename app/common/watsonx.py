"""Online mode for Lab 5: run the same exercises on real IBM watsonx.ai through its REST API."""
import os
import time

import requests
import streamlit as st

from .env import internet_available
from . import ui

REGIONS = {"Dallas (us-south)": "https://us-south.ml.cloud.ibm.com",
           "Frankfurt (eu-de)": "https://eu-de.ml.cloud.ibm.com",
           "London (eu-gb)": "https://eu-gb.ml.cloud.ibm.com",
           "Tokyo (jp-tok)": "https://jp-tok.ml.cloud.ibm.com",
           "Sydney (au-syd)": "https://au-syd.ml.cloud.ibm.com"}
MODELS = ["ibm/granite-3-3-8b-instruct", "ibm/granite-3-8b-instruct", "meta-llama/llama-3-3-70b-instruct",
          "mistralai/mistral-large", "ibm/granite-13b-instruct-v2"]
API_VERSION = "2024-05-01"


@st.cache_data(ttl=3000, show_spinner=False)
def _iam_token(api_key):
    r = requests.post("https://iam.cloud.ibm.com/identity/token",
                      data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": api_key},
                      headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
    r.raise_for_status()
    return r.json()["access_token"]


def list_models(base, token):
    r = requests.get(f"{base}/ml/v1/foundation_model_specs", params={"version": API_VERSION, "filters": "function_text_generation",
                     "limit": 100}, headers={"Authorization": f"Bearer {token}"}, timeout=30)
    r.raise_for_status()
    return sorted(m["model_id"] for m in r.json().get("resources", []))


def generate(base, token, project_id, model_id, prompt, params):
    r = requests.post(f"{base}/ml/v1/text/generation", params={"version": API_VERSION},
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                      json={"model_id": model_id, "input": prompt, "parameters": params, "project_id": project_id},
                      timeout=180)
    if not r.ok:
        raise RuntimeError(f"{r.status_code}: {r.text[:400]}")
    return r.json()["results"][0]


def render(exercises):
    st.markdown("Runs the **same 11 exercises on IBM watsonx.ai** (cloud) for the online part of the lab. "
                "It needs internet, an IBM Cloud **API key** and a watsonx **project ID**. "
                "Get both at dataplatform.cloud.ibm.com → your sandbox project → *Manage* → *General*.")
    if not internet_available():
        st.warning("No internet connection. This tab only works online. Everything else on this page runs offline.")
        return
    c1, c2, c3 = st.columns([2, 2, 1])
    key = c1.text_input("IBM Cloud API key", os.environ.get("WATSONX_APIKEY", ""), type="password")
    pid = c2.text_input("Project ID", os.environ.get("WATSONX_PROJECT_ID", ""))
    region = c3.selectbox("Region", list(REGIONS))
    if not (key and pid):
        st.info("Enter your API key and project ID to connect. They stay in this browser session only.")
        return
    base = REGIONS[region]
    try:
        token = _iam_token(key)
        models = list_models(base, token) or MODELS
        st.markdown(f'<span class="pill ok">✔ Connected to watsonx.ai · {len(models)} foundation models</span>',
                    unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Could not authenticate: {e}")
        return
    c1, c2 = st.columns([2, 1])
    default = next((i for i, m in enumerate(models) if "granite-3-3-8b" in m), 0)
    model_id = c1.selectbox("Foundation model", models, index=default)
    ex = c2.selectbox("Exercise", [e[0] for e in exercises], key="wx_ex")
    prompt = st.text_area("Prompt", next(e[2] for e in exercises if e[0] == ex), height=220, key=f"wx_prompt_{ex}")
    c1, c2, c3, c4 = st.columns(4)
    dec = c1.radio("Decoding", ["greedy", "sample"], horizontal=True, key="wx_dec")
    temp = c2.slider("Temperature", 0.0, 2.0, 0.7, 0.05, key="wx_t")
    max_new = c3.slider("Max new tokens", 10, 1024, 300, key="wx_max")
    rep = c4.slider("Repetition penalty", 1.0, 2.0, 1.1, 0.05, key="wx_rep")
    if st.button("▶ Generate on watsonx.ai", type="primary"):
        params = {"decoding_method": dec, "max_new_tokens": max_new, "min_new_tokens": 1, "repetition_penalty": rep}
        if dec == "sample":
            params.update(temperature=temp, top_p=0.9, top_k=50, random_seed=42)
        t0 = time.perf_counter()
        with st.spinner(f"Calling {model_id} on IBM Cloud…"):
            try:
                res = generate(base, token, pid, model_id, prompt, params)
            except Exception as e:
                st.error(str(e))
                return
        ui.output_box(res["generated_text"].strip())
        ui.metric_row([("Input tokens", res.get("input_token_count", "-")),
                       ("Output tokens", res.get("generated_token_count", "-")),
                       ("Stop reason", res.get("stop_reason", "-")), ("Time (s)", round(time.perf_counter() - t0, 1))])
        with st.expander("Raw request parameters"):
            st.json({"model_id": model_id, "parameters": params})
