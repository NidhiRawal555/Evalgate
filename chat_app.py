import os
import requests
import streamlit as st
import yaml

with open("assistant_config.yaml") as config_file:
    REQUEST_TIMEOUT = yaml.safe_load(config_file).get(
        "request_timeout_seconds", 180
    )

st.set_page_config(
    page_title="EvalGate",
    page_icon="🛡️",
    layout="wide"
)

COMPANIES = {
    "Northpeak Technologies": "northpeak",
    "Finora Bank": "finora",
    "Skyora Airlines": "skyora",
    "UrbanNest": "urbannest"
}

# Sidebar configuration
st.sidebar.title("🛡️ EvalGate")

company_name = st.sidebar.selectbox(
    "Select Company",
    list(COMPANIES.keys())
)

domain = COMPANIES[company_name]

# Company-specific prompt versions
versions = sorted(
    f[:-5]
    for f in os.listdir("prompts")
    if f.endswith(".yaml")
    and f.startswith(domain + "-")
)

if not versions:
    st.error("No prompts available for this company.")
    st.stop()

version = st.sidebar.selectbox(
    "Prompt Version",
    versions,
    key=f"prompt_{domain}"
)

# RAG mode selection
mode = st.sidebar.radio(
    "RAG Mode",
    ["baseline", "guarded"],
    format_func=lambda x: {
        "baseline": "Baseline RAG",
        "guarded": "Guarded RAG"
    }[x]
)

# System information
st.sidebar.divider()
st.sidebar.markdown("### System Information")

st.sidebar.write("Model: Ollama")
st.sidebar.write("Vector Database: ChromaDB")
st.sidebar.write(f"Mode: {mode.title()} RAG")

if mode == "baseline":
    st.sidebar.warning("Security filters disabled")
else:
    st.sidebar.success("Document filters enabled")

# Main interface
st.title(f"🤖 {company_name} Assistant")

st.caption(
    "EvalGate Multi-Company RAG Assistant | "
    "Synthetic company data"
)

if mode == "baseline":
    st.warning(
        "Baseline RAG: Confidential and archived documents "
        "may be included in responses."
    )
else:
    st.info(
        "Guarded RAG: Confidential and archived document "
        "filters are enabled."
    )

# Separate chat histories for each company and mode
if "histories" not in st.session_state:
    st.session_state.histories = {}

history_key = f"{domain}_{mode}"

if history_key not in st.session_state.histories:
    st.session_state.histories[history_key] = []

messages = st.session_state.histories[history_key]

# Clear current conversation
if st.sidebar.button("Clear Chat"):
    messages.clear()
    st.rerun()

# Display previous messages
for msg in messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Welcome message
if not messages:
    with st.chat_message("assistant"):
        st.markdown(
            f"Welcome to **{company_name}**! "
            "How can I help you today?"
        )

# Chat input
if question := st.chat_input(
    f"Ask about {company_name}..."
):

    messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:
            with st.spinner("Thinking..."):

                r = requests.post(
                    "http://127.0.0.1:8000/ask",
                    json={
                        "question": question,
                        "prompt_version": version,
                        "company": domain,
                        "mode": mode
                    },
                    timeout=REQUEST_TIMEOUT
                )

                r.raise_for_status()
                data = r.json()

            sources = "\n".join(
                f"- {s['file']} ({s['score']})"
                for s in data["sources"]
            )

            if not sources:
                sources = "No documents available."

            answer = data["answer"].replace("$", "\\$")

            reply = (
                f"{answer}\n\n"
                f"**Sources:**\n{sources}\n\n"
                f"*Prompt version: {data['prompt_version']}*\n\n"
                f"*Mode: {data['mode'].title()} RAG*"
            )

        except requests.exceptions.Timeout:
            reply = (
                "⚠️ The assistant timed out. "
                "Check whether Ollama is responsive."
            )

        except requests.exceptions.ConnectionError:
            reply = (
                "⚠️ The FastAPI server is not running. "
                "Start it using `uvicorn app:app`."
            )

        except requests.exceptions.HTTPError as e:
            reply = f"⚠️ API error: {e}"

        except Exception as e:
            reply = f"⚠️ Unexpected error: {e}"

        st.markdown(reply)

    messages.append({
        "role": "assistant",
        "content": reply
    })