import os
import streamlit as st
from datetime import datetime
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from openai import OpenAI

# ---------------------------------------------------
# ENV & CLIENT SETUP
# ---------------------------------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ---------------------------------------------------
# STREAMLIT LOGGER
# ---------------------------------------------------
def log(message: str):
    timestamp = datetime.now().strftime("%H:%M:%S")
    if "logs" not in st.session_state:
        st.session_state.logs = []
    st.session_state.logs.append(f"[{timestamp}] {message}")

# ---------------------------------------------------
# STATE DEFINITION
# ---------------------------------------------------
class State(TypedDict):
    product_name: str
    basic_description: str
    features_benefits: str
    marketing_message: str
    final_description: str

# ---------------------------------------------------
# LANGGRAPH NODES
# ---------------------------------------------------
def generate_basic_description(state: State) -> State:
    log("Generating basic product description...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": f"Generate a basic description for the product {state['product_name']}"}
        ]
    )
    state["basic_description"] = response.choices[0].message.content
    log("Basic description generated ✔️")
    return state


def generate_feature_benefits(state: State) -> State:
    log("Generating features & benefits...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": f"Generate features and benefits for the product {state['product_name']}"}
        ]
    )
    state["features_benefits"] = response.choices[0].message.content
    log("Features & benefits generated ✔️")
    return state


def generate_marketing_message(state: State) -> State:
    log("Generating marketing message...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": f"Generate a marketing message for the product {state['product_name']}"}
        ]
    )
    state["marketing_message"] = response.choices[0].message.content
    log("Marketing message generated ✔️")
    return state


def generate_final_description(state: State) -> State:
    log("Generating final polished description...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant that polishes product descriptions."},
            {
                "role": "user",
                "content": (
                    f"Polish the following into a final product description:\n\n"
                    f"Basic Description:\n{state['basic_description']}\n\n"
                    f"Features & Benefits:\n{state['features_benefits']}\n\n"
                    f"Marketing Message:\n{state['marketing_message']}"
                ),
            },
        ],
    )
    state["final_description"] = response.choices[0].message.content
    log("Final description ready 🎉")
    return state

# ---------------------------------------------------
# WORKFLOW BUILDER
# ---------------------------------------------------
def build_workflow():
    workflow = StateGraph(State)

    workflow.add_node("basic", generate_basic_description)
    workflow.add_node("features", generate_feature_benefits)
    workflow.add_node("marketing", generate_marketing_message)
    workflow.add_node("final", generate_final_description)

    workflow.add_edge(START, "basic")
    workflow.add_edge("basic", "features")
    workflow.add_edge("features", "marketing")
    workflow.add_edge("marketing", "final")
    workflow.add_edge("final", END)

    return workflow.compile()

# ---------------------------------------------------
# STREAMLIT UI
# ---------------------------------------------------
st.set_page_config(page_title="AI Product Description Generator", layout="centered")
st.title("🛍️ AI Product Description Generator")

product_name = st.text_input("Enter product name")

if st.button("Generate"):
    if not product_name:
        st.warning("Please enter a product name.")
    else:
        st.session_state.logs = []

        chain = build_workflow()

        with st.spinner("Generating content..."):
            final_state = chain.invoke({
                "product_name": product_name,
                "basic_description": "",
                "features_benefits": "",
                "marketing_message": "",
                "final_description": "",
            })

        st.success("Generation complete!")

        st.subheader("✨ Final Product Description")
        st.write(final_state["final_description"])

# ---------------------------------------------------
# LOG VIEW
# ---------------------------------------------------
with st.expander("🪵 Execution Logs"):
    for entry in st.session_state.get("logs", []):
        st.code(entry, language="text")
