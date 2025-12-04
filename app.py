import streamlit as st
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import pandas as pd
from streamlit_option_menu import option_menu
import pickle
from PIL import Image
import numpy as np
import plotly.figure_factory as ff
import streamlit as st
from app_code.DiseaseModel import DiseaseModel
from app_code.helper import prepare_symptoms_array
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os
from dotenv import load_dotenv
import requests


load_dotenv()


# sidebar
with st.sidebar:
    selected = option_menu('Disease Prediction', [
        'Disease Prediction',
        'Healthcare Chatbot',

    ],
        icons=['','activity', 'heart', 'person','person','person','person','bar-chart-fill','virus'],
        default_index=0)




# -------------------------------
# DISEASE PREDICTION (with Voice Input)
# -------------------------------
if selected == 'Disease Prediction': 
    
    import base64
    import google.generativeai as genai

    # Load ML model
    disease_model = DiseaseModel()
    disease_model.load_xgboost('model/xgboost_model.json')

    st.write('# Disease Prediction using Machine Learning')

    # Gemini API config
    genai.configure(api_key=os.getenv("API_KEY"))

    # -------------------------------
    # Initialize voice symptoms state
    # -------------------------------
    if "voice_symptoms" not in st.session_state:
        st.session_state.voice_symptoms = []

    st.subheader("Select Symptoms")

    # -------------------------------
    # TEXT + VOICE multiselect input
    # -------------------------------
    symptoms = st.multiselect(
        "What are your symptoms?",
        options=disease_model.all_symptoms,
        default=st.session_state.voice_symptoms
    )

    # -------------------------------
    # VOICE INPUT (NO PYAUDIO NEEDED)
    # -------------------------------
    st.write("### 🎙️ Speak Your Symptoms")

    if "audio_file" not in st.session_state:
        audio_file = st.audio_input("Record your symptoms")
       

    

    if audio_file is not None:
        st.info("Processing your voice...")

        # Read audio bytes and convert to base64
        audio_bytes = audio_file.read()
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        # ---- Gemini Speech-to-Text ----
        try:
            model = genai.GenerativeModel("gemini-2.5-flash")
            response = model.generate_content([
                {
                    "mime_type": audio_file.type,
                    "data": audio_b64
                },
                "Transcribe this audio and return ONLY the recognized symptoms."
            ])

            text = response.text.strip()
            st.success(f"Recognized: **{text}**")

            # Convert spoken list → extracted symptoms list
            spoken_list = [w.strip().lower() for w in text.replace("and", ",").split(",")]

            matched = []
            for s in disease_model.all_symptoms:
                for w in spoken_list:
                    if w in s.lower():
                        matched.append(s)

            matched = list(set(matched))

            # Save matched symptoms to session state
            st.session_state.voice_symptoms = matched

            st.success(f"Detected symptoms: {matched}")

        except Exception as e:
            st.error(f"Voice processing failed: {str(e)}")

    # -------------------------------
    # PREPARE DATA & PREDICT
    # -------------------------------
    X = prepare_symptoms_array(symptoms)

    if st.button("Predict"):
        prediction, prob = disease_model.predict(X)
        st.write(f"## Disease: {prediction} ({prob*100:.2f}% probability)")

        tab1, tab2 = st.tabs(["Description", "Precautions"])

        with tab1:
            st.write(disease_model.describe_predicted_disease())

        with tab2:
            precautions = disease_model.predicted_disease_precautions()
            for i in range(4):
                st.write(f"{i+1}. {precautions[i]}")




from sklearn.preprocessing import LabelEncoder
import joblib


import requests
import streamlit as st
import google.generativeai as genai

if selected == 'Healthcare Chatbot':
    import os
    import streamlit as st
    import pandas as pd
    import torch
    from datetime import datetime, timezone
    from sentence_transformers import SentenceTransformer, util
    from dotenv import load_dotenv
    import google.generativeai as genai

    load_dotenv()

    st.title("🩺 Crafter's — AI Health Chatbot")
    st.markdown("Welcome! Ask questions about health, vaccination, or outbreaks.")

    # ---------------------------
    # SESSION STATE INIT
    # ---------------------------
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "quick_question" not in st.session_state:
        st.session_state.quick_question = None

    # ---------------------------
    # LOAD DATASETS
    # ---------------------------
    FAQ_URL = "healthfaq.csv"
    VACCINE_URL = "vaccination.csv"
    OUTBREAK_URL = "outbreak.csv"
    KNOWLEDGE_BASE_URL = "health_knowledge_base.csv"

    @st.cache_data
    def load_dataset(url: str, category: str = None) -> pd.DataFrame:
        try:
            df = pd.read_csv(url, encoding="utf-8", on_bad_lines="skip")
        except:
            df = pd.read_csv(url, encoding="latin1", on_bad_lines="skip")

        if url == KNOWLEDGE_BASE_URL:
            return df.dropna(subset=["question", "answer"])

        df.columns = [c.strip().lower() for c in df.columns]
        if "question" not in df.columns or "answer" not in df.columns:
            return pd.DataFrame(columns=["question", "answer", "category"])

        df["category"] = category
        return df[["question", "answer", "category"]]

    faq_df = load_dataset(FAQ_URL, "Health FAQ")
    vaccine_df = load_dataset(VACCINE_URL, "Vaccination")
    outbreak_df = load_dataset(OUTBREAK_URL, "Outbreak")
    knowledge_base_df = load_dataset(KNOWLEDGE_BASE_URL)

    kb = pd.concat([faq_df, vaccine_df, outbreak_df, knowledge_base_df], ignore_index=True)
    kb = kb.dropna(subset=["question", "answer"]).drop_duplicates(subset=['question'])

    # ---------------------------
    # EMBEDDINGS
    # ---------------------------
    @st.cache_resource
    def load_embedder():
        return SentenceTransformer("all-MiniLM-L6-v2")

    embedder = load_embedder() if not kb.empty else None

    @st.cache_data
    def compute_embeddings(texts):
        return embedder.encode(texts, convert_to_tensor=True) if embedder else None

    kb_embeddings = compute_embeddings(kb["question"].tolist()) if embedder else None

    # ---------------------------
    # DATASET ANSWER FUNCTION
    # ---------------------------
    def get_dataset_answer(query: str):
        if kb.empty or kb_embeddings is None:
            return None

        try:
            q_emb = embedder.encode(query, convert_to_tensor=True)
            scores = util.pytorch_cos_sim(q_emb, kb_embeddings)[0]

            top_idx = int(torch.argmax(scores).item())
            top_score = float(scores[top_idx])

            threshold = 0.35
            if top_score < threshold:
                return None

            answer = str(kb.loc[top_idx, "answer"])
            category = str(kb.loc[top_idx, "category"])
            return f"{answer}\n\n📋 *Source: {category} (Confidence: {top_score:.1%})*"

        except:
            return None

    # ---------------------------
    # GEMINI FALLBACK
    # ---------------------------
    API_KEY = os.getenv("API_KEY")
    genai.configure(api_key=API_KEY)

    def get_gemini_answer(query: str, history: list) -> str:
        conversation_text = ""
        for msg in history[-6:]:
            conversation_text += f"User: {msg['user']}\nAssistant: {msg['bot']}\n"

        conversation_text += f"User: {query}\nAssistant:"

        try:
            model = genai.GenerativeModel("gemini-2.5-flash")
            response = model.generate_content(conversation_text)
            return response.text if response and response.text else "⚠️ No response from Gemini."
        except Exception as e:
            return f"⚠️ Gemini API error: {str(e)}"

    # ---------------------------
    # SIDEBAR QUICK QUESTIONS
    # ---------------------------
    with st.sidebar:
        st.header("Quick Questions")
        col1, col2 = st.columns(2)
        if col1.button("Flu Symptoms"):
            st.session_state.quick_question = "What are the symptoms of flu?"
        if col2.button("Diabetes Treatment"):
            st.session_state.quick_question = "How is diabetes treated?"

        col3, col4 = st.columns(2)
        if col3.button("Boost Immunity"):
            st.session_state.quick_question = "How can I boost my immunity naturally?"
        if col4.button("COVID-19 symptoms"):
            st.session_state.quick_question = "What are the symptoms of COVID-19?"


    # ---------------------------
    # DISPLAY CHAT (CHATGPT STYLE)
    # ---------------------------
    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(entry["user"])
        with st.chat_message("assistant"):
            st.write(entry["bot"])

    # ---------------------------
    # BOTTOM CHAT INPUT
    # ---------------------------
    if st.session_state.quick_question:
        user_message = st.session_state.quick_question
        st.session_state.quick_question = None
    else:
        user_message = st.chat_input("Ask me a question:")

    if user_message:
        # Try dataset first
        bot_reply = get_dataset_answer(user_message)
        if not bot_reply:
            bot_reply = get_gemini_answer(user_message, st.session_state.chat_history)

        # Save to history
        st.session_state.chat_history.append({
            "user": user_message,
            "bot": bot_reply,
            "time": datetime.now(timezone.utc).isoformat()
        })

        # Show new messages instantly
        with st.chat_message("user"):
            st.write(user_message)
        with st.chat_message("assistant"):
            st.write(bot_reply)
