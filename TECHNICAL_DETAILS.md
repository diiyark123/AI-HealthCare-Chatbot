# Technical Details of Key Features

## 1. Symptom Checker (Manual + Voice Input)

### Technical Implementation:

**Manual Input:**
- **UI Component**: Streamlit `st.multiselect()` widget
- **Data Source**: Loads all available symptoms from `disease_model.all_symptoms` (extracted from `data/clean_dataset.tsv`)
- **State Management**: Uses Streamlit session state (`st.session_state.voice_symptoms`) to persist selected symptoms
- **Data Processing**: Selected symptoms are converted to a binary feature array via `prepare_symptoms_array()` function

**Voice Input:**
- **Audio Capture**: Streamlit's `st.audio_input()` widget captures audio directly in the browser (no PyAudio needed)
- **Audio Processing Pipeline**:
  1. Audio bytes are read from the uploaded file
  2. Audio is base64 encoded for API transmission
  3. **STT Engine**: Google Gemini 2.5 Flash model (`genai.GenerativeModel("gemini-2.5-flash")`)
  4. Audio sent as multipart content with MIME type and base64 data
  5. Prompt: "Transcribe this audio and return ONLY the recognized symptoms"
- **Symptom Matching Algorithm**:
  - Transcribed text is split by commas (replacing "and" with ",")
  - Each word is lowercased and matched against symptom list using substring matching
  - Fuzzy matching: `if w in s.lower()` checks if spoken word appears in symptom name
  - Deduplication using `set()` to remove duplicate matches
  - Matched symptoms stored in session state and auto-populated in multiselect

**Key Technologies:**
- Streamlit for UI
- Google Gemini API for Speech-to-Text
- Base64 encoding for audio transmission
- String matching algorithms for symptom extraction

---

## 2. Precautions (Health Recommendations)

### Technical Implementation:

**Data Source:**
- CSV file: `data/symptom_precaution.csv`
- Structure: Contains Disease name and 4 precaution columns (Precaution1, Precaution2, Precaution3, Precaution4)

**Retrieval Process:**
1. **Disease Identification**: After prediction, `disease_model.pred_disease` contains the predicted disease name
2. **Data Loading**: `DiseaseModel.disease_precautions()` method:
   - Reads `symptom_precaution.csv` using pandas
   - Applies string stripping to all columns (removes whitespace)
   - Filters dataframe: `prec_df[prec_df['Disease'] == disease_name]`
   - Extracts all columns matching regex pattern `'Precaution'`
   - Returns list of 4 precaution strings
3. **Display**: Precautions displayed in numbered list format (1-4) in Streamlit tab

**Code Flow:**
```python
precautions = disease_model.predicted_disease_precautions()
for i in range(4):
    st.write(f"{i+1}. {precautions[i]}")
```

**Key Technologies:**
- Pandas for data manipulation
- CSV file-based knowledge base
- String filtering and regex matching

---

## 3. Voice I/O (STT + TTS Support)

### Speech-to-Text (STT):

**Implementation:**
- **API**: Google Gemini 2.5 Flash Generative Model
- **Input**: Audio file from Streamlit `st.audio_input()`
- **Processing**:
  1. Audio file read as bytes: `audio_bytes = audio_file.read()`
  2. Base64 encoding: `base64.b64encode(audio_bytes).decode("utf-8")`
  3. API call with multipart content:
     ```python
     model.generate_content([
         {"mime_type": audio_file.type, "data": audio_b64},
         "Transcribe this audio..."
     ])
     ```
  4. Response text extracted and processed

**Features:**
- No local STT libraries required (no PyAudio, no speech_recognition)
- Browser-based audio capture
- Cloud-based transcription via Gemini API
- Automatic symptom extraction from transcribed text

### Text-to-Speech (TTS):

**Note**: While the codebase has TTS capabilities in dependencies (HuggingFace InferenceClient supports TTS), the current implementation in `app.py` does not actively use TTS for output. However, the infrastructure exists for:
- HuggingFace Inference API text-to-speech
- Google TTS (gTTS) via `gtts-cli` in venv
- Potential integration with Gemini API for voice responses

**Potential TTS Implementation:**
- Could use HuggingFace `InferenceClient.text_to_speech()` method
- Or Google Cloud Text-to-Speech API
- Audio playback via Streamlit `st.audio()` component

**Key Technologies:**
- Google Gemini API (STT)
- Base64 encoding
- Streamlit audio widgets
- HuggingFace Transformers (available for TTS)

---

## 4. FAQ Module (Instant Answers to Frequent Queries)

### Technical Implementation:

**Data Sources:**
- `healthfaq.csv` - General health FAQs
- `vaccination.csv` - Vaccination-related Q&A
- `outbreak.csv` - Disease outbreak information
- `health_knowledge_base.csv` - Comprehensive health knowledge base

**Knowledge Base Construction:**
1. **Data Loading**: All CSV files loaded using `load_dataset()` function with:
   - UTF-8 encoding (fallback to latin1)
   - Column normalization (lowercase, stripped)
   - Category tagging for each dataset
2. **Data Merging**: 
   ```python
   kb = pd.concat([faq_df, vaccine_df, outbreak_df, knowledge_base_df])
   kb = kb.dropna(subset=["question", "answer"]).drop_duplicates(subset=['question'])
   ```

**Semantic Search Architecture:**

1. **Embedding Model**: 
   - `SentenceTransformer("all-MiniLM-L6-v2")` - Lightweight, fast embedding model
   - 384-dimensional embeddings
   - Cached using `@st.cache_resource` for performance

2. **Embedding Generation**:
   - All questions in knowledge base pre-embedded: `kb_embeddings = compute_embeddings(kb["question"].tolist())`
   - User query embedded on-the-fly: `q_emb = embedder.encode(query, convert_to_tensor=True)`

3. **Similarity Search**:
   - Cosine similarity: `util.pytorch_cos_sim(q_emb, kb_embeddings)[0]`
   - Returns similarity scores for all questions
   - Top match identified: `top_idx = int(torch.argmax(scores).item())`
   - Confidence threshold: 0.35 (35% similarity minimum)

4. **Answer Retrieval**:
   - If similarity score ≥ 0.35: Returns answer with source category and confidence
   - If similarity < 0.35: Falls back to Gemini API

**Fallback Mechanism:**
- If no good match found in knowledge base, queries Google Gemini 2.5 Flash
- Maintains conversation history (last 6 messages) for context-aware responses

**Quick Questions Feature:**
- Sidebar buttons for common queries (Flu Symptoms, Diabetes Treatment, etc.)
- Pre-populates chat input for instant access

**Key Technologies:**
- Sentence Transformers (HuggingFace)
- PyTorch for tensor operations
- Cosine similarity for semantic matching
- Google Gemini API as fallback
- Pandas for data management

---

## 5. Disease Prediction (XGBoost ML Model)

### Technical Implementation:

**Model Architecture:**
- **Algorithm**: XGBoost (Extreme Gradient Boosting) Classifier
- **Model File**: `model/xgboost_model.json` (JSON format, lightweight)
- **Input Features**: 133 binary features (one-hot encoded symptoms)
- **Output**: Disease class prediction + probability score

**Data Preprocessing:**

1. **Training Data**:
   - Source: `data/dataset.csv` → processed to `data/clean_dataset.tsv`
   - One-hot encoding: `pd.get_dummies()` converts symptom columns to binary features
   - Aggregation: `groupby().agg(np.max)` handles multiple symptom columns
   - Final shape: 133 symptom features + 1 disease label

2. **Inference Preprocessing**:
   - User-selected symptoms converted to binary array via `prepare_symptoms_array()`
   - Creates zero-initialized array of shape (1, 133)
   - Sets corresponding symptom indices to 1
   - Returns numpy array ready for model input

**Prediction Pipeline:**

1. **Model Loading**:
   ```python
   disease_model = DiseaseModel()
   disease_model.load_xgboost('model/xgboost_model.json')
   ```

2. **Prediction**:
   ```python
   prediction, prob = disease_model.predict(X)
   ```
   - `model.predict(X)`: Returns disease class index
   - `model.predict_proba(X)`: Returns probability distribution
   - Disease name retrieved from categorical labels: `self.diseases[disease_pred_idx]`

3. **Output**:
   - Disease name (string)
   - Probability score (0-1, displayed as percentage)

**Model Training** (from `app_code/train.py`):
- Train-test split: 80-20
- Label encoding for disease classes
- Default XGBoost parameters
- Model saved in both binary (`.dat.gz`) and JSON formats

**Key Technologies:**
- XGBoost library
- NumPy for array operations
- Pandas for data handling
- Scikit-learn for preprocessing (LabelEncoder, train_test_split)

---

## 6. Smart Chatbot (Medical Knowledge Base)

### Technical Implementation:

**Hybrid Architecture:**
- **Primary**: Semantic search over structured knowledge base
- **Fallback**: Generative AI (Google Gemini) for open-ended questions

**Knowledge Base Structure:**
- **Multiple Sources**: FAQ, Vaccination, Outbreak, General Health KB
- **Unified Format**: Question-Answer pairs with category tags
- **Deduplication**: Removes duplicate questions across sources

**Semantic Search System:**

1. **Embedding Pipeline**:
   - Model: `all-MiniLM-L6-v2` (384-dim embeddings)
   - Pre-computed embeddings for all KB questions
   - Query embeddings computed on-demand
   - Uses PyTorch tensors for GPU acceleration (if available)

2. **Retrieval Algorithm**:
   - Cosine similarity between query and all KB questions
   - Threshold-based filtering (35% similarity minimum)
   - Returns top match with confidence score
   - Includes source attribution (category)

3. **Conversation Management**:
   - Chat history stored in `st.session_state.chat_history`
   - Last 6 messages used for context in Gemini fallback
   - Timestamp tracking for each message
   - ChatGPT-style UI with `st.chat_message()` components

**Fallback to Generative AI:**
- Triggered when semantic search confidence < 35%
- Uses Google Gemini 2.5 Flash model
- Context-aware: Includes recent conversation history
- Handles open-ended medical questions

**UI Features:**
- Real-time chat interface
- Quick question buttons in sidebar
- Source attribution for answers
- Confidence scores displayed
- Message history persistence

**Key Technologies:**
- Sentence Transformers (semantic search)
- PyTorch (tensor operations)
- Google Gemini API (generative fallback)
- Streamlit (UI framework)
- Pandas (data management)
- Cosine similarity (matching algorithm)

---

## Overall System Architecture

**Frontend:**
- Streamlit web application
- Multi-page interface with sidebar navigation
- Real-time chat interface
- Audio input widgets

**Backend:**
- Python-based ML pipeline
- XGBoost model for disease prediction
- Sentence Transformers for semantic search
- Google Gemini API integration

**Data Layer:**
- CSV-based knowledge bases
- TSV format for training data
- JSON format for ML model storage
- Session state for temporary data

**APIs & Services:**
- Google Gemini 2.5 Flash (STT + Generative AI)
- HuggingFace Sentence Transformers (embeddings)
- Local ML model inference (XGBoost)

