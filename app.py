import streamlit as st
import joblib
import re
import nltk
import speech_recognition as sr

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Intent Classifier",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #f8fafc 0%,
            #eef2ff 50%,
            #f8fafc 100%
        );
    }

    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .stButton > button {
        border-radius: 12px;
        font-weight: 600;
        min-height: 45px;
    }

    textarea {
        border-radius: 12px !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# NLTK RESOURCES
# =====================================================

@st.cache_resource
def load_nltk():

    nltk.download(
        "stopwords",
        quiet=True
    )

    nltk.download(
        "wordnet",
        quiet=True
    )

    nltk.download(
        "omw-1.4",
        quiet=True
    )

    return (
        set(stopwords.words("english")),
        WordNetLemmatizer()
    )


stop_words, lemmatizer = load_nltk()


# =====================================================
# LOAD MODEL AND VECTORIZER
# =====================================================

@st.cache_resource
def load_models():

    model = joblib.load(
        "models/intent_model.pkl"
    )

    vectorizer = joblib.load(
        "models/tfidf_vectorizer.pkl"
    )

    return model, vectorizer


model, vectorizer = load_models()


# =====================================================
# TEXT PREPROCESSING
# =====================================================

def preprocess_text(text):

    # Lowercase
    text = text.lower()

    # Remove special characters
    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    # Tokenization
    words = text.split()

    # Remove stopwords
    words = [
        word
        for word in words
        if word not in stop_words
    ]

    # Lemmatization
    words = [
        lemmatizer.lemmatize(word)
        for word in words
    ]

    return " ".join(words)


# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_intent(text):

    cleaned_text = preprocess_text(text)

    text_vector = vectorizer.transform(
        [cleaned_text]
    )

    prediction = model.predict(
        text_vector
    )

    return prediction[0]


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🤖 AI Intent")

    st.divider()

    st.subheader("🧠 Model")

    st.info(
        "SVM (LinearSVC)"
    )

    st.subheader("🔢 Vectorization")

    st.info(
        "TF-IDF"
    )

    st.subheader("📝 Preprocessing")

    st.write("✓ Lowercase")
    st.write("✓ Special character removal")
    st.write("✓ Stopword removal")
    st.write("✓ Lemmatization")

    st.divider()

    st.subheader(
        "🎯 Supported Intents"
    )

    intents = [
        "order_tracking",
        "cancel_order",
        "refund_request",
        "payment_failed",
        "payment_methods",
        "password_reset",
        "account_locked",
        "delivery_delay",
        "wrong_item",
        "damaged_item"
    ]

    for intent in intents:

        st.write(
            "•",
            intent
        )

    st.divider()

    st.caption(
        "NLP Intent Classification Project"
    )


# =====================================================
# HEADER
# =====================================================

st.title(
    "🤖 AI Intent Classifier"
)

st.caption(
    "Understand customer requests using "
    "NLP & Machine Learning"
)

st.divider()


# =====================================================
# TEXT AND VOICE TABS
# =====================================================

text_tab, voice_tab = st.tabs(
    [
        "⌨️ Text Prediction",
        "🎤 Voice Prediction"
    ]
)


# =====================================================
# TEXT PREDICTION
# =====================================================

with text_tab:

    st.subheader(
        "💬 Customer Message"
    )

    st.write(
        "Enter a customer message to predict "
        "the corresponding intent."
    )

    text = st.text_area(
        "Message",
        placeholder=(
            "Example: Where is my package?"
        ),
        height=130,
        label_visibility="collapsed"
    )


    # Predict button

    if st.button(
        "🔍 Predict Intent",
        type="primary",
        use_container_width=True,
        key="text_prediction"
    ):

        if text.strip() == "":

            st.warning(
                "⚠️ Please enter a message."
            )

        else:

            intent = predict_intent(
                text
            )

            st.subheader(
                "🎯 Predicted Intent"
            )

            st.success(
                intent
            )

            st.write(
                "📝 **Input:**",
                text
            )

            with st.expander(
                "🔎 View processed text"
            ):

                cleaned_text = preprocess_text(
                    text
                )

                st.write(
                    "Processed text:"
                )

                st.code(
                    cleaned_text
                )


# =====================================================
# VOICE PREDICTION
# =====================================================

with voice_tab:

    st.subheader(
        "🎤 Voice Input"
    )

    st.write(
        "Click the microphone button and "
        "speak your customer message."
    )

    audio_value = st.audio_input(
        "Record your message",
        key="voice_recorder"
    )


    if audio_value:

        recognizer = sr.Recognizer()

        try:

            # -----------------------------------------
            # Read recorded audio
            # -----------------------------------------

            with sr.AudioFile(
                audio_value
            ) as source:

                audio = recognizer.record(
                    source
                )


            # -----------------------------------------
            # Speech to Text
            # -----------------------------------------

            text_from_voice = (
                recognizer.recognize_google(
                    audio
                )
            )


            # -----------------------------------------
            # Display recognized text
            # -----------------------------------------

            st.success(
                "🗣️ Speech recognized successfully!"
            )

            st.subheader(
                "📝 You Said"
            )

            st.info(
                text_from_voice
            )


            # -----------------------------------------
            # Predict Intent
            # -----------------------------------------

            intent = predict_intent(
                text_from_voice
            )


            st.subheader(
                "🎯 Voice Predicted Intent"
            )

            st.success(
                intent
            )


            # -----------------------------------------
            # Processed Text
            # -----------------------------------------

            with st.expander(
                "🔎 View processed text"
            ):

                cleaned_text = preprocess_text(
                    text_from_voice
                )

                st.write(
                    "Processed text:"
                )

                st.code(
                    cleaned_text
                )


        except sr.UnknownValueError:

            st.error(
                "❌ Sorry, I could not understand "
                "the audio."
            )


        except sr.RequestError:

            st.error(
                "❌ Speech recognition service "
                "is unavailable."
            )


        except Exception as e:

            st.error(
                f"❌ Error: {e}"
            )


# =====================================================
# NLP PIPELINE
# =====================================================

st.divider()

st.subheader(
    "🔄 NLP Pipeline"
)

col1, col2, col3, col4, col5 = st.columns(5)


with col1:

    st.info(
        "🎤 / ⌨️\n\nInput"
    )


with col2:

    st.info(
        "🧹\n\nPreprocessing"
    )


with col3:

    st.info(
        "🔢\n\nTF-IDF"
    )


with col4:

    st.info(
        "🧠\n\nSVM"
    )


with col5:

    st.success(
        "🎯\n\nIntent"
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Built with Python • NLTK • TF-IDF • SVM • "
    "Speech Recognition • Streamlit"
)