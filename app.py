import os
import re
import json
import nltk
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK dependencies
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

app = Flask(__name__)

class NLPProcessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer()
        self.model = MultinomialNB()
        self._train_intent_classifier()

    def preprocess(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = nltk.word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(w) for w in tokens if w not in self.stop_words]
        return " ".join(tokens)

    def _train_intent_classifier(self):
        # Intents dataset
        training_data = [
            ("hi hello hey good morning good evening", "greeting"),
            ("register apply sign up join internship application", "register"),
            ("help support guide FAQ options status", "help"),
            ("thank you thanks appreciate clear", "thank_you"),
            ("what is this internship scope details", "faq_info")
        ]
        
        corpus = [self.preprocess(text) for text, _ in training_data]
        labels = [label for _, label in training_data]
        
        X = self.vectorizer.fit_transform(corpus)
        self.model.fit(X, labels)

    def predict_intent(self, text):
        clean_text = self.preprocess(text)
        if not clean_text.strip():
            return "unknown"
        vec = self.vectorizer.transform([clean_text])
        prob = self.model.predict_proba(vec).max()
        if prob > 0.3:
            return self.model.predict(vec)[0]
        return "unknown"

nlp = NLPProcessor()

# Session state storage for active user interactions
user_sessions = {}

def extract_entities(text, current_step):
    entities = {}
    if current_step == 'awaiting_name':
        match = re.search(r'(?:my name is|i am|i\'m)\s+([a-zA-Z\s]+)', text, re.IGNORECASE)
        entities['name'] = match.group(1).strip().title() if match else text.strip().title()
    elif current_step == 'awaiting_email':
        match = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)
        if match:
            entities['email'] = match.group(0).lower()
    elif current_step == 'awaiting_field':
        entities['field'] = text.strip()
    elif current_step == 'awaiting_exp':
        entities['experience'] = text.strip()
    return entities

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_id = data.get("user_id", "default_user")
    user_message = data.get("message", "").strip()

    if user_id not in user_sessions:
        user_sessions[user_id] = {"step": "idle", "data": {}}

    session = user_sessions[user_id]
    step = session["step"]
    intent = nlp.predict_intent(user_message)

    # Global intent handling override
    if intent == "help":
        return jsonify({
            "response": "I can help you register for the internship. Type 'register' to begin, or provide details like your name and email when prompted.",
            "status": "in_progress"
        })
    if intent == "thank_you":
        return jsonify({"response": "You're welcome! Let me know if you need anything else.", "status": "in_progress"})

    # Dialogue State Machine
    if step == "idle":
        if intent in ["greeting", "register"] or "register" in user_message.lower():
            session["step"] = "awaiting_name"
            return jsonify({
                "response": "Hello! Welcome to Data Alcott Systems Internship Registration (Task: AI-SS-001). Let's get started. Please enter your **full name**:",
                "status": "in_progress"
            })
        return jsonify({
            "response": "Welcome! I am your AI Registration Assistant. Type **'register'** to begin your application.",
            "status": "in_progress"
        })

    elif step == "awaiting_name":
        entities = extract_entities(user_message, step)
        session["data"]["name"] = entities.get("name", user_message)
        session["step"] = "awaiting_email"
        return jsonify({
            "response": f"Nice to meet you, **{session['data']['name']}**! Next, please provide your **email address**:",
            "status": "in_progress"
        })

    elif step == "awaiting_email":
        entities = extract_entities(user_message, step)
        if "email" not in entities:
            return jsonify({
                "response": "That doesn't look like a valid email address. Please enter a valid email (e.g., student@example.com):",
                "status": "in_progress"
            })
        session["data"]["email"] = entities["email"]
        session["step"] = "awaiting_field"
        return jsonify({
            "response": "Email saved! What is your **field of study or current degree** (e.g., Computer Science, Data Analytics)?",
            "status": "in_progress"
        })

    elif step == "awaiting_field":
        entities = extract_entities(user_message, step)
        session["data"]["field"] = entities.get("field", user_message)
        session["step"] = "awaiting_exp"
        return jsonify({
            "response": "Got it. How would you describe your **programming experience** (e.g., Beginner, Intermediate, Python/NLP exposure)?",
            "status": "in_progress"
        })

    elif step == "awaiting_exp":
        entities = extract_entities(user_message, step)
        session["data"]["experience"] = entities.get("experience", user_message)
        session["step"] = "completed"

        reg_data = session["data"]
        confirmation = (
            f"🎉 **Registration Complete!**\n\n"
            f"• **Name:** {reg_data['name']}\n"
            f"• **Email:** {reg_data['email']}\n"
            f"• **Field of Study:** {reg_data['field']}\n"
            f"• **Experience:** {reg_data['experience']}\n\n"
            f"Your application for **Free Online AI & Data Science Internship Task AI-SS-001** is recorded!"
        )
        return jsonify({"response": confirmation, "status": "completed"})

    elif step == "completed":
        return jsonify({
            "response": "You have already completed the registration. To register another student, refresh the page.",
            "status": "completed"
        })

if __name__ == "__main__":
    app.run(debug=True, port=5000)