import spacy
import pandas as pd
import numpy as np
from spacy.matcher import PhraseMatcher
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import fuzz
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime, timedelta

# Global placeholders
nlp = None
global_matcher = None
preprocessed_intents = None
sentiment_analyzer = None

def initialize_model():
    global nlp, global_matcher, preprocessed_intents, sentiment_analyzer
    # Load 'en_core_web_md' if it's not already loaded
    if nlp is None:
        try:
            nlp = spacy.load("en_core_web_md")
        except OSError:
            print("Downloading spacy model 'en_core_web_md'...")
            spacy.cli.download("en_core_web_md")
            nlp = spacy.load("en_core_web_md")
    if sentiment_analyzer is None:
        sentiment_analyzer = SentimentIntensityAnalyzer()

    # Example intents
    intent_phrases = {
        "delivery": [
            "your order has been shipped", "tracking number", "expected delivery",
            "out for delivery", "your item is arriving", "shipped via", "dispatch",
            "package", "parcel"
        ],
        "meeting": [
            "schedule a call", "appointment", "calendar invite", "join the meeting",
            "meeting reminder", "webinar", "conference"
        ],
        "invoice": [
            "invoice", "bill", "payment due", "receipt", "payment confirmation",
            "transaction", "outstanding balance"
        ],
        "application": [
            "application", "job offer", "interview", "resume", "cv", "hiring",
            "candidate", "shortlisted"
        ],
        "newsletter": [
            "newsletter", "subscribe", "unsubscribe", "update", "latest news"
        ],
        "spam": [
            "spam", "promotion", "free offer", "win prize", "claim now", "urgent action"
        ]
    }

    preprocessed_intents = {}
    for intent_type, phrases in intent_phrases.items():
        phrase_docs = [nlp(p.lower()) for p in phrases]
        # Filter out docs without vectors to prevent errors in np.mean
        valid_docs = [doc for doc in phrase_docs if doc.has_vector and doc.vector_norm > 0]
        if valid_docs:
            preprocessed_intents[intent_type] = {
                "docs": phrase_docs,
                "avg_vector": np.mean([doc.vector for doc in valid_docs], axis=0)
            }
        else:
            preprocessed_intents[intent_type] = {"docs": phrase_docs, "avg_vector": None}


    global_matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    for intent_type, data in preprocessed_intents.items():
        if data["docs"]: # Add only if there are valid phrase docs
            global_matcher.add(intent_type, data["docs"])

def get_max_fuzzy_score(keyword, text):
    tokens = text.split()
    return max([fuzz.ratio(keyword, token) for token in tokens]) if tokens else 0

def get_sentiment_label(text):
    """Return sentiment label: positive, neutral, or negative."""
    score = sentiment_analyzer.polarity_scores(text)['compound']
    if score >= 0.3:
        return 'positive'
    elif score <= -0.3:
        return 'negative'
    else:
        return 'neutral'

def filter_emails_contextually(df, keyword, debug=False, sentiment_filter=None):
    if nlp is None:
        initialize_model() # Ensure model is initialized if not already

    keyword = keyword.lower()
    filtered_results = []

    # Prepare keyword doc for similarity check if it's not an intent
    keyword_doc = nlp(keyword)
    keyword_vector = keyword_doc.vector if keyword_doc.has_vector else None

    for idx, row in df.iterrows():
        subject = str(row.get('subject', '')).lower()
        content = str(row.get('body', '')).lower() # Use 'body' now
        sender = str(row.get('sender', '')).lower()
        combined_text = f"{subject} {content} {sender}"

        if not combined_text.strip(): # Skip empty emails
            continue

        doc = nlp(combined_text)

        phrase_matches = global_matcher(doc)
        matched_intents = set([nlp.vocab.strings[match_id] for match_id, start, end in phrase_matches])

        sim_score = 0
        if keyword in preprocessed_intents and preprocessed_intents[keyword]["avg_vector"] is not None:
            intent_vector = preprocessed_intents[keyword]["avg_vector"]
            if doc.has_vector and doc.vector_norm > 0:
                sim_score = cosine_similarity([doc.vector], [intent_vector])[0][0]
        elif keyword_vector is not None and doc.has_vector and doc.vector_norm > 0:
            sim_score = cosine_similarity([doc.vector], [keyword_vector])[0][0]


        fuzzy_subject = get_max_fuzzy_score(keyword, subject)
        fuzzy_content = get_max_fuzzy_score(keyword, content)
        fuzzy_sender = get_max_fuzzy_score(keyword, sender)
        max_fuzzy_score = max(fuzzy_subject, fuzzy_content, fuzzy_sender)

        matched = False
        if keyword in matched_intents:
            matched = True
        elif sim_score > 0.70: # Increased threshold for stricter similarity match
            matched = True
        elif max_fuzzy_score >= 70: # Increased threshold for stricter fuzzy match
            matched = True
        elif keyword in combined_text: # Exact keyword match as a fallback
            matched = True

        # SENTIMENT FILTERING
        sentiment_label = get_sentiment_label(combined_text)
        sentiment_match = (sentiment_filter is None or sentiment_filter == "all" or sentiment_label == sentiment_filter)

        if debug:
            print(f"→ Subject: {row.get('subject', '')[:50]}")
            print(f"→ Phrase matches: {matched_intents}")
            print(f"→ Cosine similarity: {sim_score:.2f}")
            print(f"→ Fuzzy (subject/content/sender): {fuzzy_subject}/{fuzzy_content}/{fuzzy_sender}")
            print(f"→ Max fuzzy score: {max_fuzzy_score}")
            print(f"→ Sentiment: {sentiment_label}")
            print(f"→ Matched (keyword logic): {matched}")
            print(f"→ Matched (sentiment): {sentiment_match}")
            print("-" * 60)

        if matched and sentiment_match:
            row["sentiment"] = sentiment_label  # optional: add to result
            filtered_results.append(row)

    return pd.DataFrame(filtered_results)


def parse_user_query(query):
    """Parse natural query like 'Application letter from VIT Vellore last week' into structured filter."""
    if nlp is None:
        initialize_model()

    doc = nlp(query.lower())
    include_sender = []
    include_keywords = []
    start_date = None
    end_date = None

    # 1. Extract entities like organizations, people, locations for sender
    for ent in doc.ents:
        if ent.label_ in ["ORG", "GPE", "PERSON"]:
            include_sender.append(ent.text) # Keep original case for sender matching initially

    tokens = [token.text for token in doc]
    if 'from' in tokens:
        from_index = tokens.index('from')
        # Grab next token after 'from' if exists and not already in include_sender
        if from_index + 1 < len(tokens):
            possible_sender = tokens[from_index + 1]
            if possible_sender not in include_sender:
                include_sender.append(possible_sender)

    # 2. Extract Keywords (focus on noun chunks and key verbs)
    main_keywords = []
    for chunk in doc.noun_chunks:
        main_keywords.append(chunk.text)
    for token in doc:
        if token.pos_ in ["NOUN", "PROPN", "VERB"] and token.text not in include_sender:
            main_keywords.append(token.text)
    include_keywords.extend(list(set(main_keywords))) # Remove duplicates

    # 3. Expand keywords based on simple heuristics
    # Prioritize if a specific "intent" keyword is present
    if "application" in query.lower() or any(k in query.lower() for k in ["job", "resume"]):
        include_keywords.extend(["application letter", "admission letter", "job application", "job offer", "interview"])
    if "invoice" in query.lower() or any(k in query.lower() for k in ["bill", "payment", "receipt"]):
        include_keywords.extend(["invoice", "bill", "payment due", "receipts", "transaction"])
    if "meeting" in query.lower() or any(k in query.lower() for k in ["call", "appointment", "calendar"]):
        include_keywords.extend(["meeting", "calendar invite", "appointment", "webinar"])
    if "spam" in query.lower() or any(k in query.lower() for k in ["promotion", "offer", "unsubscribe"]):
        include_keywords.extend(["unsubscribe", "promotion", "free offer", "spam", "marketing"])
    if "delivery" in query.lower() or any(k in query.lower() for k in ["order", "shipped", "tracking"]):
        include_keywords.extend(["delivery", "shipped", "tracking", "order status", "package"])

    # Remove sender names from keywords if they accidentally got in
    include_keywords = [k for k in include_keywords if k.lower() not in [s.lower() for s in include_sender]]


    # 4. Extract Date Information
    today = datetime.now().date()
    if "today" in doc.text:
        start_date = today
        end_date = today
    elif "yesterday" in doc.text:
        start_date = today - timedelta(days=1)
        end_date = today - timedelta(days=1)
    elif "last week" in doc.text:
        end_date = today
        start_date = today - timedelta(weeks=1)
    elif "last month" in doc.text:
        end_date = today
        start_date = today - timedelta(days=30) # Approximate month
    elif "last 7 days" in doc.text:
        end_date = today
        start_date = today - timedelta(days=7)
    elif "last 30 days" in doc.text:
        end_date = today
        start_date = today - timedelta(days=30)
    # Basic year extraction, e.g., "emails from 2023"
    for token in doc:
        if token.like_num and len(token.text) == 4 and token.text.isdigit():
            year = int(token.text)
            if 2000 <= year <= today.year: # Arbitrary reasonable range
                start_date = datetime(year, 1, 1).date()
                end_date = datetime(year, 12, 31).date()
                break # Only consider the first year found


    return {
        "include_sender": include_sender,
        "include_keywords": list(set(include_keywords)), # Ensure unique keywords
        "start_date": start_date,
        "end_date": end_date
    }

def match_sender(email_sender, targets):
    """Check if any target string is in the sender field."""
    email_sender = email_sender.lower()
    return any(
        (t.lower() in email_sender) or (fuzz.partial_ratio(t.lower(), email_sender) > 85)
        for t in targets
    )

def filter_emails_by_intent(df, structured_query, debug=False):
    """Filter emails using parsed query with sender and keyword matching."""
    if nlp is None:
        initialize_model()

    results = []
    keywords = [k.lower() for k in structured_query.get("include_keywords", [])]
    senders = [s.lower() for s in structured_query.get("include_sender", [])]

    for idx, row in df.iterrows():
        subject = str(row.get('subject', '')).lower()
        content = str(row.get('body', '')).lower() # Use 'body' now
        sender_full = str(row.get('sender', '')).lower() # Full sender string

        # 1. Sender match
        sender_matched = False
        if senders: # Only check if senders are specified
            sender_matched = match_sender(sender_full, senders)
        else: # If no senders are specified, this condition is considered true
            sender_matched = True

        # 2. Keyword match (fuzzy match in subject or content)
        keyword_matched = False
        if keywords: # Only check if keywords are specified
            # Combined check for fuzzy matching across subject and content
            keyword_matched = any(
                fuzz.partial_ratio(k, subject) > 75 or fuzz.partial_ratio(k, content) > 75 or k in subject or k in content
                for k in keywords
            )
        else: # If no keywords are specified, this condition is considered true
            keyword_matched = True

        # Combine conditions for a match
        overall_match = sender_matched and keyword_matched

        if debug:
            print("-----------")
            print(f"Subject: {subject[:60]}")
            print(f"Sender: {sender_full}")
            print(f"→ Senders to match: {senders}")
            print(f"→ Keywords to match: {keywords}")
            print(f"→ Sender match: {sender_matched}")
            print(f"→ Keyword match: {keyword_matched}")
            print(f"→ Overall Matched: {overall_match}")


        if overall_match:
            results.append(row)

    return pd.DataFrame(results)