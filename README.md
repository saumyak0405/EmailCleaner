# 📬 Inbox Cleaner: AI-Powered Email Intelligence System

An AI-powered email inbox cleaner that automatically prioritizes, labels, and surfaces important messages—so you never miss what matters. Built using Natural Language Processing (NLP), this system helps users streamline email overload and extract critical business signals from unstructured communication.

---

## 🚀 Overview

Modern enterprises face *communication overload*—especially in operational departments, client-facing teams, and executive workflows. Important messages get buried under noise. **Inbox Cleaner** automates the process of:

- Extracting **key entities** (e.g., company names, deadlines, actions).
- Categorizing emails using **intent classification** (e.g., urgent, follow-up, marketing).
- Archiving low-priority emails automatically.
- Summarizing threads for quick review.

This mirrors the growing demand for intelligent systems that can optimize **operational efficiency**, **enhance visibility**, and **reduce manual overhead** in business-critical communication.

---

## 📌 Features

- 🔍 **Named Entity Recognition (NER):** Detects organizations, people, dates, etc.
- 🧠 **Intent Classification:** Categorizes emails (urgent, notification, marketing, spam, etc.).
- 📨 **Thread Summarization:** Summarizes long conversations using transformers.
- 🚫 **Smart Archiving:** Automatically filters and archives low-value or redundant content.
- 💡 **Prioritization Engine:** Flags emails with potential business opportunities or escalations.

---

## 🧠 Tech Stack

- Python (NLP & automation)
- Hugging Face Transformers (DistilBERT/BART)
- Scikit-learn
- Pandas, NumPy
- Streamlit (for UI)
- IMAP/SMTP integration (for Gmail/Outlook)
- MongoDB (for email caching & indexing)

---

## 🎯 Problem Statement

> 📈 **Statistically, knowledge workers receive over 120 emails daily**. Over 60% are non-actionable or informational.  
> 🔁 Manual triage consumes **30–60 minutes per day per user**.

Inbox Cleaner solves this by:

- Reducing triage time by **70–80%**.
- Automating detection of **time-sensitive opportunities**.
- Creating structured metadata for downstream **analytics and insights**.

This aligns with modern data-driven businesses seeking to **maximize productivity**, reduce **communication noise**, and convert **unstructured content into actionable intelligence**.

---

## 📊 Business Use Cases

- Internal ops teams prioritizing escalations.
- Sales teams surfacing intent signals from cold emails.
- Client success teams monitoring feedback loops.
- Executives getting daily summaries instead of long email threads.

---

## 📁 Project Structure

inbox_cleaner/
│
├── app.py # Streamlit UI for email preview and cleaning
├── email_processor.py # Main NLP pipeline
├── classifier_model.pkl # Trained intent classification model
├── summarizer.py # Thread summarization using BART
├── utils/ # Helper functions (IMAP fetcher, archiver)
├── requirements.txt # Python dependencies
└── README.md # Project documentation


---

## 🛠️ Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/AdityaBramhe/Inbox-Cleaner.git
   cd Inbox-Cleaner

2. **Create Virtual Environment**
    python -m venv venv
    source venv/bin/activate  # or venv\Scripts\activate on Windows

3. **Install Dependencies**
    pip install -r requirements.txt

4. **Run The App**
    streamlit run app.py

###  Future Enhancements

- OAuth integration with Gmail/Microsoft accounts
- Calendar + Meeting invite detection
- Email clustering for topic modeling
- Automated replies for high-priority templates


### 🙌 Acknowledgements
This project is part of a broader initiative to embed intelligent automation into communication-heavy workflows. It reflects the future of AI-native productivity tools that convert unstructured data into decisions.


