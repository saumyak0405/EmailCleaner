from summarizer import summarize_email, get_summarizer_pipeline
import streamlit as st
import pandas as pd
from datetime import date, datetime, timedelta
from gmail_service import authenticate_gmail, get_emails, delete_emails
from ml_model import (
    initialize_model,
    filter_emails_contextually,
    parse_user_query,
    filter_emails_by_intent
)

# -------------------- Initialization & Caching --------------------

@st.cache_resource
def init_gmail_service():
    return authenticate_gmail()

@st.cache_resource
def init_ml_models():
    initialize_model()
    return True

@st.cache_resource
def init_summarizer_pipeline():
    return get_summarizer_pipeline()

st.set_page_config(page_title="Email Inbox Cleaner", layout="wide")
st.title("📧 Email Inbox Cleaner")
st.write("This app fetches your Gmail inbox and filters emails based on keyword, sentiment, or natural language intent.")

# Initialize models and pipelines
init_ml_models()
init_summarizer_pipeline()

# Session states
if 'delete_initiated' not in st.session_state:
    st.session_state['delete_initiated'] = False
if 'confirm_deletion_checked' not in st.session_state:
    st.session_state['confirm_deletion_checked'] = False

# --- Step 1: Gmail Authentication ---
if st.button("🔐 Authenticate Gmail"):
    try:
        service = init_gmail_service()
        st.session_state['service'] = service
        st.success("✅ Gmail authenticated successfully!")
    except Exception as e:
        st.error(f"Authentication failed: {e}. Please ensure 'credentials.json' is correctly configured.")

# --- Step 2: Filter Controls ---
sentiment_filter = st.selectbox("🧠 Filter by Sentiment", ["All", "Positive", "Negative", "Neutral"])
filter_mode = st.radio("Select Filter Type", ["Keyword-Based", "Intent-Based"])
manual_start_date = st.date_input("Manually Set Start Date (optional)", value=None)
manual_end_date = st.date_input("Manually Set End Date (optional)", value=None)

# --- Step 3: Email Filtering ---
if 'service' in st.session_state:
    user_input = st.text_input("Enter your filter query (e.g., 'invoice', 'emails from last week')")

    if user_input:
        parsed_query_dates = parse_user_query(user_input)
        query_start_date = parsed_query_dates.get("start_date")
        query_end_date = parsed_query_dates.get("end_date")

        final_start_date = manual_start_date if manual_start_date else query_start_date
        final_end_date = manual_end_date if manual_end_date else query_end_date

        if 'emails_df' not in st.session_state or st.button("🔄 Refetch Emails"):
            with st.spinner("📥 Fetching emails from Gmail..."):
                df = get_emails(
                    st.session_state['service'],
                    max_results=100,
                    start_date=final_start_date,
                    end_date=final_end_date
                )
                df.columns = [col.strip().lower() for col in df.columns]
                if 'body' not in df.columns:
                    df['body'] = ""
                st.session_state['emails_df'] = df
        else:
            df = st.session_state['emails_df']

        st.write("### 📬 All Fetched Emails (up to 100)")
        if not df.empty:
            st.dataframe(df[['subject', 'sender', 'date_str', 'snippet']].head(10))
            st.info(f"Fetched {len(df)} emails within the specified date range.")
        else:
            st.warning("No emails fetched. Please check your query or date range.")

        if not df.empty:
            if filter_mode == "Keyword-Based":
                filtered_df = filter_emails_contextually(
                    df.copy(),
                    user_input,
                    debug=True,
                    sentiment_filter=None if sentiment_filter == "All" else sentiment_filter.lower()
                )
            else:  # Intent-Based
                structured_query = parse_user_query(user_input)
                structured_query.pop("start_date", None)
                structured_query.pop("end_date", None)
                filtered_df = filter_emails_by_intent(df.copy(), structured_query, debug=True)

            # --- Categorization ---
            def categorize_email(subject, body):
                content = f"{subject} {body}".lower()
                if any(word in content for word in ["invoice", "payment", "receipt", "bill"]):
                    return "Finance"
                elif any(word in content for word in ["resume", "interview", "job", "application"]):
                    return "Job/Application"
                elif any(word in content for word in ["meeting", "schedule", "calendar", "appointment"]):
                    return "Reminders/Meetings"
                elif any(word in content for word in ["newsletter", "blog", "update", "subscribe"]):
                    return "Newsletters/Promotions"
                elif any(word in content for word in ["project", "submission", "assignment", "course"]):
                    return "Academics/Projects"
                elif any(word in content for word in ["order", "tracking", "delivery", "shipped"]):
                    return "Order/Delivery"
                else:
                    return "Others"

            if not filtered_df.empty:
                filtered_df['category'] = filtered_df.apply(
                    lambda row: categorize_email(row.get('subject', ''), row.get('body', '')),
                    axis=1
                )

                if 'category' not in filtered_df.columns:
                    filtered_df['category'] = 'Uncategorized'

                if 'sentiment' not in filtered_df.columns:
                    filtered_df['sentiment'] = 'Unknown'

                st.write(f"### ✅ Filtered Emails ({filter_mode} - {len(filtered_df)} found)")
                st.dataframe(filtered_df[['subject', 'sender', 'date_str', 'category', 'sentiment']])

                # --- Summarization ---
                st.write("### 📝 Summarize Emails")
                for i, row in filtered_df.iterrows():
                    with st.expander(f"✉️ [{i+1}] Subject: {row.get('subject', 'No Subject')[:70]}..."):
                        st.markdown(f"**From:** {row.get('sender', 'Unknown')}")
                        st.markdown(f"**Date:** {row.get('date_str', 'Unknown')}")
                        st.markdown(f"**Category:** {row.get('category', 'N/A')}")
                        st.markdown(f"**Sentiment:** {row.get('sentiment', 'N/A')}")
                        st.markdown("---")
                        st.markdown("**📩 Email Body (Snippet):**")
                        st.write(row.get("snippet", "No snippet available."))

                        if st.checkbox(f"Show Full Body and Summarize ({i+1})", key=f"sum_full_{i}"):
                            st.markdown("**Full Email Body:**")
                            st.markdown(row.get('body', 'No full body content available.'))
                            with st.spinner("Generating Summary..."):
                                summary = summarize_email(row.get('body', ''))
                                st.markdown("**📝 Summary:**")
                                st.success(summary)

                # --- Download Filtered Emails ---
                st.download_button(
                    "📥 Download Filtered Emails (CSV)",
                    data=filtered_df.to_csv(index=False).encode('utf-8'),
                    file_name="filtered_emails.csv",
                    mime="text/csv"
                )

                # --- Deletion Section ---
                st.markdown("## 🗑️ Manage Filtered Emails")
                st.warning("🚨 Deleting emails will move them to your Gmail trash. This action cannot be undone from the app.")

                if st.button("🚨 Move ALL Filtered Emails to Trash", key="main_delete_button"):
                    st.session_state['delete_initiated'] = True
                    st.session_state['confirm_deletion_checked'] = False

                if st.session_state['delete_initiated']:
                    st.warning("Are you sure? This action is not reversible from within the app.")
                    st.session_state['confirm_deletion_checked'] = st.checkbox(
                        "⚠️ Yes, I confirm I want to move these emails to trash.",
                        key="confirm_actual_deletion"
                    )

                    if st.session_state['confirm_deletion_checked']:
                        try:
                            email_ids_to_delete = filtered_df['id'].tolist()
                            if not email_ids_to_delete:
                                st.info("No emails to delete.")
                            else:
                                deleted_count = delete_emails(st.session_state['service'], email_ids_to_delete)
                                st.success(f"✅ {deleted_count} email(s) moved to trash.")

                                st.write("### 🧾 Details of Emails Moved to Trash")
                                st.dataframe(filtered_df[['subject', 'sender', 'date_str', 'category']])

                                st.download_button(
                                    "📄 Download Deletion Log (CSV)",
                                    data=filtered_df.to_csv(index=False).encode('utf-8'),
                                    file_name="deleted_emails_log.csv",
                                    mime="text/csv"
                                )

                                st.session_state['delete_initiated'] = False
                                st.session_state['confirm_deletion_checked'] = False
                                if 'emails_df' in st.session_state:
                                    del st.session_state['emails_df']
                                st.experimental_rerun()

                        except Exception as e:
                            st.error(f"❌ Deletion process failed: {e}")
                    else:
                        st.info("Please confirm deletion by checking the box.")
                        if st.button("Cancel Deletion", key="cancel_delete_button"):
                            st.session_state['delete_initiated'] = False
                            st.session_state['confirm_deletion_checked'] = False
                            st.experimental_rerun()
                else:
                    st.info("Click 'Move ALL Filtered Emails to Trash' to initiate deletion.")
            else:
                st.info("No emails matched your filter criteria.")
        else:
            st.info("No emails available to filter. Please fetch emails first.")
