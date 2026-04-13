import os
import pickle
import pandas as pd
from datetime import datetime
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
import base64

# Gmail API scope allowing modification and deletion of messages (moving to trash)
SCOPES = ['https://www.googleapis.com/auth/gmail.modify']

def authenticate_gmail():
    """Authenticate user and return Gmail service client."""
    creds = None
    if os.path.exists('token.pickle'):
        with open('token.pickle', 'rb') as token:
            creds = pickle.load(token)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.pickle', 'wb') as token:
            pickle.dump(creds, token)

    return build('gmail', 'v1', credentials=creds)

def get_email_body(msg_payload):
    """Extracts the plain text body from an email message payload."""
    if 'parts' in msg_payload:
        for part in msg_payload['parts']:
            # Prioritize plain text parts
            if part['mimeType'] == 'text/plain':
                if 'data' in part['body']:
                    return base64.urlsafe_b64decode(part['body']['data']).decode('utf-8')
            # Look for nested parts
            if 'parts' in part:
                return get_email_body(part) # Recursive call
    elif 'body' in msg_payload and 'data' in msg_payload['body']:
        # Fallback for simple messages without parts or if text/plain is directly in body
        return base64.urlsafe_b64decode(msg_payload['body']['data']).decode('utf-8')
    return "" # Return empty string if no suitable body is found

def get_emails(service, max_results=100, start_date=None, end_date=None):
    """Fetch emails within a date range and return as DataFrame."""
    query_parts = []
    if start_date:
        query_parts.append(f"after:{start_date.strftime('%Y/%m/%d')}")
    if end_date:
        query_parts.append(f"before:{end_date.strftime('%Y/%m/%d')}")
    query = " ".join(query_parts)

    try:
        result = service.users().messages().list(
            userId='me',
            maxResults=max_results,
            q=query
        ).execute()
        messages = result.get('messages', [])
    except Exception as e:
        print(f"Error fetching email list: {e}")
        return pd.DataFrame() # Return empty DataFrame on error

    email_list = []
    for msg in messages:
        try:
            msg_data = service.users().messages().get(userId='me', id=msg['id'], format='full').execute()
            snippet = msg_data.get('snippet', '')
            payload = msg_data.get("payload", {})
            headers = payload.get("headers", [])
            body = get_email_body(payload) # Get full email body

            subject = sender = date_str = ""
            for header in headers:
                name = header["name"]
                if name == "Subject":
                    subject = header["value"]
                elif name == "From":
                    sender = header["value"]
                elif name == "Date":
                    date_str = header["value"]

            # Parse date string to datetime object
            try:
                # Handle various date formats. This is a common one.
                # More robust parsing might be needed for unusual formats.
                date_obj = datetime.strptime(date_str, '%a, %d %b %Y %H:%M:%S %z')
            except ValueError:
                try:
                    # Try another common format if the first fails
                    date_obj = datetime.strptime(date_str, '%a, %d %b %Y %H:%M:%S %Z')
                except ValueError:
                    date_obj = None # Fallback if date cannot be parsed

            email_list.append({
                "id": msg['id'],
                "subject": subject,
                "sender": sender,
                "snippet": snippet, # Keep snippet for quick display if needed
                "body": body,      # Full email body
                "date_str": date_str, # Original date string
                "date": date_obj   # Parsed date object
            })
        except Exception as e:
            print(f"Error fetching full message for ID {msg['id']}: {e}")
            continue

    return pd.DataFrame(email_list)

def delete_emails(service, message_ids):
    """Moves emails to trash (can be undone from Gmail trash)."""
    deleted = 0
    for msg_id in message_ids:
        try:
            # This moves the email to trash, not permanently deletes it.
            # To permanently delete, the 'gmail.compose' scope is often required,
            # and you would use service.users().messages().delete()
            service.users().messages().trash(userId='me', id=msg_id).execute()
            print(f"✅ Moved email ID: {msg_id} to trash.")
            deleted += 1
        except Exception as e:
            print(f"❌ Failed to move email {msg_id} to trash: {e}")
    return deleted