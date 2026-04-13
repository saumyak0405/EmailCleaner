from gmail_service import authenticate_gmail, get_emails, delete_emails

def test_delete_emails():
    service = authenticate_gmail()
    
    # Fetch a few recent emails
    df = get_emails(service, max_results=5)
    print("\n📬 Emails Fetched:")
    print(df[['subject', 'id']])

    if df.empty:
        print("⚠️ No emails found to delete.")
        return

    # Delete the fetched emails
    message_ids = df["id"].tolist()
    deleted_count = delete_emails(service, message_ids)
    print(f"\n🗑️ {deleted_count} email(s) deleted.")

if __name__ == "__main__":
    test_delete_emails()
