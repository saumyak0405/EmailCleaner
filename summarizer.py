from transformers import pipeline

# Global summarizer instance
_summarizer_pipeline = None

def get_summarizer_pipeline():
    """Lazily load and return the T5 summarizer pipeline."""
    global _summarizer_pipeline
    if _summarizer_pipeline is None:
        _summarizer_pipeline = pipeline("summarization", model="t5-small", tokenizer="t5-small")
    return _summarizer_pipeline

def summarize_email(email_text):
    summarizer = get_summarizer_pipeline() # Get the initialized pipeline

    try:
        # Clean and prepare text
        cleaned_text = email_text.strip().replace('\n', ' ')

        if not cleaned_text:
            return "No content available to summarize."
        if len(cleaned_text.split()) < 10: # Too short for meaningful summary
            return f"Email is too short for detailed summary: '{cleaned_text}'"

        input_text = "summarize: " + cleaned_text

        # T5-small has a max token limit of 512 — truncate input if needed
        # A simple split by space is used to avoid adding complex tokenization logic here
        if len(input_text.split()) > 512:
            input_text = ' '.join(input_text.split()[:500]) # Trim slightly more to be safe

        summary = summarizer(
            input_text,
            max_length=60,  # Increased max_length slightly for potentially better summaries
            min_length=15,  # Increased min_length for more meaningful summaries
            do_sample=False
        )

        return summary[0]['summary_text'].strip()

    except Exception as e:
        return f"❌ Error summarizing email: {str(e)}. Please try again."