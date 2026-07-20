# HIV Resistance Tracker

This project contains a Streamlit dashboard for reviewing HIV resistance-related mutation patterns and generating a basic clinical summary.

## Run locally

1. Create and activate a virtual environment.
2. Install dependencies from requirements.txt.
3. Start the app with:

```bash
streamlit run hivtracker.py
```

## Notes

- The app uses built-in mutation heuristics and can run without a Groq API key.
- Set the GROQ_API_KEY environment variable to enable the AI assistant.
