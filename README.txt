DOCUMENT RAG ASSISTANT - STREAMLIT DEPLOYMENT

Files:
- app.py: Streamlit application converted from your Google Colab notebook
- requirements.txt: required Python libraries
- banned_words.txt: add one restricted word or phrase per line

LOCAL RUN:
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run: pip install -r requirements.txt
4. Run: streamlit run app.py
5. Enter your Groq API key in the app sidebar, or configure it in Streamlit Secrets.

STREAMLIT COMMUNITY CLOUD:
1. Upload app.py, requirements.txt, and banned_words.txt to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to app.py.
4. In App settings -> Secrets, add:
   GROQ_API_KEY = "gsk_your_actual_key"
5. Deploy.

IMPORTANT:
- Do not publish your Groq API key in GitHub or paste it into public code.
- The app uses model openai/gpt-oss-20b, matching the supplied Colab notebook.
- ChromaDB data is stored in rag_data/ on the app's filesystem. Streamlit Cloud local storage may not be permanent across app rebuilds/restarts.
