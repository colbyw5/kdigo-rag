# Streamlit UI: an HTTP client of the LangGraph API, so it carries none of the RAG stack.
FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir "streamlit==1.65.0" "langgraph-sdk==0.4.6"
COPY streamlit_app.py ui_helpers.py ./

EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
