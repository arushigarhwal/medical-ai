# Use Python base image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Upgrade pip (important for agno / transformers dependencies)
RUN pip install --upgrade pip

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install extra dependencies needed for your validation
RUN pip install pandas sentence-transformers python-dotenv

# Copy app code
COPY . .

# Expose Streamlit's default port
EXPOSE 8501

# Environment setup
ENV PYTHONUNBUFFERED=1 \
    STREAMLIT_RUN_ON_SAVE=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Run the Streamlit app
CMD ["streamlit", "run", "app.py"]
