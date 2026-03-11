# 1. Use a lightweight Python base
FROM python:3.9-slim

# 2. Set the working directory
WORKDIR /app

# 3. Copy requirements and install
COPY requirements.txt .
RUN pip install -r requirements.txt

# 4. Copy your code and the trained model
COPY . .

# 5. Start the FastAPI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]