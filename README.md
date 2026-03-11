readme_content = """# 😊 Sentiment Analysis Service

A high-performance MLOps API that classifies text as **POSITIVE** or **NEGATIVE** using a pre-trained DistilBERT model from Hugging Face.

---

## 🚀 Features
* **FastAPI**: Asynchronous web framework for high-speed inference.
* **Transformers**: Powered by `distilbert-base-uncased-finetuned-sst-2-english`.
* **Dockerized**: Fully containerized for "plug-and-play" deployment.
* **CPU-Optimized**: Custom build using `pytorch-cpu` to keep the image size small.
* **Pre-downloaded Weights**: Model weights are baked into the Docker image for instant startup.

---

## 📦 Installation & Setup

### 1. Build the Docker Image
This will install dependencies and pre-download the 260MB model.
```bash
docker build -t sentiment-service .