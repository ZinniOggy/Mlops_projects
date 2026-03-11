from transformers import pipeline

def pre_download():
    print("Pre-downloading the sentiment model weights...")
    # This triggers the download and caches it in the default directory
    pipeline("sentiment-analysis")
    print("Download complete!")

if __name__ == "__main__":
    pre_download()