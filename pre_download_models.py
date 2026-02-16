from insightface.app import FaceAnalysis
import os

def pre_download():
    print("Checking/Downloading Face Analysis models (Buffalo L)...")
    try:
        # This will trigger the download of buffalo_l models if not present
        app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
        app.prepare(ctx_id=-1)
        print("Buffalo L models are ready.")
    except Exception as e:
        print(f"Error during pre-download: {str(e)}")

if __name__ == "__main__":
    pre_download()
