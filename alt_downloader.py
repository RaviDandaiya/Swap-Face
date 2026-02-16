import urllib.request
import os

def download(url, filename):
    print(f"Downloading {url} to {filename}...")
    try:
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        urllib.request.urlretrieve(url, filename)
        size = os.path.getsize(filename)
        print(f"Download complete. Size: {size} bytes")
        return size
    except Exception as e:
        print(f"Error: {e}")
        return 0

if __name__ == "__main__":
    if not os.path.exists("models"): os.makedirs("models")
    # GFPGAN ONNX
    url = "https://huggingface.co/Gourieff/ReActor/resolve/main/models/GFPGANv1.4.onnx?download=true"
    download(url, "models/GFPGANv1.4.onnx")
