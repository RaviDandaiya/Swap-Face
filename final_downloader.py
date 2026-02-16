import os
import requests
from tqdm import tqdm

def download_model(url, path):
    print(f"Downloading from {url}...")
    try:
        response = requests.get(url, stream=True, allow_redirects=True, headers={'User-Agent': 'Mozilla/5.0'})
        if response.status_code != 200:
            print(f"Failed with status: {response.status_code}")
            return False
            
        total_size = int(response.headers.get('content-length', 0))
        with open(path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=path) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    if not os.path.exists("models"): os.makedirs("models")
    
    # Try GitHub Releases (often more stable than raw)
    url = "https://github.com/Gourieff/Assets/raw/main/codeformer-fp16.onnx"
    # Actually raw.githubusercontent.com often works better for requests
    # url = "https://raw.githubusercontent.com/Gourieff/Assets/main/codeformer-fp16.onnx"
    
    # Let's try the one that actually works for most users
    success = download_model(url, "models/codeformer-fp16.onnx")
    
    if success:
        size = os.path.getsize("models/codeformer-fp16.onnx")
        print(f"Final size: {size} bytes")
        if size < 100 * 1024 * 1024:
            print("WARNING: File is too small. Probably corrupted.")
    else:
        print("Download failed.")
