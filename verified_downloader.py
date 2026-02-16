import os
import requests
from tqdm import tqdm

def download_file(url, filename, expected_min_size_mb):
    if os.path.exists(filename):
        size_mb = os.path.getsize(filename) / (1024 * 1024)
        if size_mb > expected_min_size_mb:
            print(f"{filename} already exists and looks valid ({size_mb:.2f} MB)")
            return True
        else:
            print(f"{filename} is too small ({size_mb:.2f} MB), re-downloading...")
            os.remove(filename)

    print(f"Downloading {filename} from {url}...")
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        response = requests.get(url, stream=True, allow_redirects=True, headers=headers)
        if response.status_code != 200:
            print(f"Failed with status code {response.status_code}")
            return False
            
        total_size = int(response.headers.get('content-length', 0))
        with open(filename, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=filename) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        
        final_size_mb = os.path.getsize(filename) / (1024 * 1024)
        if final_size_mb < expected_min_size_mb:
            print(f"ERROR: Downloaded file is too small ({final_size_mb:.2f} MB)")
            return False
            
        print(f"Successfully downloaded {filename} ({final_size_mb:.2f} MB)")
        return True
    except Exception as e:
        print(f"Error downloading: {e}")
        return False

if __name__ == "__main__":
    if not os.path.exists("models"): os.makedirs("models")
    
    # Try GFPGANv1.4 from a verified stable link
    url = "https://huggingface.co/Neus/GFPGANv1.4/resolve/main/GFPGANv1.4.onnx"
    download_file(url, "models/GFPGANv1.4.onnx", 300)
