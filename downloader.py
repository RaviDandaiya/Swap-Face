import os
import requests
from tqdm import tqdm

def download_file(url, dest_folder, filename):
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
    
    file_path = os.path.join(dest_folder, filename)
    
    if os.path.exists(file_path):
        print(f"{filename} already exists at {file_path}")
        return file_path

    print(f"Downloading {filename} from {url}...")
    try:
        response = requests.get(url, stream=True, allow_redirects=True)
        if response.status_code != 200:
            print(f"ERROR: Received status code {response.status_code}")
            return None
            
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024 # 1 Kibibyte
        
        t = tqdm(total=total_size, unit='iB', unit_scale=True)
        with open(file_path, 'wb') as f:
            for data in response.iter_content(block_size):
                if data:
                    t.update(len(data))
                    f.write(data)
        t.close()
        
        if total_size != 0 and t.n < (total_size * 0.9): # Allow some leeway or check exactly
            print(f"ERROR: Downloaded size {t.n} doesn't match expected {total_size}")
            return None
            
        print(f"Successfully downloaded {filename}")
        return file_path
    except Exception as e:
        print(f"Download error: {e}")
        return None

if __name__ == "__main__":
    # 1. Insightface wheel for Python 3.11 Windows
    wheel_url = "https://huggingface.co/ussoewwin/Insightface_for_windows/resolve/main/insightface-0.7.3-cp311-cp311-win_amd64.whl"
    wheel_path = download_file(wheel_url, ".", "insightface-0.7.3-cp311-cp311-win_amd64.whl")
    
    # 2. Inswapper 128 ONNX model
    model_url = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
    download_file(model_url, "models", "inswapper_128.onnx")

    # 3. GFPGAN Face Restorer (ONNX)
    gfpgan_url = "https://huggingface.co/Gourieff/ReActor/resolve/main/models/GFPGANv1.4.onnx"
    download_file(gfpgan_url, "models", "GFPGANv1.4.onnx")
    
    print("Download process completed.")
