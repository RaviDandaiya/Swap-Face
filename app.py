import os
import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import io
from PIL import Image
import gc

app = Flask(__name__)
CORS(app)

# Configuration
MODEL_PATH = "models/inswapper_128.onnx"
RESTORER_PATH = "models/GFPGANv1.4.onnx"
UPLOAD_FOLDER = "uploads"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Global variables for models (loaded only during swap)
face_analysis = None
face_swapper = None
face_restorer = None

def get_models():
    """Load models only when needed to keep memory footprint low."""
    global face_analysis, face_swapper, face_restorer
    
    if face_analysis is None:
        print("Loading Face Analysis model (Buffalo L)...")
        face_analysis = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
        face_analysis.prepare(ctx_id=-1, det_size=(640, 640))
        
    if face_swapper is None:
        print("Loading Face Swapper model...")
        face_swapper = insightface.model_zoo.get_model(MODEL_PATH, download=False, providers=['CPUExecutionProvider'])

    if face_restorer is None:
        if os.path.exists(RESTORER_PATH) and os.path.getsize(RESTORER_PATH) > 100 * 1024 * 1024:
            print("Loading Face Restorer model (GFPGAN)...")
            import onnxruntime as ort
            face_restorer = ort.InferenceSession(RESTORER_PATH, providers=['CPUExecutionProvider'])
        else:
            print("Face Restorer model not found or corrupted. Using subtle sharpen fallback.")
            face_restorer = "manual"
        
    return face_analysis, face_swapper, face_restorer

def color_transfer(source, target):
    """Transfer color characteristics from target image to source image."""
    source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype("float32")
    target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype("float32")

    (l_mean_s, l_std_s, a_mean_s, a_std_s, b_mean_s, b_std_s) = cv2.meanStdDev(source_lab)
    (l_mean_t, l_std_t, a_mean_t, a_std_t, b_mean_t, b_std_t) = cv2.meanStdDev(target_lab)

    l, a, b = cv2.split(source_lab)
    l = ((l - l_mean_s[0][0]) * (l_std_t[0][0] / (l_std_s[0][0] + 1e-5))) + l_mean_t[0][0]
    a = ((a - a_mean_s[0][0]) * (a_std_t[0][0] / (a_std_s[0][0] + 1e-5))) + a_mean_t[0][0]
    b = ((b - b_mean_s[0][0]) * (b_std_t[0][0] / (b_std_s[0][0] + 1e-5))) + b_mean_t[0][0]

    l = np.clip(l, 0, 255)
    a = np.clip(a, 0, 255)
    b = np.clip(b, 0, 255)

    transfer = cv2.merge([l, a, b])
    transfer = cv2.cvtColor(transfer.astype("uint8"), cv2.COLOR_LAB2BGR)
    return transfer

def face_restoration(img, target_img, restorer):
    """Restore face quality with GFPGAN and Extreme-4K detail preservation."""
    if restorer == "manual":
        # Extreme sharpening fallback
        gaussian = cv2.GaussianBlur(img, (0, 0), 2)
        return cv2.addWeighted(img, 1.8, gaussian, -0.8, 0)
        
    try:
        # 1. Color Match
        img_color_matched = color_transfer(img, target_img)
        
        # 2. AI Restoration (GFPGAN)
        img_size = img.shape[:2]
        img_resized = cv2.resize(img_color_matched, (512, 512), interpolation=cv2.INTER_LANCZOS4)
        img_input = img_resized.astype(np.float32) / 255.0
        img_input = np.transpose(img_input, (2, 0, 1))
        img_input = np.expand_dims(img_input, axis=0)
        
        inputs = {restorer.get_inputs()[0].name: img_input}
        outputs = restorer.run(None, inputs)
        
        res = outputs[0][0]
        res = np.clip(res, 0, 1)
        res = np.transpose(res, (1, 2, 0))
        res = (res * 255.0).astype(np.uint8)
        res = cv2.resize(res, (img_size[1], img_size[0]), interpolation=cv2.INTER_LANCZOS4)
        
        # --- EXTREME SHARPENING PASS ON RESTORED FACE ---
        gaussian_face = cv2.GaussianBlur(res, (0, 0), 0.8)
        res = cv2.addWeighted(res, 1.5, gaussian_face, -0.5, 0)
        
        # --- SEAMLESS GRADIENT MASKING (V7 - Ultra Precision) ---
        mask = np.zeros((img_size[0], img_size[1]), dtype=np.float32)
        center = (img_size[1] // 2, img_size[0] // 2)
        axes = (int(img_size[1] * 0.43), int(img_size[0] * 0.47))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        
        mask_blur = max(3, img_size[1] // 15)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=mask_blur, sigmaY=mask_blur)
        mask = np.expand_dims(mask, axis=-1)
        
        blended = (res.astype(np.float32) * mask + img.astype(np.float32) * (1 - mask)).astype(np.uint8)
        return blended
        
    except Exception as e:
        print(f"Restoration error: {e}")
        return img

def apply_global_polish(img):
    """Apply extreme-intensity photographic sharpness for 4K clarity."""
    # 1. 3-Pass Extreme Unsharp Mask
    polished = img.copy()
    
    # Pass 1: Broad Clarity
    gaussian1 = cv2.GaussianBlur(polished, (0, 0), 2.5)
    polished = cv2.addWeighted(polished, 1.6, gaussian1, -0.6, 0)
    
    # Pass 2: Skin/Micro-Detail
    gaussian2 = cv2.GaussianBlur(polished, (0, 0), 0.6)
    polished = cv2.addWeighted(polished, 1.3, gaussian2, -0.3, 0)
    
    # 3. High-Definition Contrast (Extreme CLAHE)
    lab = cv2.cvtColor(polished, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    # ClipLimit 2.0 for extreme "High Fidelity" pop
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6,6))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    polished = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    return polished

def unload_models():
    """Unload models to free system resources."""
    global face_analysis, face_swapper, face_restorer
    face_analysis = None
    face_swapper = None
    face_restorer = None
    gc.collect()
    print("Models unloaded.")

@app.route('/swap', methods=['POST'])
def swap_face():
    if 'source' not in request.files or 'target' not in request.files:
        return jsonify({"error": "Missing source or target image"}), 400
    
    source_file = request.files['source']
    target_file = request.files['target']
    
    source_img = cv2.imdecode(np.frombuffer(source_file.read(), np.uint8), cv2.IMREAD_COLOR)
    target_img = cv2.imdecode(np.frombuffer(target_file.read(), np.uint8), cv2.IMREAD_COLOR)
    
    try:
        # Load models on demand
        fa, swapper, restorer = get_models()
        
        source_faces = fa.get(source_img)
        target_faces = fa.get(target_img)
        
        if not source_faces:
            return jsonify({"error": "No face detected in Photo A"}), 400
        if not target_faces:
            return jsonify({"error": "No face detected in Photo B"}), 400
        
        source_face = sorted(source_faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)[0]
        
        res = target_img.copy()
        
        # Perform swap and restoration
        for face in target_faces:
            # Perform face swap
            res = swapper.get(res, face, source_face, paste_back=True)
            
            # Face Restoration (Focused)
            box = face.bbox.astype(int)
            pad = 20
            h, w = res.shape[:2]
            box_padded = [
                max(0, box[0] - pad),
                max(0, box[1] - pad),
                min(w, box[2] + pad),
                min(h, box[3] + pad)
            ]
            
            face_roi = res[box_padded[1]:box_padded[3], box_padded[0]:box_padded[2]]
            if face_roi.size > 0:
                # Optimized restoration with color matching
                res[box_padded[1]:box_padded[3], box_padded[0]:box_padded[2]] = face_restoration(face_roi, face_roi, restorer)
        
        # Final Natural Soft Polish
        res = apply_global_polish(res)
            
        _, buffer = cv2.imencode('.jpg', res)
        io_buf = io.BytesIO(buffer)
        
        unload_models()
        return send_file(io_buf, mimetype='image/jpeg')
        
    except Exception as e:
        unload_models()
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "message": "Face Swap API is running"}), 200

if __name__ == '__main__':
    # Initial health check / pre-download check
    print("Starting AI Face Swap Backend...")
    app.run(host='0.0.0.0', port=5000, debug=False)
