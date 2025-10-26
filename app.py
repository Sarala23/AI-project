from flask import Flask, render_template, request, jsonify, redirect, url_for
import os
import json
from PIL import Image
import torch
import torchvision.transforms as transforms
from models.cnn_model import SkinCancerCNN
import base64
import numpy as np
import csv
from io import BytesIO
import datetime
import uuid
import time

# --- File locking helpers for macOS/Linux ---
import fcntl

def lock_file(f):
    """Acquire an exclusive lock on an open file object."""
    fcntl.flock(f.fileno(), fcntl.LOCK_EX)

def unlock_file(f):
    """Release the lock on an open file object."""
    fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def read_database():
    """Safely read the database file with retries"""
    max_retries = 3
    retry_delay = 0.1  # seconds
    
    for attempt in range(max_retries):
        try:
            with open(DATABASE_PATH, 'r') as f:
                lock_file(f)
                try:
                    content = f.read()
                    if not content.strip():
                        return []
                    return json.loads(content)
                finally:
                    unlock_file(f)
        except (json.JSONDecodeError, FileNotFoundError):
            if attempt == max_retries - 1:
                return []
            time.sleep(retry_delay)
    return []

def write_database(data):
    """Safely write to the database file with retries"""
    max_retries = 3
    retry_delay = 0.1  # seconds
    
    for attempt in range(max_retries):
        try:
            with open(DATABASE_PATH, 'w') as f:
                lock_file(f)
                try:
                    json.dump(data, f)
                    return True
                finally:
                    unlock_file(f)
        except Exception as e:
            print(f"Error writing database (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                return False
            time.sleep(retry_delay)
    return False

# Initialize Flask app
app = Flask(__name__)

# Model paths
MODEL_PATH = os.path.join('models', 'best_model.pth')
CLASS_MAPPING_PATH = os.path.join('models', 'class_mapping.csv')

# Initialize list of classes (will be filled from mapping file if available)
CLASSES = ['nevus', 'melanoma', 'seborrheic keratosis', 'lentigo NOS', 
           'lichenoid keratosis', 'other', 'solar lentigo', 
           'cafe-au-lait macule', 'scar', 'atypical melanocytic proliferation', 
           'pigmented benign keratosis']

# Load class mapping if exists
def load_class_mapping():
    global CLASSES
    if os.path.exists(CLASS_MAPPING_PATH):
        try:
            with open(CLASS_MAPPING_PATH, 'r') as f:
                reader = csv.reader(f)
                next(reader)  # Skip header
                mapping = {int(row[0]): row[1] for row in reader if row[1] != 'unknown'}
                if mapping:
                    # Rebuild the CLASSES list without 'unknown'
                    CLASSES = [mapping[i] for i in sorted(mapping.keys())]
                    print(f"Loaded class mapping from file: {CLASSES}")
                    return True
        except Exception as e:
            print(f"Error loading class mapping: {str(e)}")
    return False

# Try to load class mapping
load_class_mapping()

# Database path for saving records
DATABASE_PATH = os.path.join('data', 'database.json')

# Create data directory if it doesn't exist
os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)

# Create database file if it doesn't exist or is empty
if not os.path.exists(DATABASE_PATH) or os.path.getsize(DATABASE_PATH) == 0:
    write_database([])

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        # Load the checkpoint dictionary first
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        
        # Determine number of classes in the saved model
        if 'model_state_dict' in checkpoint:
            num_classes_in_model = checkpoint['model_state_dict']['classifier.11.bias'].size(0)
        else:
            num_classes_in_model = checkpoint['classifier.11.bias'].size(0)
        
        print(f"Number of classes in the saved model: {num_classes_in_model}")
        print(f"Number of classes after filtering: {len(CLASSES)}")
        
        # Initialize model with the original number of classes from the saved model
        model = SkinCancerCNN(num_classes=num_classes_in_model, model_name="resnet50")
        
        # Extract the model_state_dict if it exists
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Fallback to direct loading if checkpoint is not in expected format
            model.load_state_dict(checkpoint)
            
        model.to(device)
        model.eval()
        print(f"Model loaded successfully with ResNet-50 backbone and {num_classes_in_model} output classes (displaying {len(CLASSES)} to user)")
        return True
    print("Model file not found")
    return False

# Transform for the input images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create uploads directory
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    # Temporarily disabled - redirect to home page
    return redirect(url_for('index'))
    # return render_template('about.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    try:
        # Process the image
        img = Image.open(file.stream).convert('RGB')  # Ensure RGB format
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # Load model if not loaded
        if model is None:
            if not load_model():
                return jsonify({'error': 'Model not found'}), 500
        
        # Make prediction
        with torch.no_grad():
            outputs = model(img_tensor)
            
            # Convert to numpy for easier debugging
            outputs_np = outputs.cpu().numpy()[0]
            print(f"Raw model outputs: {outputs_np}")
            
            # Apply softmax to get probabilities
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
            probs_np = probabilities.cpu().numpy()
            
            # Try to load the original class mapping to match with model output
            original_classes = []
            try:
                with open(CLASS_MAPPING_PATH, 'r') as f:
                    reader = csv.reader(f)
                    next(reader)  # Skip header
                    mapping = {int(row[0]): row[1] for row in reader}
                    if mapping:
                        original_classes = [mapping[i] for i in range(len(mapping))]
            except Exception as e:
                print(f"Error loading original class mapping: {e}")
                original_classes = CLASSES  # Fallback to filtered classes
            
            # Print all class probabilities for debugging
            for i, prob in enumerate(probs_np):
                if i < len(original_classes):
                    print(f"{original_classes[i]}: {prob:.4f}")
            
            # Filter out unknown class probabilities and map to our filtered CLASSES
            filtered_probs = []
            class_indices = []
            
            for i, prob in enumerate(probs_np):
                if i < len(original_classes) and original_classes[i] != 'unknown' and original_classes[i] in CLASSES:
                    class_idx = CLASSES.index(original_classes[i])
                    filtered_probs.append((class_idx, prob))
                    class_indices.append(i)
            
            # Sort by probability (highest first)
            filtered_probs.sort(key=lambda x: x[1], reverse=True)
            
            # Get the top prediction
            if filtered_probs:
                top_class_idx, top_prob = filtered_probs[0]
                prediction_class = CLASSES[top_class_idx].lower()  # Store in lowercase
                confidence_score = float(top_prob)
            else:
                # Fallback to standard method if filtering fails
                prediction_idx = int(np.argmax(probs_np))
                prediction_class = original_classes[prediction_idx].lower() if prediction_idx < len(original_classes) else "other"
                confidence_score = float(probs_np[prediction_idx])
            
            print(f"Predicted class: {prediction_class}, confidence: {confidence_score:.4f}")
            
            # Get all predictions for detailed view (excluding any 'unknown' class)
            all_predictions = [
                {
                    "class_name": CLASSES[idx].lower(),  # Store in lowercase
                    "probability": f"{float(prob)*100:.2f}"
                }
                for idx, prob in filtered_probs
            ]
            
            # Save image to uploads directory
            image_filename = f"{uuid.uuid4()}.jpg"
            image_path = os.path.join(UPLOAD_FOLDER, image_filename)
            img.save(image_path)
            
            # Record to save
            record = {
                'date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'prediction': prediction_class,  # Store in lowercase
                'confidence': float(confidence_score * 100),
                'image_filename': image_filename,
                'all_predictions': all_predictions
            }
            
            # Read existing database
            database = read_database()
            
            # Add new record
            database.append(record)
            
            # Save updated database
            if not write_database(database):
                print("Warning: Failed to save to database")
            
            return jsonify({
                'prediction': prediction_class,
                'confidence': f"{confidence_score*100:.2f}%",
                'all_predictions': all_predictions
            })
    
    except Exception as e:
        import traceback
        print(f"Error during prediction: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/history')
def history():
    # Read the database
    try:
        history_data = read_database()
        # Print debug information
        print(f"History data loaded: {len(history_data)} records")
        if history_data:
            print(f"First record keys: {history_data[0].keys()}")
            print(f"First record: {history_data[0]}")
    except Exception as e:
        print(f"Error loading history: {e}")
        history_data = []
    
    return render_template('history.html', history=history_data)

@app.route('/delete_history', methods=['POST'])
def delete_history():
    try:
        # Clear the database
        write_database([])
        
        # Get absolute path for UPLOAD_FOLDER
        abs_upload_folder = os.path.abspath(UPLOAD_FOLDER)
        print(f"Clearing files from: {abs_upload_folder}")
        
        # Delete all files in upload directory
        deleted_files = 0
        if os.path.exists(abs_upload_folder):
            for filename in os.listdir(abs_upload_folder):
                file_path = os.path.join(abs_upload_folder, filename)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                        deleted_files += 1
                except Exception as e:
                    print(f"Error deleting {file_path}: {e}")
        
        print(f"Successfully deleted {deleted_files} files and reset the database")
        return jsonify({"success": True, "message": f"Deleted {deleted_files} files and reset the database"})
    except Exception as e:
        import traceback
        print(f"Error deleting history: {e}")
        print(traceback.format_exc())
        return jsonify({"success": False, "error": str(e)}), 500

def process_and_predict(image_path):
    try:
        # Load and preprocess the image
        image = Image.open(image_path).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        image_tensor = transform(image).unsqueeze(0)
        
        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
            probs_np = probabilities.cpu().numpy()
            
            # Try to load the original class mapping to match with model output
            original_classes = []
            try:
                with open(CLASS_MAPPING_PATH, 'r') as f:
                    reader = csv.reader(f)
                    next(reader)  # Skip header
                    mapping = {int(row[0]): row[1] for row in reader}
                    if mapping:
                        original_classes = [mapping[i] for i in range(len(mapping))]
            except Exception as e:
                print(f"Error loading original class mapping: {e}")
                original_classes = CLASSES  # Fallback to filtered classes
            
            # Filter out unknown class probabilities and map to our filtered CLASSES
            filtered_probs = []
            
            for i, prob in enumerate(probs_np):
                if i < len(original_classes) and original_classes[i] != 'unknown' and original_classes[i] in CLASSES:
                    class_idx = CLASSES.index(original_classes[i])
                    filtered_probs.append((class_idx, prob))
            
            # Sort by probability (highest first)
            filtered_probs.sort(key=lambda x: x[1], reverse=True)
            
            # Get the top prediction
            if filtered_probs:
                top_class_idx, top_prob = filtered_probs[0]
                predicted_class_name = CLASSES[top_class_idx]  # Don't modify the class name
                confidence = top_prob
            else:
                # Fallback to standard method if filtering fails
                confidence, predicted_class = torch.max(probabilities, 0)
                predicted_class_name = original_classes[predicted_class.item()] if predicted_class.item() < len(original_classes) else "other"
            
            # Get all class probabilities for detailed view (excluding 'unknown')
            all_probs = {}
            for idx, prob in filtered_probs:
                class_name = CLASSES[idx]  # Don't modify the class name
                all_probs[class_name] = float(prob) * 100
                
            # Sort probabilities in descending order
            sorted_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))
            
            result = {
                'prediction': predicted_class_name,
                'confidence': float(confidence) * 100,
                'all_probabilities': sorted_probs
            }
            
            return result
    except Exception as e:
        print(f"Error in prediction: {e}")
        return {'error': str(e)}

if __name__ == '__main__':
    # Try to load the model at startup
    load_model()
    app.run(debug=True, port=5001)
 

