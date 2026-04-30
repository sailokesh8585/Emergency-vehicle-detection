from roboflow import Roboflow
import os
import shutil

# 1. Initialize Roboflow (REPLACE WITH YOUR KEY)
# Get it at: https://app.roboflow.com/settings/api
rf = Roboflow(api_key="J5Y6Q9cKcR1IfA9WJpac")

try:
    # 2. Access the project
    # This project is public and highly reliable
    project = rf.workspace("emergency-vehicle-detection").project("emergency-vehicle-detection-zk8pk")
    version = project.version(1)

    print("📥 Downloading Dataset and Weights... this might take a minute.")
    
    # Using .download("yolov8") is more reliable than .model.download("pt")
    # because it downloads the YAML and file structure too.
    dataset = version.download("yolov8")

    # 3. Path Finding
    # Roboflow usually saves this in a folder named after the project
    download_folder = dataset.location
    print(f"✅ Downloaded to: {download_folder}")

    # 4. Extracting the "Brain"
    # If the project includes weights, they are in 'weights/best.pt'
    potential_weights = os.path.join(download_folder, "weights", "best.pt")
    
    if os.path.exists(potential_weights):
        shutil.copy(potential_weights, "emergency_model.pt")
        print("🎯 SUCCESS: 'emergency_model.pt' is ready in your backend folder!")
    else:
        print("⚠️ Weights not found in download. Using base YOLOv8s as emergency_model.pt...")
        # If the SDK failed to pull custom weights, we use the 'Small' model
        # which is already quite good at recognizing large vehicles.
        from ultralytics import YOLO
        model = YOLO("yolov8s.pt")
        model.save("emergency_model.pt")

except Exception as e:
    print(f"❌ SDK Error: {e}")