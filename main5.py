from ultralytics import YOLO
import cv2
import os

# Load YOLO model
model = YOLO('yolov8s.pt')  # Use pre-trained YOLOv8 model

# Define paths
image_root_folder = 'Dataset/images'  # Path to images folder
label_root_folder = 'Dataset/labels'  # Root folder to save labels
annotated_image_root_folder = 'Dataset/annotated_images'  # Root folder to save annotated images
os.makedirs(label_root_folder, exist_ok=True)  # Create labels folder if not exists
os.makedirs(annotated_image_root_folder, exist_ok=True)  # Create annotated images folder if not exists

# Define class mapping (folder name to class ID)
class_mapping = {
    "2-Axel_Truck": 0,
    "3-Axel_Truck": 1,
    "13-24 Seats Coaster": 2,
    "Articulated_Truck": 3,
    "Bus": 4,
    "Car": 5
}

# Exclude the "person" class (COCO ID 0)
exclude_class_ids = [0]  # List of class IDs to exclude (e.g., "person" is usually 0)

# Helper function to find all images recursively
def find_images_in_subdirs(root_folder, extensions=('.jpg', '.jpeg', '.png')):
    image_paths = []
    for root, _, files in os.walk(root_folder):
        for file in files:
            if file.lower().endswith(extensions):
                image_paths.append(os.path.join(root, file))
    return image_paths

# Get all images
image_paths = find_images_in_subdirs(image_root_folder)
print(f"Found {len(image_paths)} images in {image_root_folder}")

# Process each image
for img_path in image_paths:
    # Extract folder name to determine class
    rel_path = os.path.relpath(img_path, image_root_folder)
    class_folder = os.path.dirname(rel_path)
    if class_folder not in class_mapping:
        print(f"Warning: Folder '{class_folder}' not found in class mapping. Skipping {img_path}.")
        continue

    # Assign class ID based on folder name
    class_id = class_mapping[class_folder]

    # Ensure the corresponding label folder exists
    label_folder = os.path.join(label_root_folder, class_folder)
    os.makedirs(label_folder, exist_ok=True)

    # Ensure the corresponding annotated image folder exists
    annotated_image_folder = os.path.join(annotated_image_root_folder, class_folder)
    os.makedirs(annotated_image_folder, exist_ok=True)

    # Get image name
    img_name = os.path.basename(img_path)
    print(f"Processing: {img_name} in class '{class_folder}' (Class ID: {class_id})")

    # Read the image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error reading image: {img_name}")
        continue

    # Run YOLO inference
    print(f"Running inference on: {img_name}")
    results = model.predict(source=img, conf=0.4)  # Adjust confidence threshold as needed

    # Filter out excluded classes (e.g., "person")
    detections = results[0].boxes
    filtered_boxes = []
    filtered_scores = []
    for box, cls, score in zip(detections.xyxy.cpu().numpy(), detections.cls.cpu().numpy(), detections.conf.cpu().numpy()):
        if int(cls) not in exclude_class_ids:  # Exclude unwanted classes
            filtered_boxes.append(box)
            filtered_scores.append(score)

    # Save labels in YOLO format
    label_txt_path = os.path.join(label_folder, f"{os.path.splitext(img_name)[0]}.txt")
    with open(label_txt_path, 'w') as f:
        for box in filtered_boxes:
            x1, y1, x2, y2 = box
            x_center = (x1 + x2) / 2
            y_center = (y1 + y2) / 2
            width = x2 - x1
            height = y2 - y1
            # Save bounding box with assigned class ID
            f.write(f"{class_id} {x_center/img.shape[1]:.6f} {y_center/img.shape[0]:.6f} {width/img.shape[1]:.6f} {height/img.shape[0]:.6f}\n")

    # Annotate and save the image
    annotated_img = img.copy()
    for box, score in zip(filtered_boxes, filtered_scores):
        x1, y1, x2, y2 = map(int, box)
        label = f"{class_folder}: {score:.2f}"
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green bounding box
        cv2.putText(annotated_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Save the annotated image in the corresponding class folder
    annotated_img_path = os.path.join(annotated_image_folder, f"{class_id}_{os.path.splitext(img_name)[0]}.jpg")
    cv2.imwrite(annotated_img_path, annotated_img)
    print(f"Saved annotated image to: {annotated_img_path}")

    print(f"Saved labels to: {label_txt_path}")

print("Processing complete.")
