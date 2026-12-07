import os
import json
from PIL import Image

# Define paths
geojson_file_path = "C:/c/Ph.D/yolo/yolov11/xview-dataset/train_labels/xView_train.geojson"
images_dir = "C:/c/Ph.D/yolo/yolov11/xview-dataset/train_images/train_images"
labels_dir = "C:/c/Ph.D/yolo/yolov11/xview-dataset/train_labels/train"

# Ensure the labels directory exists
os.makedirs(labels_dir, exist_ok=True)

# Load GeoJSON data
with open(geojson_file_path, "r") as f:
    data = json.load(f)

# Function to get image dimensions
def get_image_dimensions(image_path):
    with Image.open(image_path) as img:
        return img.size  # Returns (width, height)

# Process each feature in the GeoJSON
for feature in data["features"]:
    # Extract image name
    image_name = feature["properties"]["image_id"]
    image_path = os.path.join(images_dir, image_name)

    # Skip if the image does not exist
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        continue

    # Get image dimensions
    image_width, image_height = get_image_dimensions(image_path)

    # Extract bounding box coordinates
    try:
        bounds = feature["properties"]["bounds_imcoords"]
        xmin, ymin, xmax, ymax = map(float, bounds.split(","))
    except KeyError:
        print(f"Missing 'bounds_imcoords' in feature: {feature}")
        continue

    # Normalize YOLO bounding box coordinates
    x_center = ((xmin + xmax) / 2) / image_width
    y_center = ((ymin + ymax) / 2) / image_height
    bbox_width = (xmax - xmin) / image_width
    bbox_height = (ymax - ymin) / image_height

    # Extract class ID
    try:
        class_id = feature["properties"]["type_id"]
    except KeyError:
        print(f"Missing 'type_id' in feature: {feature}")
        continue

    # Construct YOLO annotation string
    yolo_annotation = f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}\n"

    # Write to corresponding label file
    label_file_path = os.path.join(labels_dir, os.path.splitext(image_name)[0] + ".txt")
    with open(label_file_path, "a") as label_file:
        label_file.write(yolo_annotation)

print("Conversion completed successfully!")
