from ultralytics import YOLO
import cv2

def detect_object(image_path, output_path="output.jpg", confidence_threshold=0.5):
    model = YOLO("yolov8s.pt")
    print("Yolo model detected")

    print(f"Loading image: {image_path}")
    image = cv2.imread(image_path)  
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    results = model(image, conf=confidence_threshold, verbose=False)
    
    annotated = results[0].plot()
    detections = results[0].boxes  
    print(f"\n{'='*50}")
    print(f"Found {len(detections)} objects:")
    print(f"{'='*50}")

    class_count = {}
    for det in detections:
        class_id = int(det.cls[0])
        class_name = model.names[class_id]
        confidence = float(det.conf[0])  
        class_count[class_name] = class_count.get(class_name, 0) + 1  
        print(f"  • {class_name}: {confidence:.2%} confidence")
    
    print(f"\n{'='*50}")
    print("Summary:")
    for obj, count in sorted(class_count.items()):
        print(f"  {obj}: {count}")
    print(f"{'='*50}\n")

    cv2.imwrite(output_path, annotated)
    print(f"✓ Saved annotated image to: {output_path}")
    return results

if __name__ == "__main__":
    IMAGE_PATH = "cat.jpg"
    OUTPUT_PATH = "detected_objects.jpg"

    try:
        detect_object(IMAGE_PATH, OUTPUT_PATH, confidence_threshold=0.5)
    except Exception as e:
        print(f"Error: {e}")