import cv2
from deepface import DeepFace

# Load the Haar Cascade for basic face detection (needed to crop the face)
face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open the default camera
video_capture = cv2.VideoCapture(0)

print("Starting emotion recognition. Press 'q' to exit.")

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # Convert to grayscale
    gray_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1. Detect Face Location
    faces = face_classifier.detectMultiScale(
        gray_image, 
        scaleFactor=1.1, 
        minNeighbors=5,  
        minSize=(40, 40)
    )

    # 2. Process each detected face
    for (x, y, w, h) in faces:
        # Draw a bounding box around the face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2) # Blue box

        # Crop the face from the frame
        face_crop = frame[y:y + h, x:x + w]
        
        try:
            # 3. Analyze the cropped face for emotion
            analysis = DeepFace.analyze(
                face_crop, 
                actions=['emotion'], 
                enforce_detection=False # We already did detection
            )
            
            # Get the dominant emotion
            emotion = analysis[0]['dominant_emotion']
            
            # 4. Display the Emotion
            cv2.putText(
                frame, 
                emotion, 
                (x, y - 10), # Position the text
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.9, 
                (255, 0, 0), # Blue color
                2 
            )
            print(f"Detected Emotion: {emotion}")
            
        except Exception:
            # Ignore errors if face analysis fails (e.g., poor lighting)
            pass


    cv2.imshow("Real-Time Facial Expression Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
video_capture.release()
cv2.destroyAllWindows()
