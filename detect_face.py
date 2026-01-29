import cv2

# Load the pre-trained Haar Cascade classifier for frontal face detection
# This is a key file included with the OpenCV installation
face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open the default camera (index 0)
# NOTE: Your Mac may ask for camera permission the first time you run this.
video_capture = cv2.VideoCapture(0)

print("Starting video capture. Press 'q' to exit.")

while True:
    # Read the current frame from the video stream
    ret, frame = video_capture.read()
    
    # If the frame was not read successfully, break the loop
    if not ret:
        break

    # Convert the frame to grayscale for faster and more efficient detection
    gray_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale image
    faces = face_classifier.detectMultiScale(
        gray_image, 
        scaleFactor=1.1, # Reduces image size to detect faces of different sizes
        minNeighbors=5,  # Specifies how many nearby detections are needed to confirm a face
        minSize=(40, 40) # Minimum face size to consider (in pixels)
    )

    # Draw a green rectangle around each detected face
    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame, 
            (x, y), 
            (x + w, y + h), 
            (0, 255, 0), # BGR color for the rectangle (Green)
            4 # Thickness of the line
        )

    # Display the resulting frame in a window
    cv2.imshow("Real-Time Face Detection", frame)

    # Break the loop if the 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release the camera and close all windows when done
video_capture.release()
cv2.destroyAllWindows()
