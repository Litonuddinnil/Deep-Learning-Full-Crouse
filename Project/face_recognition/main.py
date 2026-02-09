import numpy as np
import cv2
from insightface.app import FaceAnalysis

app = FaceAnalysis(providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0)

# Load images
img1 = cv2.imread("person.jpg")
img2 = cv2.imread("group.jpg")

face1 = app.get(img1)[0]
faces2 = app.get(img2)

for i, face in enumerate(faces2):
    sim = np.dot(face1.embedding, face.embedding) / (
        np.linalg.norm(face1.embedding) * np.linalg.norm(face.embedding)
    )

    print(f"Face {i+1} similarity:", round(sim, 3))

    if sim > 0.5:
        print("✅ MATCH FOUND")
