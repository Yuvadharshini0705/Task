import face_recognition
import numpy as np
import matplotlib.pyplot as plt
import cv2
from google.colab import files

# ----------- USER UPLOAD IMAGES ----------- #
print("Upload all images:")
uploaded = files.upload()

image_names = list(uploaded.keys())
images = []
embeddings = []

# ----------- EXTRACT FACE EMBEDDINGS ----------- #
for name in image_names:
    #print(f'name{name}')
    bgr = cv2.imread(name)
    if bgr is None:
        print(f"Cannot read {name}")
        continue
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    encodings = face_recognition.face_encodings(rgb)
    if len(encodings) == 0:
        print(f"No face found in {name}")
        continue

    embeddings.append(encodings[0])
    images.append(rgb)

if len(embeddings) < 2:
    raise Exception("Need at least 2 faces to compare")

# ----------- COMPUTE PAIRWISE DISTANCES ----------- #
embeddings = np.array(embeddings)
num_faces = len(embeddings)
dist_matrix = np.zeros((num_faces, num_faces))

for i in range(num_faces):
    for j in range(num_faces):
        dist_matrix[i, j] = np.linalg.norm(embeddings[i] - embeddings[j])
        print(dist_matrix[i, j])

# ----------- DETECT ODD MEN OUT ----------- #
threshold = 0.5  # distance below which faces are considered similar
odd_indices = []

for i in range(num_faces):
    # Count how many faces are similar to face i (excluding itself)
    similar_count = np.sum(dist_matrix[i] < threshold) - 1
    if similar_count == 0:
        odd_indices.append(i)

if len(odd_indices) == 0:
    print("No odd man out")
else:
    print("Odd Man Out Positions:", [i+1 for i in odd_indices])

# ----------- DISPLAY IMAGES ----------- #
plt.figure(figsize=(16, 6))
for i, img in enumerate(images):
    plt.subplot(1, len(images), i + 1)
    plt.imshow(img)
    if i in odd_indices:
        plt.title(f"ODD MAN OUT\n{i+1}", color="red")
    else:
        plt.title(f"{i+1}")
    plt.axis("off")
plt.show()
