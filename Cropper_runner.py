import os
import json
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image

import vertexai
from vertexai.generative_models import GenerativeModel, Part

PROJECT_ID  = os.getenv("PROJECT_ID")
LOCATION    = os.getenv("LOCATION")
API_KEY     = os.getenv("GOOGLE_API_KEY")

vertexai.init(project=PROJECT_ID, location=LOCATION)
gemini = GenerativeModel("gemini-1.5-flash")

vila_r_model = hub.load("https://tfhub.dev/google/vila/image/1")


def vila_score(image_np):
    image_np = tf.image.resize(image_np, [224, 224]) / 255.0
    image_np = tf.expand_dims(image_np, 0)
    score = vila_r_model(image_np)
    return float(score.numpy()[0][0])

def crop_image(img, box):
    """Crop normalizado [0-1]: [x_min, y_min, x_max, y_max]."""
    w, h = img.size
    x1 = int(box[0] * w)
    y1 = int(box[1] * h)
    x2 = int(box[2] * w)
    y2 = int(box[3] * h)
    return img.crop((x1, y1, x2, y2))

def get_crops_in_gemini(img_path, previous_feedback=None):

    prompt = """
    Localize the aesthetic part of the image and provide a list of 1000 crops.
    return only in JSON format:
    {"crops":[ [x1,y1,x2,y2], [x1,y1,x2,y2], ... ]}
    All values should be normalized between 0 and 1.
    """

    if previous_feedback:
        prompt += f"\nPropose similar crop that has high score. The region should be represented: {previous_feedback}\n"

    img_part = Part.from_image(img_path)
    answer = gemini.generate_content([prompt, img_part])

    try:
        response = json.loads(answer.text)
        return response["crops"]   # lista de N crops
    except:
        raise ValueError("Deu ruim:\n" + answer.text)


def get_best_crop(img, crops):
    best_score = -999
    best_crop = None
    best_index = -1

    for idx, box in enumerate(crops):
        c_img = crop_image(img, box)
        c_np  = np.array(c_img)
        score = vila_score(c_np)

        if score > best_score:
            best_score = score
            best_crop = box
            best_index = idx

    return best_crop, best_score, best_index


def iterative_refinement(img_path, L=2): #usando 2 pra ficar igual ao paper.
    img = load_image(img_path)

    crops = get_crops_in_gemini(img_path)
    crop_box, score = get_best_crop(img, crops)

    for i in range(L):
        print(f"\n===== CICLO {i} =====")

        feedback = f"The best crop has score: {score:.3f}."

        # gerar novamente vários crops
        candidates = get_crops_in_gemini(img_path, previous_feedback=feedback)

        # escolher o novo melhor
        crop_box, score, idx = get_best_crop(img, candidates)
        print(f"Melhor crop do ciclo {i}: indice {idx}")

    # salvar crop final
    base, ext = os.path.splitext(img_path)
    output_path = f"{base}_Cropped{ext}"

    final_img = crop_image(img, crop_box)
    final_img.save(output_path)

    return crop_box, score, idx

if __name__ == "__main__":
    caminho = "D:\\Downloads\\GAIC\\GAIC\\images\\train\\213181.jpg"
    iterative_refinement(caminho, L=2)