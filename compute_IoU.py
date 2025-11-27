import os
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from Cropper_runner import iterative_refinement

def calcular_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-8)
    return iou

def gerar_grafico_IoU_VS_L_Cycles(img_path, crop_referencia):
    Ls = [0, 2, 4, 6, 8, 10, 12]
    resultados_iou = []

    for L in Ls:
        crop_box = iterative_refinement(img_path, L=L)
        iou = calcular_iou(crop_box, crop_referencia)
        resultados_iou.append(iou)

    # Create the connected scatter plot
    plt.figure(figsize=(10, 6))
    plt.plot(Ls, resultados_iou, marker='o', linestyle='-')

    # Set labels and title
    plt.xlabel('#Iter')
    plt.ylabel('IoU')
    plt.title('')

    # Set Y-axis limits
    plt.ylim(0.70, 0.75)

    # Add grid for better readability
    plt.grid(True)

    # Display the plot
    plt.show()

if __name__ == "__main__":
    img_path = "D:\\Downloads\\GAIC\\GAIC\\images\\train\\213181.jpg"
    reference_crop = "D:\\Downloads\\GAIC\\GAIC\\images\\reference_crop\\213181_ref.jpg"
    gerar_grafico_IoU_VS_L_Cycles(img_path, reference_crop)
