"""
main.py
-------
السكربت الرئيسي: يحمّل الصورة، يطبق SSR و MSR و HE، يحفظ النتائج،
ويعرض مقارنة بصرية بين الأربع صور (الأصلية + الثلاث طرق).
"""

import cv2
import matplotlib.pyplot as plt

from ssr import apply_ssr
from msr import apply_msr
from he import apply_he
from metrix import compute_metrics, print_table


def main():
    image_path = "plant.jpg"  # غيّر الاسم إذا صورتك باسم مختلف

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"ما قدرت ألقى الصورة: {image_path}")

    print("جاري تطبيق SSR ...")
    ssr_result = apply_ssr(img_bgr, sigma=80)

    print("جاري تطبيق MSR ...")
    msr_result = apply_msr(img_bgr, sigmas=(15, 80, 250))

    print("جاري تطبيق HE ...")
    he_result = apply_he(img_bgr)

    # حفظ النتائج كصور منفصلة
    cv2.imwrite("output_ssr.jpg", ssr_result)
    cv2.imwrite("output_msr.jpg", msr_result)
    cv2.imwrite("output_he.jpg", he_result)

    # تجهيز المقارنة البصرية (RGB عشان matplotlib)
    titles = ["Original", "SSR", "MSR", "HE"]
    images = [img_bgr, ssr_result, msr_result, he_result]
    images_rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, title, image in zip(axes, titles, images_rgb):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("comparison.png", dpi=150)
    plt.show()

    # هستوجرام HE بس (قبل/بعد) - نفس عرض المحاضرة بالضبط (Before/After)
    gray_orig = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_he = cv2.cvtColor(he_result, cv2.COLOR_BGR2GRAY)

    hist_orig = cv2.calcHist([gray_orig], [0], None, [256], [0, 256])
    hist_he = cv2.calcHist([gray_he], [0], None, [256], [0, 256])

    fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4))

    axes2[0].plot(hist_orig)
    axes2[0].set_title("Before (Original)")
    axes2[0].set_xlim([0, 256])

    axes2[1].plot(hist_he)
    axes2[1].set_title("After (HE)")
    axes2[1].set_xlim([0, 256])

    plt.tight_layout()
    plt.savefig("histogram_he.png", dpi=150)
    plt.show()

    # جدول المقاييس (نفس الأرقام اللي في الشريحة)
    # نحسب المقاييس من الملفات المحفوظة (نفس الصور اللي يفتحها المستخدم)
    results = {
        "Original": compute_metrics(cv2.imread(image_path)),
        "SSR": compute_metrics(cv2.imread("output_ssr.jpg")),
        "MSR": compute_metrics(cv2.imread("output_msr.jpg")),
        "HE": compute_metrics(cv2.imread("output_he.jpg")),
    }
    print_table(results)

    print("DONE: output_ssr.jpg, output_msr.jpg, output_he.jpg, comparison.png, histogram_he.png")


if __name__ == "__main__":
    main()