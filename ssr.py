"""
ssr.py
------
تطبيق Single Scale Retinex (SSR) من الصفر
الفكرة: نفصل مكوّن الإضاءة (illumination) عن مكوّن الانعكاس (reflectance)
باستخدام العلاقة: log(R) = log(I) - log(I * G)
حيث G عبارة عن Gaussian kernel يقدّر الإضاءة المحيطة (surround).
"""

import numpy as np
import cv2


def single_scale_retinex(channel, sigma):
    """
    تطبيق SSR على قناة واحدة (صورة رمادية أو قناة لون منفردة).

    channel : مصفوفة float64 لقناة واحدة
    sigma   : حجم الـ Gaussian blur (يحدد مقياس تقدير الإضاءة)
    """
    channel = channel.astype(np.float64) + 1.0  # +1 لتفادي log(0)

    # تقدير مكوّن الإضاءة بواسطة Gaussian blur
    illumination = cv2.GaussianBlur(channel, (0, 0), sigma)

    # معادلة الـ Retinex في النطاق اللوغاريتمي
    retinex = np.log10(channel) - np.log10(illumination + 1.0)
    return retinex


def normalize_channel(channel):
    """
    تطبيع قناة واحدة من النطاق اللوغاريتمي إلى 0-255
    نستخدم percentile stretching (1% - 99%) لتفادي تأثير القيم الشاذة
    وإعطاء تباين وألوان أوضح.
    """
    c_min = np.percentile(channel, 1)
    c_max = np.percentile(channel, 99)
    channel = np.clip(channel, c_min, c_max)
    channel = (channel - c_min) / (c_max - c_min + 1e-6) * 255.0
    return channel


def apply_ssr(img_bgr, sigma=80):
    """
    تطبيق SSR على صورة ملونة (BGR) باستخدام فضاء الألوان LAB.

    نحول الصورة لـ LAB ونطبق SSR على قناة الإضاءة L بس، ونخلي A,B
    (معلومات اللون) زي ما هي بدون تغيير. هذا يحافظ على الألوان الطبيعية
    ويمنع تشوه الألوان اللي يصير لو طبقنا SSR على كل قناة B,G,R لحالها.

    img_bgr : صورة ملونة (uint8) بصيغة BGR (كما تقرأها cv2.imread)
    sigma   : مقياس الـ Gaussian (كبير = إزالة إضاءة أوسع/أنعم)
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    retinex = single_scale_retinex(l_channel, sigma)
    l_new = normalize_channel(retinex).astype(np.uint8)

    result_lab = cv2.merge([l_new, a_channel, b_channel])
    result_bgr = cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)
    return result_bgr
