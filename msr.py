"""
msr.py
------
تطبيق Multi Scale Retinex (MSR)
الفكرة: نطبق SSR على عدة مقاييس (sigma صغيرة ومتوسطة وكبيرة) ثم نجمعها
بأوزان، عشان نلتقط التفاصيل الدقيقة والتباين العام للإضاءة في نفس الوقت.
"""

import numpy as np
import cv2
from ssr import single_scale_retinex, normalize_channel


def apply_msr(img_bgr, sigmas=(15, 80, 250), weights=None):
    """
    تطبيق MSR على صورة ملونة (BGR) باستخدام فضاء الألوان LAB.

    نفس فكرة SSR: نطبق MSR على قناة الإضاءة L بس في فضاء LAB، ونخلي
    A,B (معلومات اللون) بدون تغيير، عشان نحافظ على الألوان الطبيعية.

    img_bgr : صورة ملونة (uint8) بصيغة BGR
    sigmas  : قائمة مقاييس الـ Gaussian (صغير/متوسط/كبير)
    weights : أوزان كل مقياس (افتراضيًا متساوية = 1/عدد المقاييس)
    """
    if weights is None:
        weights = [1.0 / len(sigmas)] * len(sigmas)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    msr_l = np.zeros_like(l_channel, dtype=np.float64)
    for sigma, w in zip(sigmas, weights):
        msr_l += w * single_scale_retinex(l_channel, sigma)

    l_new = normalize_channel(msr_l).astype(np.uint8)

    result_lab = cv2.merge([l_new, a_channel, b_channel])
    result_bgr = cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)
    return result_bgr