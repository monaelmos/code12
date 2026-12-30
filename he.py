"""
he.py
-----
تطبيق Histogram Equalization (HE) من الصفر، كـ baseline نقارن بيه SSR/MSR.
نطبقه على قناة الإضاءة Y فقط (بعد تحويل الصورة لـ YCrCb) عشان ما نشوّه
الألوان الأصلية - لو طبقناه على R,G,B كل وحدة لحالها تطلع الألوان غريبة.
"""

import numpy as np
import cv2


def equalize_channel(channel):
    """
    تطبيق معادلة الـ Histogram Equalization يدويًا على قناة رمادية واحدة
    (uint8, قيم 0-255).
    """
    channel = channel.astype(np.uint8)

    # حساب الهستوجرام والدالة التراكمية (CDF)
    hist, _ = np.histogram(channel.flatten(), bins=256, range=(0, 256))
    cdf = hist.cumsum()

    # تطبيع الـ CDF لمدى 0-255 (نفس المعادلة بالضبط من محاضرة Histogram Processing)
    cdf_normalized = (cdf - cdf.min()) * 255.0 / (cdf.max() - cdf.min())
    cdf_normalized = np.clip(cdf_normalized, 0, 255).astype(np.uint8)

    # تعويض كل قيمة بكسل بقيمتها الجديدة من الجدول
    equalized = cdf_normalized[channel]
    return equalized


def apply_he(img_bgr):
    """
    تطبيق HE على صورة ملونة (BGR) بدون تشويه الألوان.
    """
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    y_eq = equalize_channel(y)

    result = cv2.merge([y_eq, cr, cb])
    result = cv2.cvtColor(result, cv2.COLOR_YCrCb2BGR)
    return result
