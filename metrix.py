"""
metrics.py
----------
حساب المقاييس اللي نعرضها في جدول النتائج:
  - Brightness : متوسط قناة L* (من LAB، مقياس 0-100)
  - Contrast   : RMS contrast = الانحراف المعياري لشدة الرمادي
  - Entropy    : كمية المعلومات بالبت (من هستوجرام الرمادي)
وكل قيمة تُقارن بالصورة الأصلية كنسبة مئوية.
"""

import cv2
import numpy as np


def entropy_bits(gray):
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def compute_metrics(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    l_star = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float64) * 100 / 255

    return {
        "brightness": float(l_star.mean()),
        "contrast": float(gray.astype(np.float64).std()),
        "entropy": entropy_bits(gray),
    }


def relative_change(value, base):
    return (value - base) / base * 100


def print_table(results):
    """results: dict اسم الطريقة -> dict المقاييس. الأصلية لازم تكون 'Original'."""
    base = results["Original"]
    print(f"{'Method':10s} {'Brightness (L*)':22s} {'Contrast (RMS)':22s} {'Entropy (bits)':22s}")
    for name, m in results.items():
        if name == "Original":
            cells = [f"{m['brightness']:.1f}", f"{m['contrast']:.1f}", f"{m['entropy']:.2f}"]
        else:
            cells = [
                f"{m['brightness']:.1f} ({relative_change(m['brightness'], base['brightness']):+.0f}%)",
                f"{m['contrast']:.1f} ({relative_change(m['contrast'], base['contrast']):+.0f}%)",
                f"{m['entropy']:.2f} ({relative_change(m['entropy'], base['entropy']):+.0f}%)",
            ]
        print(f"{name:10s} {cells[0]:22s} {cells[1]:22s} {cells[2]:22s}")
