import os
import sys

import cv2
import numpy as np
import psutil
from numpy.typing import NDArray
from PyQt6.QtGui import QImage


def to_uint16(arr):
    """
    Converts image data array to a 16 bit unsigned integer array.

    .. warning:: Data loss may occur as data points outside of 16 bit (0-65535) are
       clipped.

    StackReg generally output float arrays. This utility function can be used to convert
    such an output array to 16 bit data by clipping to 16 bit (to remove values < 0 and
    greater 16 bit) and rounding the floats.

    :type arr: array_like (Ni..., M, Nk...)
    :param arr: Source array (usually float)

    :rtype:  ndarray(Ni..., Nj..., Nk...)
    :return: Input array clipped & rounded to unsigned 16 bit integer
    """
    return to_int_dtype(arr, np.uint16)


def to_int_dtype(arr: np.ndarray, dtype: type):
    """
    Converts image data array to an integer array of the given dtype.

    .. warning:: Data loss may occur as data points outside of the datatypes min/max are
       clipped.

    StackReg generally output float arrays. This utility function can be used to convert
    such an output array to integer data by clipping to the bounds of the integer dtype
    and rounding the floats.

    :type arr: array_like (Ni..., M, Nk...)
    :param arr: Source array (usually float)

    :type dtype: type
    :param dtype: Integer datatype (e.g. np.uint16)

    :rtype:  ndarray(Ni..., Nj..., Nk...)
    :return: Input array clipped & rounded to integer dtype
    """
    assert isinstance(arr, np.ndarray), "Input must be a numpy array"

    if not np.issubdtype(dtype, np.integer):
        return arr

    ii = np.iinfo(dtype)

    return np.round(arr.clip(min=ii.min, max=ii.max)).astype(dtype)


def is_dark_mode():
    if sys.platform == "win32":
        import winreg

        try:
            registry = winreg.ConnectRegistry(None, winreg.HKEY_CURRENT_USER)
            key = winreg.OpenKey(
                registry,
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            )
            value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            return value == 0  # 0 = dark mode, 1 = light mode
        except Exception:
            return False  # fallback to light mode if any error occurs
    else:
        return False


def resource_path(relative_path):
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)


_SHADING_GRAY_LUT = np.arange(256, dtype=np.uint8).reshape(1, 256)
_SHADING_L_LUT = cv2.cvtColor(
    cv2.cvtColor(_SHADING_GRAY_LUT, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2LAB
)[0, :, 0].copy()
_SHADING_INV_U8_LUT = cv2.cvtColor(
    cv2.cvtColor(
        np.stack(
            [
                np.arange(256, dtype=np.uint8),
                np.full(256, 128, dtype=np.uint8),
                np.full(256, 128, dtype=np.uint8),
            ],
            axis=1,
        ).reshape(1, 256, 3),
        cv2.COLOR_LAB2BGR,
    ),
    cv2.COLOR_BGR2GRAY,
)[0].copy()


def shading_correction(bright_layer_array):
    input_array = np.asarray(bright_layer_array)
    if input_array.size == 0:
        return np.zeros(input_array.shape[:2], dtype=np.uint16)

    if input_array.dtype == np.uint16:
        u8 = (input_array // np.uint16(255)).astype(np.uint8)
    else:
        u8 = (input_array / 255.0).astype(np.uint8)
    l_channel = cv2.LUT(u8, _SHADING_L_LUT)
    del u8

    min_val, max_val, _, _ = cv2.minMaxLoc(l_channel)
    if max_val > min_val:
        scale_lut = (
            255.0
            * (np.arange(256, dtype=np.float64) - float(min_val))
            / float(max_val - min_val)
        ).astype(np.uint8)
        l_channel_scaled = cv2.LUT(l_channel, scale_lut)
    else:
        l_channel_scaled = np.zeros_like(l_channel, dtype=np.uint8)

    del l_channel
    pixel_size = 7
    tile_size_n = max(1, int(input_array.shape[0] / pixel_size))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(tile_size_n, tile_size_n))
    l_channel_clahe = clahe.apply(l_channel_scaled)
    del l_channel_scaled

    gray_u8 = cv2.LUT(l_channel_clahe, _SHADING_INV_U8_LUT)
    del l_channel_clahe
    out = gray_u8.astype(np.uint16)
    del gray_u8
    np.multiply(out, np.uint16(256), out=out)
    return out


def get_memory_usage_mb():
    process = psutil.Process(os.getpid())
    mem_bytes = process.memory_info().rss  # Resident Set Size
    return mem_bytes / (1024 * 1024)  # MB


import itertools
import math


def get_std_dev(numbers):
    """Calculates the standard deviation of a list of numbers."""
    if not numbers:
        return 0
    mean = sum(numbers) / len(numbers)
    variance = sum([(x - mean) ** 2 for x in numbers]) / len(numbers)
    return math.sqrt(variance)


def find_min_std_partition(numbers):
    """
    Finds the binary grouping of numbers that minimizes the weighted
    standard deviation using a brute-force approach.
    """
    n = len(numbers)

    min_total_std = float("inf")
    best_groups = ([], [])

    # Iterate through all possible sizes for the first group (from 1 to n-1)
    for k in range(1, n // 2 + 1):
        # Generate all unique combinations of size k for the first group
        for group1_tuple in itertools.combinations(numbers, k):
            group1 = list(group1_tuple)

            # The second group contains all numbers not in the first group
            group2 = [num for num in numbers if num not in group1]

            # Special handling for duplicate numbers
            if len(group1) + len(group2) != n:
                original_copy = list(numbers)
                group2 = []
                for num in original_copy:
                    if num in group1:
                        group1.remove(num)
                    else:
                        group2.append(num)
                group1 = list(group1_tuple)

            # Calculate standard deviations for each group
            std1 = get_std_dev(group1)
            std2 = get_std_dev(group2)

            # Calculate the weighted total standard deviation
            total_std = (len(group1) * std1 + len(group2) * std2) / n

            # Check if this partition is better than the current best
            if total_std < min_total_std:
                min_total_std = total_std
                best_groups = [group1, group2]

    return best_groups, min_total_std


def calculate_ncc(img1, img2):
    """
    Calculate NCC (Normalized Cross-Correlation) between two images.

    Args:
        img1: First image (reference/target)
        img2: Second image (aligned)

    Returns:
        NCC value between -1 and 1 (1 = perfect correlation)
    """
    try:
        # Ensure images have the same shape
        if img1.shape != img2.shape:
            min_h = min(img1.shape[0], img2.shape[0])
            min_w = min(img1.shape[1], img2.shape[1])
            img1 = img1[:min_h, :min_w]
            img2 = img2[:min_h, :min_w]

        # Convert to float to avoid overflow
        img1_float = img1.astype(np.float64)
        img2_float = img2.astype(np.float64)

        # Flatten images
        img1_flat = img1_float.flatten()
        img2_flat = img2_float.flatten()

        # Calculate means
        mean1 = np.mean(img1_flat)
        mean2 = np.mean(img2_flat)

        # Center the data
        img1_centered = img1_flat - mean1
        img2_centered = img2_flat - mean2

        # Calculate NCC
        numerator = np.sum(img1_centered * img2_centered)
        denominator = np.sqrt(np.sum(img1_centered**2) * np.sum(img2_centered**2))

        if denominator == 0:
            return 0.0  # No correlation if one image is constant

        ncc = numerator / denominator
        return ncc

    except Exception as e:
        print(f"Error calculating NCC: {str(e)}")
        return None


def to_uint8(image):
    """Convert image to uint8 with proper scaling"""
    # Check if image is already uint8
    if image.dtype == np.uint8:
        return image

    if image.size == 0:
        return image.astype(np.uint8)

    # Convert to float and scale to 0-255
    img_float = image.astype(np.float32)
    if img_float.max() > img_float.min():  # Check to avoid division by zero
        img_norm = (img_float - img_float.min()) * (
            255.0 / (img_float.max() - img_float.min())
        )
        return img_norm.astype(np.uint8)
    else:
        print("Warning: Image has no variation, returning zeros")
        return np.zeros_like(image, dtype=np.uint8)


def adjust_contrast(
    img: NDArray[np.float32] | NDArray[np.float64], min_percentile=2, max_percentile=98
):
    """Adjust image contrast using percentile-based clipping for float images"""
    # Calculate percentiles
    minval = np.percentile(img, min_percentile)
    maxval = np.percentile(img, max_percentile)

    # Avoid division by zero
    if maxval - minval < 1e-12:
        return np.zeros_like(img)

    # Clip and rescale to [0.0, 1.0]
    img_adjusted = np.clip(img, minval, maxval)
    img_adjusted = (img_adjusted - minval) / (maxval - minval)

    return img_adjusted  # stays float64, values in [0.0, 1.0]


def numpy_to_qimage(array: np.ndarray) -> QImage:
    if not array.data.contiguous:
        array = np.ascontiguousarray(array)

    qimage = None
    if len(array.shape) == 2:
        height, width = array.shape
        format = (
            QImage.Format.Format_Grayscale16
            if array.dtype == np.uint16
            else QImage.Format.Format_Grayscale8
        )
        bytes_per_pixel = 2 if array.dtype == np.uint16 else 1
        bytes_per_line = width * bytes_per_pixel
        qimage = QImage(array.data, width, height, bytes_per_line, format)
    elif len(array.shape) == 3:
        height, width, channels = array.shape
        if channels == 3:
            qimage = QImage(
                array.data, width, height, width * channels, QImage.Format.Format_RGB888
            )
        elif channels == 4:
            qimage = QImage(
                array.data,
                width,
                height,
                width * channels,
                QImage.Format.Format_RGBA8888,
            )
    else:
        raise ValueError(f"Unsupported array shape: {array.shape}")
    if qimage is None:
        raise ValueError("Failed to create QImage from numpy array")
    qimage.ndarray = array
    return qimage
