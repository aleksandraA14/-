import cv2
import numpy as np


def classify_color_hsv(h, s, v):
    if v < 50:
        return "Black"
    if s < 30 and v > 220:
        return "White"
    if s < 40:
        return "Gray"
    if s < 70 and v > 200:
        return "LightGray"
    if s < 40 and v < 120:
        return "DarkGray"

    if (h <= 10 or h >= 170):
        return "Red"
    elif h <= 20:
        return "Orange"
    elif h <= 30:
        return "Yellow"
    elif h <= 35:
        if s > 150 and v > 150:
            return "Yellow"
        else:
            return "Green"
    elif h <= 75:
        return "Green"
    elif h <= 85:
        return "Cyan"
    elif h <= 125:
        return "Blue"
    elif h <= 145:
        return "Purple"
    elif h <= 165:
        return "Pink"
    else:
        return "Unknown"


def get_color_name(rgb):
    bgr = np.uint8([[(rgb[2], rgb[1], rgb[0])]])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[0][0]
    return classify_color_hsv(h, s, v)


def extract_dominant_colors(image_path, n_colors=5):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"Ошибка: не удалось загрузить '{image_path}'")
        return None, None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    max_size = 400
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img_small = cv2.resize(img_rgb, (new_w, new_h))
    else:
        img_small = img_rgb
    pixels = img_small.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixels, n_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    counts = np.bincount(labels.flatten())
    sorted_idx = np.argsort(counts)[::-1]
    sorted_centers = centers[sorted_idx]
    sorted_counts = counts[sorted_idx]
    percentages = (sorted_counts / len(pixels)) * 100
    return sorted_centers, percentages


def show_color_palette(colors, percentages):
    if colors is None:
        return
    n = len(colors)
    palette_width = 600
    block_width = palette_width // n
    palette_height = 130
    palette = np.ones((palette_height, palette_width, 3), dtype=np.uint8) * 255
    for i, (color, perc) in enumerate(zip(colors, percentages)):
        x_start = i * block_width
        x_end = (i + 1) * block_width if i < n - 1 else palette_width
        palette[:, x_start:x_end] = color[::-1]
        name = get_color_name(color)
        text = f"{name} ({perc:.1f}%)"
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(text, font, 0.5, 1)[0]
        text_x = x_start + (block_width - text_size[0]) // 2
        text_y = palette_height - 25
        cv2.rectangle(palette, (text_x - 2, text_y - text_size[1] - 2), (text_x + text_size[0] + 2, text_y + 2),
                      (0, 0, 0), -1)
        cv2.putText(palette, text, (text_x, text_y), font, 0.5, (255, 255, 255), 1)
    cv2.imshow("Доминирующие цвета", palette)


def main():
    image_path = "image123.jpg"  # укажите свой путь
    print("Анализ цветов...")
    dominant_colors, percentages = extract_dominant_colors(image_path, n_colors=5)
    if dominant_colors is None:
        return
    print("\n=== Доминирующие цвета ===")
    for i, (color, perc) in enumerate(zip(dominant_colors, percentages), 1):
        name = get_color_name(color)
        print(f"{i}. {name}  (RGB: {tuple(color)}) — {perc:.1f}%")
    img = cv2.imread(image_path)
    if img is not None:
        h, w = img.shape[:2]
        cv2.namedWindow("Оригинал", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Оригинал", min(w, 800), min(h, 600))
        cv2.imshow("Оригинал", img)
    show_color_palette(dominant_colors, percentages)
    print("\nНажмите любую клавишу...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()