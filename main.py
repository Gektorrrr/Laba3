"""
Лабораторна робота №3-4: 47 plot-візуалізацій для сегментів 8x8.

Що робить скрипт:
1) бере основне зображення edited-image.jpg;
2) переводить у grayscale;
3) ділить на блоки 8x8;
4) автоматично вибирає 3 сегменти за ентропією Шеннона:
   - фоновий: мінімальна ентропія;
   - текстурний: ентропія біля медіани;
   - насичений: максимальна ентропія;
5) виконує кодування Хаффмана до ДКП;
6) виконує ДКП, квантування, Хаффман, відновлення;
7) будує Plot 1 - Plot 47 згідно з вимогами;
8) Plot 38 порівнює розміри сегментів: без ДКП, q=50, q=150.

Перед запуском:
    pip install opencv-python numpy matplotlib

Файл зображення має бути поруч зі скриптом або вкажи правильний шлях у IMAGE_PATH.
"""

import os
import cv2
import heapq
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from dataclasses import dataclass


# =========================================================
# НАЛАШТУВАННЯ
# =========================================================
IMAGE_PATH = "image.jpg"
BLOCK_SIZE = 8

# q у цій роботі використовується як множник сили квантування.
# q=2   -> слабке квантування, якість краща;
# q=50  -> середнє квантування;
# q=150 -> сильне квантування, втрат більше.
Q_BASE = 2
Q_COMPARE_1 = 50
Q_COMPARE_2 = 150

SHOW_PLOTS = True
SAVE_PLOTS = True
OUTPUT_DIR = "lab3_47_plots_output"

# Щоб таблиці не були надто дрібні/зламані.
TABLE_FONT_SIZE = 8
CODE_TABLE_FONT_SIZE = 5


# =========================================================
# СТАНДАРТНА JPEG-МАТРИЦЯ КВАНТУВАННЯ ДЛЯ ЯСКРАВОСТІ
# =========================================================
JPEG_Q50 = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68,109,103, 77],
    [24, 35, 55, 64, 81,104,113, 92],
    [49, 64, 78, 87,103,121,120,101],
    [72, 92, 95, 98,112,100,103, 99]
], dtype=np.float32)


# =========================================================
# СТРУКТУРИ ДАНИХ
# =========================================================
@dataclass
class HuffmanResult:
    codes: dict
    freq: dict
    bits: int
    bytes_size: float
    avg_len: float
    encoded_matrix: np.ndarray


@dataclass
class TransformResult:
    dct_coeff: np.ndarray
    dct_int: np.ndarray
    q_matrix: np.ndarray
    quantized: np.ndarray
    dequantized: np.ndarray
    reconstructed: np.ndarray
    huffman: HuffmanResult
    mse: float
    psnr: float
    entropy_dct: float
    entropy_quantized: float


# =========================================================
# БАЗОВІ ФУНКЦІЇ
# =========================================================
def ensure_output_dir():
    if SAVE_PLOTS:
        os.makedirs(OUTPUT_DIR, exist_ok=True)


def finish_plot(fig, plot_number, title_slug):
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    if SAVE_PLOTS:
        filename = f"plot_{plot_number:02d}_{title_slug}.png"
        fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=180, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


def read_gray_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Не знайдено зображення: {path}")
    return img


def crop_to_block_size(img, block_size=8):
    h, w = img.shape
    h2 = (h // block_size) * block_size
    w2 = (w // block_size) * block_size
    return img[:h2, :w2]


def split_into_blocks(img, block_size=8):
    img = crop_to_block_size(img, block_size)
    h, w = img.shape
    blocks = img.reshape(h // block_size, block_size, w // block_size, block_size).swapaxes(1, 2)
    return blocks, img


def shannon_entropy_values(values):
    arr = np.asarray(values).flatten()
    if arr.size == 0:
        return 0.0
    cnt = Counter(arr.tolist())
    total = arr.size
    p = np.array(list(cnt.values()), dtype=np.float64) / total
    return float(-np.sum(p * np.log2(p)))


def shannon_entropy_image_uint8(img):
    hist = np.bincount(img.flatten(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def mse_value(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr_value(a, b):
    m = mse_value(a, b)
    if m == 0:
        return float("inf")
    return float(10 * np.log10((255.0 ** 2) / m))


def normalize_for_display(mat):
    arr = mat.astype(np.float64)
    mn, mx = arr.min(), arr.max()
    if mx == mn:
        return np.zeros_like(arr, dtype=np.uint8)
    return np.round((arr - mn) / (mx - mn) * 255).astype(np.uint8)


def matrix_to_table_data(mat, decimals=None):
    data = []
    for row in mat:
        out_row = []
        for v in row:
            if decimals is None:
                out_row.append(str(v))
            else:
                out_row.append(f"{float(v):.{decimals}f}")
        data.append(out_row)
    return data


def add_matrix_table(ax, mat, title, decimals=None, font_size=TABLE_FONT_SIZE):
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    table_data = matrix_to_table_data(mat, decimals=decimals)
    table = ax.table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, 1.25)


def add_code_matrix_table(ax, encoded_mat, title):
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    table_data = matrix_to_table_data(encoded_mat)
    table = ax.table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(CODE_TABLE_FONT_SIZE)
    table.scale(1.0, 1.25)


def format_bar_value(value):
    if np.isinf(value):
        return "inf"
    if abs(value) >= 100:
        return f"{value:.2f}"
    if abs(value) >= 10:
        return f"{value:.3f}"
    return f"{value:.4f}"


def annotate_bars(ax, bars=None, values=None, fontsize=9, rotation=0):
    """Підписує точні значення над стовпчиками. Не використовується для гістограм інтенсивності."""
    if bars is None:
        bars = ax.patches
    if values is None:
        values = [bar.get_height() for bar in bars]

    finite_vals = [float(v) for v in values if np.isfinite(v)]
    max_val = max(finite_vals) if finite_vals else 1.0
    offset = max(max_val * 0.015, 0.03)

    for bar, value in zip(bars, values):
        height = 0.0 if np.isinf(value) else float(value)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset,
            format_bar_value(float(value)),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            rotation=rotation
        )

    upper = max_val + offset * 6
    current_bottom, current_top = ax.get_ylim()
    if current_top < upper:
        ax.set_ylim(current_bottom, upper)


def add_metric_bar(ax, labels, values, title, ylabel):
    bars = ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    annotate_bars(ax, bars, values)


def intensity_hist(ax, data, title):
    ax.hist(np.asarray(data).flatten(), bins=256, range=(0, 255))
    ax.set_xlim(0, 255)
    ax.set_xticks(np.arange(0, 256, 25))
    ax.set_title(title)
    ax.set_xlabel("Інтенсивність")
    ax.set_ylabel("Частота")
    ax.grid(alpha=0.25)


# =========================================================
# ХАФФМАН
# =========================================================
class HuffmanNode:
    def __init__(self, symbol=None, freq=0, left=None, right=None):
        self.symbol = symbol
        self.freq = freq
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.freq < other.freq


def build_huffman_codes(data):
    values = list(data)
    freq = Counter(values)
    if not freq:
        return {}, {}

    if len(freq) == 1:
        symbol = next(iter(freq.keys()))
        return {symbol: "0"}, dict(freq)

    heap = []
    for symbol, fr in freq.items():
        heapq.heappush(heap, HuffmanNode(symbol=symbol, freq=fr))

    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        merged = HuffmanNode(freq=left.freq + right.freq, left=left, right=right)
        heapq.heappush(heap, merged)

    root = heap[0]
    codes = {}

    def walk(node, code=""):
        if node.symbol is not None:
            codes[node.symbol] = code or "0"
            return
        walk(node.left, code + "0")
        walk(node.right, code + "1")

    walk(root)
    return codes, dict(freq)


def huffman_encode_matrix(mat):
    flat = mat.flatten().tolist()
    codes, freq = build_huffman_codes(flat)
    encoded = np.array([codes[v] for v in flat], dtype=object).reshape(mat.shape)
    bits = int(sum(freq[s] * len(codes[s]) for s in freq))
    avg_len = bits / len(flat) if flat else 0.0
    return HuffmanResult(
        codes=codes,
        freq=freq,
        bits=bits,
        bytes_size=bits / 8.0,
        avg_len=float(avg_len),
        encoded_matrix=encoded,
    )


# =========================================================
# DCT + КВАНТУВАННЯ
# =========================================================
def make_quant_matrix(q):
    # q тут не JPEG quality factor, а сила квантування.
    # q=50 дає стандартну JPEG_Q50, q=150 робить квантування у 3 рази сильнішим,
    # q=2 робить дуже слабке квантування.
    scale = q / 50.0
    mat = np.maximum(1, np.round(JPEG_Q50 * scale)).astype(np.int32)
    return mat


def dct2(block):
    return cv2.dct(block.astype(np.float32) - 128.0)


def idct2(coeff):
    restored = cv2.idct(coeff.astype(np.float32)) + 128.0
    return np.clip(np.round(restored), 0, 255).astype(np.uint8)


def process_segment_dct_quant(block, q):
    dct_coeff = dct2(block)
    dct_int = np.trunc(dct_coeff).astype(np.int32)
    q_matrix = make_quant_matrix(q)
    quantized = np.round(dct_coeff / q_matrix).astype(np.int32)
    dequantized = quantized.astype(np.float32) * q_matrix.astype(np.float32)
    reconstructed = idct2(dequantized)
    huff = huffman_encode_matrix(quantized)
    return TransformResult(
        dct_coeff=dct_coeff,
        dct_int=dct_int,
        q_matrix=q_matrix,
        quantized=quantized,
        dequantized=dequantized,
        reconstructed=reconstructed,
        huffman=huff,
        mse=mse_value(block, reconstructed),
        psnr=psnr_value(block, reconstructed),
        entropy_dct=shannon_entropy_values(dct_int),
        entropy_quantized=shannon_entropy_values(quantized),
    )


def reconstruct_full_image(img, q):
    blocks, cropped = split_into_blocks(img, BLOCK_SIZE)
    h_blocks, w_blocks = blocks.shape[:2]
    reconstructed = np.zeros_like(cropped, dtype=np.uint8)
    q_matrix = make_quant_matrix(q)

    for i in range(h_blocks):
        for j in range(w_blocks):
            block = blocks[i, j]
            coeff = dct2(block)
            quantized = np.round(coeff / q_matrix).astype(np.int32)
            dequantized = quantized.astype(np.float32) * q_matrix.astype(np.float32)
            rec = idct2(dequantized)
            y0, x0 = i * BLOCK_SIZE, j * BLOCK_SIZE
            reconstructed[y0:y0 + BLOCK_SIZE, x0:x0 + BLOCK_SIZE] = rec

    return cropped, reconstructed, mse_value(cropped, reconstructed), psnr_value(cropped, reconstructed)


# =========================================================
# ВИБІР СЕГМЕНТІВ
# =========================================================
def select_three_segments_by_entropy(blocks):
    entries = []
    for i in range(blocks.shape[0]):
        for j in range(blocks.shape[1]):
            e = shannon_entropy_image_uint8(blocks[i, j])
            entries.append((e, i, j))
    entries.sort(key=lambda x: x[0])

    low = entries[0]
    mid = entries[len(entries) // 2]
    high = entries[-1]

    selected = {
        "Фоновий": {
            "entropy": low[0],
            "i": low[1],
            "j": low[2],
            "block": blocks[low[1], low[2]],
        },
        "Текстурний": {
            "entropy": mid[0],
            "i": mid[1],
            "j": mid[2],
            "block": blocks[mid[1], mid[2]],
        },
        "Насичений": {
            "entropy": high[0],
            "i": high[1],
            "j": high[2],
            "block": blocks[high[1], high[2]],
        },
    }
    return selected


# =========================================================
# PLOT 1-11: ДО ДКП, ТІЛЬКИ ХАФФМАН
# =========================================================
def plot_1(img, segments):
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle(
        "Plot 1. Оригінальне чорно-біле зображення з позначеними фрагментами та три сегменти 8x8",
        fontsize=15
    )

    # Оригінальне зображення з прямокутниками, які показують,
    # звідки саме взяті фоновий, текстурний та насичений сегменти.
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Оригінальне grayscale\nз місцями вибору сегментів")
    axes[0].axis("off")

    rect_colors = {
        "Фоновий": "lime",
        "Текстурний": "yellow",
        "Насичений": "red",
    }

    for name, info in segments.items():
        y = info["i"] * BLOCK_SIZE
        x = info["j"] * BLOCK_SIZE
        color = rect_colors.get(name, "cyan")

        rect = plt.Rectangle(
            (x, y),
            BLOCK_SIZE,
            BLOCK_SIZE,
            fill=False,
            edgecolor=color,
            linewidth=2.5
        )
        axes[0].add_patch(rect)
        axes[0].text(
            x,
            max(0, y - 3),
            name,
            color=color,
            fontsize=9,
            weight="bold",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.5)
        )

    # Окремо показуємо самі 8x8 сегменти.
    for ax, (name, info) in zip(axes[1:], segments.items()):
        ax.imshow(info["block"], cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"{name}\n"
            f"H={info['entropy']:.3f}\n"
            f"block=({info['i']}, {info['j']})"
        )
        ax.axis("off")

    finish_plot(fig, 1, "original_marked_and_3_segments")

def plot_2(img):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Plot 2. Оригінальне grayscale-зображення та гістограма інтенсивності", fontsize=15)
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Оригінальне grayscale")
    axes[0].axis("off")
    intensity_hist(axes[1], img, "Гістограма інтенсивності пікселів")
    finish_plot(fig, 2, "original_histogram")


def plot_3_5_segment_hist(plot_number, name, block):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f"Plot {plot_number}. {name} сегмент та його гістограма", fontsize=15)
    axes[0].imshow(block, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"{name} сегмент 8x8")
    axes[0].axis("off")
    intensity_hist(axes[1], block, "Гістограма інтенсивності")
    finish_plot(fig, plot_number, f"{name.lower()}_segment_hist")


def plot_6(img, segments):
    labels = ["Оригінал"] + list(segments.keys())
    values = [shannon_entropy_image_uint8(img)] + [info["entropy"] for info in segments.values()]
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Plot 6. Порівняння ентропії Шеннона", fontsize=15)
    add_metric_bar(ax, labels, values, "Ентропія оригінального зображення та сегментів", "Ентропія, біт/символ")
    finish_plot(fig, 6, "entropy_original_segments")


def plot_7_9_original_huffman_tables(plot_number, name, block, huff):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(f"Plot {plot_number}. {name} сегмент: значення яскравості та коди Хаффмана", fontsize=15)
    axes[0].imshow(block, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"{name} сегмент")
    axes[0].axis("off")
    add_matrix_table(axes[1], block, "Інтенсивності пікселів 8x8", font_size=TABLE_FONT_SIZE)
    add_code_matrix_table(axes[2], huff.encoded_matrix, "Закодовані значення Хаффмана")
    finish_plot(fig, plot_number, f"{name.lower()}_original_huffman_tables")


def plot_10(segments, raw_huff):
    labels = list(segments.keys())
    values = [raw_huff[name].bytes_size for name in labels]
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Plot 10. Розмір сегментів після кодування Хаффмана", fontsize=15)
    add_metric_bar(ax, labels, values, "Розмір після Хаффмана без ДКП", "Розмір, байти")
    finish_plot(fig, 10, "raw_huffman_sizes")


def plot_11(segments, raw_huff):
    labels = list(segments.keys())
    entropy_vals = [segments[name]["entropy"] for name in labels]
    avg_vals = [raw_huff[name].avg_len for name in labels]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Plot 11. Ентропія сегмента та середня довжина коду Хаффмана", fontsize=15)
    bars1 = ax.bar(x - width/2, entropy_vals, width, label="Ентропія")
    bars2 = ax.bar(x + width/2, avg_vals, width, label="Середня довжина коду")
    annotate_bars(ax, bars1, entropy_vals, fontsize=8)
    annotate_bars(ax, bars2, avg_vals, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Значення")
    ax.set_title("Порівняння ентропії та середньої довжини коду")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    finish_plot(fig, 11, "entropy_vs_avg_code_len_raw")


# =========================================================
# PLOT 12-29: ДКП + q=2
# =========================================================
def plot_12_14_dct(plot_number, name, block, result):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle(f"Plot {plot_number}. {name} сегмент: ДКП", fontsize=15)
    axes[0, 0].imshow(block, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(f"{name} сегмент")
    axes[0, 0].axis("off")
    add_matrix_table(axes[0, 1], block, "Інтенсивності до ДКП", font_size=TABLE_FONT_SIZE)
    add_matrix_table(axes[0, 2], result.dct_coeff, "Коефіцієнти ДКП", decimals=2, font_size=6)
    add_matrix_table(axes[1, 0], result.dct_int, "ДКП без дрібної частини", font_size=TABLE_FONT_SIZE)
    axes[1, 1].imshow(normalize_for_display(result.dct_coeff), cmap="gray")
    axes[1, 1].set_title("Рисунок сегмента після ДКП")
    axes[1, 1].axis("off")
    axes[1, 2].hist(result.dct_int.flatten(), bins=32)
    axes[1, 2].set_title("Гістограма коефіцієнтів ДКП")
    axes[1, 2].set_xlabel("Значення коефіцієнта")
    axes[1, 2].set_ylabel("Частота")
    finish_plot(fig, plot_number, f"{name.lower()}_dct")


def plot_15_q2_matrix():
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.suptitle("Plot 15. Матриця квантування з параметром q=2", fontsize=15)
    add_matrix_table(ax, make_quant_matrix(Q_BASE), "Матриця квантування q=2", font_size=TABLE_FONT_SIZE)
    finish_plot(fig, 15, "quant_matrix_q2")


def plot_16_18_quant_q2(plot_number, name, block, result):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle(f"Plot {plot_number}. {name} сегмент: ДКП + квантування q=2", fontsize=15)
    axes[0, 0].imshow(block, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(f"{name} сегмент")
    axes[0, 0].axis("off")
    add_matrix_table(axes[0, 1], result.quantized, "Накладання матриці квантування\nна трансформанту", font_size=TABLE_FONT_SIZE)
    axes[0, 2].imshow(result.reconstructed, cmap="gray", vmin=0, vmax=255)
    axes[0, 2].set_title("Сегмент після ДКП + квантування")
    axes[0, 2].axis("off")
    intensity_hist(axes[1, 0], result.reconstructed, "Гістограма після ДКП + Q")
    intensity_hist(axes[1, 1], block, "Гістограма до ДКП")
    axes[1, 2].axis("off")
    axes[1, 2].text(0.5, 0.55, f"MSE = {result.mse:.3f}\nPSNR = {result.psnr:.3f} dB", ha="center", va="center", fontsize=14)
    axes[1, 2].set_title("Оцінка відновлення")
    finish_plot(fig, plot_number, f"{name.lower()}_quant_q2")


def plot_19(segments, results_q2):
    labels = list(segments.keys())
    values = [results_q2[name].entropy_dct for name in labels]
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Plot 19. Ентропія після ДКП для трьох сегментів", fontsize=15)
    add_metric_bar(ax, labels, values, "Ентропія коефіцієнтів ДКП", "Ентропія")
    finish_plot(fig, 19, "entropy_after_dct_q2")


def plot_20(segments, results_q2):
    labels = list(segments.keys())
    before = [segments[name]["entropy"] for name in labels]
    after = [results_q2[name].entropy_dct for name in labels]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Plot 20. Порівняння ентропії до ДКП та після ДКП", fontsize=15)
    bars1 = ax.bar(x - width/2, before, width, label="До ДКП")
    bars2 = ax.bar(x + width/2, after, width, label="Після ДКП")
    annotate_bars(ax, bars1, before, fontsize=8)
    annotate_bars(ax, bars2, after, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Ентропія")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    finish_plot(fig, 20, "entropy_before_after_dct")


def plot_21_23_encoded_after_quant(plot_number, name, result):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Plot {plot_number}. {name}: після ДКП + квантування + Хаффман", fontsize=15)
    add_matrix_table(axes[0], result.quantized, "Оригінальні значення після ДКП та квантування", font_size=TABLE_FONT_SIZE)
    add_code_matrix_table(axes[1], result.huffman.encoded_matrix, "Закодовані значення Хаффмана")
    finish_plot(fig, plot_number, f"{name.lower()}_encoded_after_q2")


def plot_24(segments, results_q2):
    labels = list(segments.keys())
    values = [results_q2[name].huffman.bytes_size for name in labels]
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Plot 24. Розміри сегментів після ДКП, квантування та Хаффмана", fontsize=15)
    add_metric_bar(ax, labels, values, "Розмір після DCT + Q + Huffman, q=2", "Розмір, байти")
    finish_plot(fig, 24, "sizes_after_dct_q2_huffman")


def plot_25_sizes_before_after_dct(segments, raw_huff, results_q2):
    labels = list(segments.keys())
    before = [raw_huff[name].bytes_size for name in labels]
    after = [results_q2[name].huffman.bytes_size for name in labels]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Plot 25. Порівняння розмірів сегментів до ДКП та після ДКП", fontsize=15)
    bars1 = ax.bar(x - width/2, before, width, label="До ДКП: Huffman")
    bars2 = ax.bar(x + width/2, after, width, label="Після ДКП + Q + Huffman")
    annotate_bars(ax, bars1, before, fontsize=8)
    annotate_bars(ax, bars2, after, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Розмір, байти")
    ax.set_title("Розмір трьох сегментів до та після застосування ДКП")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    finish_plot(fig, 25, "sizes_before_after_dct_q2")


def plot_26(segments, results_q2):
    labels = list(segments.keys())
    entropy_vals = [results_q2[name].entropy_quantized for name in labels]
    avg_vals = [results_q2[name].huffman.avg_len for name in labels]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Plot 26. Ентропія після квантування та середня довжина коду Хаффмана", fontsize=15)
    bars1 = ax.bar(x - width/2, entropy_vals, width, label="Ентропія після Q")
    bars2 = ax.bar(x + width/2, avg_vals, width, label="Середня довжина коду")
    annotate_bars(ax, bars1, entropy_vals, fontsize=8)
    annotate_bars(ax, bars2, avg_vals, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Значення")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    finish_plot(fig, 26, "entropy_vs_avg_code_len_q2")


def plot_26_28_reconstruction(plot_number, name, block, result, q):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f"Plot {plot_number}. {name}: відновлення при q={q}", fontsize=15)
    axes[0].imshow(block, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Оригінальний сегмент")
    axes[0].axis("off")
    axes[1].imshow(result.reconstructed, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Відновлений сегмент")
    axes[1].axis("off")
    labels = ["MSE", "PSNR"]
    vals = [result.mse, result.psnr if np.isfinite(result.psnr) else 0]
    bars = axes[2].bar(labels, vals)
    annotate_bars(axes[2], bars, vals)
    axes[2].set_title(f"MSE={result.mse:.3f}, PSNR={result.psnr:.3f} dB")
    axes[2].set_ylabel("Значення")
    finish_plot(fig, plot_number, f"{name.lower()}_reconstruction_q{q}")


def plot_29_full_image_reconstruction(img, q):
    cropped, rec, m, p = reconstruct_full_image(img, q)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Plot 30. Оригінальне та відновлене grayscale-зображення, q={q}", fontsize=15)
    axes[0].imshow(cropped, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Оригінальне grayscale")
    axes[0].axis("off")
    axes[1].imshow(rec, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Відновлене")
    axes[1].axis("off")
    vals = [m, p if np.isfinite(p) else 0]
    bars = axes[2].bar(["MSE", "PSNR"], vals)
    annotate_bars(axes[2], bars, vals)
    axes[2].set_title(f"MSE={m:.3f}, PSNR={p:.3f} dB")
    axes[2].set_ylabel("Значення")
    finish_plot(fig, 30, f"full_image_reconstruction_q{q}")


# =========================================================
# PLOT 30-47: q=50 та q=150
# =========================================================
def plot_30_q50_q150_matrices():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Plot 31. Матриці квантування q=50 та q=150", fontsize=15)
    add_matrix_table(axes[0], make_quant_matrix(Q_COMPARE_1), "Матриця квантування q=50", font_size=TABLE_FONT_SIZE)
    add_matrix_table(axes[1], make_quant_matrix(Q_COMPARE_2), "Матриця квантування q=150", font_size=TABLE_FONT_SIZE)
    finish_plot(fig, 31, "quant_matrices_q50_q150")


def plot_31_36_quant_compare(plot_number, name, block, result, q):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Plot {plot_number}. {name}: ДКП + квантування, q={q}", fontsize=15)
    axes[0, 0].imshow(block, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(f"{name} сегмент")
    axes[0, 0].axis("off")
    add_matrix_table(axes[0, 1], result.quantized, "Накладання матриці квантування\nна трансформанту", font_size=TABLE_FONT_SIZE)
    axes[1, 0].imshow(result.reconstructed, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("Сегмент після ДКП та квантування")
    axes[1, 0].axis("off")
    intensity_hist(axes[1, 1], result.reconstructed, "Гістограма інтенсивності після Q")
    finish_plot(fig, plot_number, f"{name.lower()}_quant_q{q}")



def plot_38_sizes_relative_to_raw(segments, raw_huff, results_q50, results_q150):
    """
    Plot 38: порівняння фізичного розміру сегментів відносно бази без ДКП.
    Для кожного сегмента показано 3 варіанти:
    1) Huffman без ДКП;
    2) DCT + квантування q=50 + Huffman;
    3) DCT + квантування q=150 + Huffman.
    """
    labels = list(segments.keys())
    raw_sizes = [raw_huff[name].bytes_size for name in labels]
    q50_sizes = [results_q50[name].huffman.bytes_size for name in labels]
    q150_sizes = [results_q150[name].huffman.bytes_size for name in labels]
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.suptitle(
        "Plot 38. Порівняння розмірів сегментів відносно кодування без ДКП",
        fontsize=15
    )

    bars1 = ax.bar(x - width, raw_sizes, width, label="Без ДКП: Huffman")
    bars2 = ax.bar(x, q50_sizes, width, label="DCT + Q=50 + Huffman")
    bars3 = ax.bar(x + width, q150_sizes, width, label="DCT + Q=150 + Huffman")

    annotate_bars(ax, bars1, raw_sizes, fontsize=8)
    annotate_bars(ax, bars2, q50_sizes, fontsize=8)
    annotate_bars(ax, bars3, q150_sizes, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Розмір, байти")
    ax.set_title("База без ДКП порівнюється окремо з q=50 та q=150")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    finish_plot(fig, 38, "sizes_raw_vs_q50_q150")

def plot_37(segments, results_q50, results_q150):
    labels = list(segments.keys())
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("Plot 39. Ентропія до та після ДКП+квантування для q=50 і q=150", fontsize=15)

    for ax, q, results in [(axes[0], 50, results_q50), (axes[1], 150, results_q150)]:
        before = [segments[name]["entropy"] for name in labels]
        after = [results[name].entropy_quantized for name in labels]
        x = np.arange(len(labels))
        width = 0.35
        bars1 = ax.bar(x - width/2, before, width, label="До ДКП+Q")
        bars2 = ax.bar(x + width/2, after, width, label="Після ДКП+Q")
        annotate_bars(ax, bars1, before, fontsize=8)
        annotate_bars(ax, bars2, after, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(f"q={q}")
        ax.set_ylabel("Ентропія")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)

    finish_plot(fig, 39, "entropy_before_after_q50_q150")


def plot_38_43_reconstruction_q(plot_number, name, block, result, q):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f"Plot {plot_number}. {name}: відновлення при q={q}", fontsize=15)
    axes[0].imshow(block, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Оригінальний сегмент")
    axes[0].axis("off")
    axes[1].imshow(result.reconstructed, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Відновлений сегмент")
    axes[1].axis("off")
    vals = [result.mse, result.psnr if np.isfinite(result.psnr) else 0]
    bars = axes[2].bar(["MSE", "PSNR"], vals)
    annotate_bars(axes[2], bars, vals)
    axes[2].set_title(f"MSE={result.mse:.3f}\nPSNR={result.psnr:.3f} dB")
    axes[2].set_ylabel("Значення")
    finish_plot(fig, plot_number, f"{name.lower()}_reconstruction_q{q}")


def plot_44_45_full_image(plot_number, img, q):
    cropped, rec, m, p = reconstruct_full_image(img, q)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Plot {plot_number}. Усе grayscale-зображення: відновлення при q={q}", fontsize=15)
    axes[0].imshow(cropped, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Оригінальне grayscale")
    axes[0].axis("off")
    axes[1].imshow(rec, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Відновлене")
    axes[1].axis("off")
    vals = [m, p if np.isfinite(p) else 0]
    bars = axes[2].bar(["MSE", "PSNR"], vals)
    annotate_bars(axes[2], bars, vals)
    axes[2].set_title(f"MSE={m:.3f}\nPSNR={p:.3f} dB")
    axes[2].set_ylabel("Значення")
    finish_plot(fig, plot_number, f"full_image_q{q}")


# =========================================================
# ГОЛОВНИЙ ЗАПУСК
# =========================================================
def main():
    ensure_output_dir()

    img_raw = read_gray_image(IMAGE_PATH)
    blocks, img = split_into_blocks(img_raw, BLOCK_SIZE)
    segments = select_three_segments_by_entropy(blocks)

    print("Обрані сегменти 8x8 за ентропією:")
    for name, info in segments.items():
        print(f"  {name}: block_index=({info['i']}, {info['j']}), H={info['entropy']:.4f}")

    raw_huff = {name: huffman_encode_matrix(info["block"]) for name, info in segments.items()}
    results_q2 = {name: process_segment_dct_quant(info["block"], Q_BASE) for name, info in segments.items()}
    results_q50 = {name: process_segment_dct_quant(info["block"], Q_COMPARE_1) for name, info in segments.items()}
    results_q150 = {name: process_segment_dct_quant(info["block"], Q_COMPARE_2) for name, info in segments.items()}

    # Plot 1-2
    plot_1(img, segments)
    plot_2(img)

    # Plot 3-5
    for plot_number, name in [(3, "Фоновий"), (4, "Текстурний"), (5, "Насичений")]:
        plot_3_5_segment_hist(plot_number, name, segments[name]["block"])

    # Plot 6
    plot_6(img, segments)

    # Plot 7-9
    for plot_number, name in [(7, "Фоновий"), (8, "Текстурний"), (9, "Насичений")]:
        plot_7_9_original_huffman_tables(plot_number, name, segments[name]["block"], raw_huff[name])

    # Plot 10-11
    plot_10(segments, raw_huff)
    plot_11(segments, raw_huff)

    # Plot 12-14
    for plot_number, name in [(12, "Фоновий"), (13, "Текстурний"), (14, "Насичений")]:
        plot_12_14_dct(plot_number, name, segments[name]["block"], results_q2[name])

    # Plot 15
    plot_15_q2_matrix()

    # Plot 16-18
    for plot_number, name in [(16, "Фоновий"), (17, "Текстурний"), (18, "Насичений")]:
        plot_16_18_quant_q2(plot_number, name, segments[name]["block"], results_q2[name])

    # Plot 19-26
    plot_19(segments, results_q2)
    plot_20(segments, results_q2)
    for plot_number, name in [(21, "Фоновий"), (22, "Текстурний"), (23, "Насичений")]:
        plot_21_23_encoded_after_quant(plot_number, name, results_q2[name])
    plot_24(segments, results_q2)
    plot_25_sizes_before_after_dct(segments, raw_huff, results_q2)
    plot_26(segments, results_q2)

    # Plot 27-30
    for plot_number, name in [(27, "Фоновий"), (28, "Текстурний"), (29, "Насичений")]:
        plot_26_28_reconstruction(plot_number, name, segments[name]["block"], results_q2[name], Q_BASE)
    plot_29_full_image_reconstruction(img, Q_BASE)

    # Plot 31
    plot_30_q50_q150_matrices()

    # Plot 32-34 q=50
    for plot_number, name in [(32, "Фоновий"), (33, "Текстурний"), (34, "Насичений")]:
        plot_31_36_quant_compare(plot_number, name, segments[name]["block"], results_q50[name], Q_COMPARE_1)

    # Plot 35-37 q=150
    for plot_number, name in [(35, "Фоновий"), (36, "Текстурний"), (37, "Насичений")]:
        plot_31_36_quant_compare(plot_number, name, segments[name]["block"], results_q150[name], Q_COMPARE_2)

    # Plot 38
    plot_38_sizes_relative_to_raw(segments, raw_huff, results_q50, results_q150)

    # Plot 39
    plot_37(segments, results_q50, results_q150)

    # Plot 40-42 q=50
    for plot_number, name in [(40, "Фоновий"), (41, "Текстурний"), (42, "Насичений")]:
        plot_38_43_reconstruction_q(plot_number, name, segments[name]["block"], results_q50[name], Q_COMPARE_1)

    # Plot 43-45 q=150
    for plot_number, name in [(43, "Фоновий"), (44, "Текстурний"), (45, "Насичений")]:
        plot_38_43_reconstruction_q(plot_number, name, segments[name]["block"], results_q150[name], Q_COMPARE_2)

    # Plot 46-47
    plot_44_45_full_image(46, img, Q_COMPARE_1)
    plot_44_45_full_image(47, img, Q_COMPARE_2)

    print("\nГотово.")
    if SAVE_PLOTS:
        print(f"PNG-графіки збережено в папку: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
