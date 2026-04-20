import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import dct, idct
import heapq
from collections import Counter


# --- Допоміжні функції для ДКП (DCT) ---
def dct2(a):
    """2D Дискретне косинусне перетворення"""
    return dct(dct(a.T, norm='ortho').T, norm='ortho')


def idct2(a):
    """2D Обернене дискретне косинусне перетворення"""
    return idct(idct(a.T, norm='ortho').T, norm='ortho')


# --- Зигзаг-сканування ---
def zigzag_scan(block):
    """
    Виконує зигзаг-сканування 2D блоку для правильного формування 
    1D масиву спектральних компонентів (групування низьких частот на початку).
    """
    rows, cols = block.shape
    solution = [[] for _ in range(rows + cols - 1)]
    for i in range(rows):
        for j in range(cols):
            sum_idx = i + j
            if sum_idx % 2 == 0:
                solution[sum_idx].insert(0, block[i][j])
            else:
                solution[sum_idx].append(block[i][j])
    return np.concatenate(solution)


# --- Формування фінального масиву компонентів ---
def get_spectral_components(quantized_coeffs, block_size):
    """Формує єдиний 1D масив спектральних компонентів з усіх блоків зображення"""
    h, w = quantized_coeffs.shape
    spectral_array = []
    
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = quantized_coeffs[i:i + block_size, j:j + block_size]
            spectral_array.extend(zigzag_scan(block))
            
    return np.array(spectral_array, dtype=np.int32)


# --- Алгоритм Хаффмана ---
def huffman_encode(data):
    """Будує дерево Хаффмана та обчислює загальну кількість бітів."""
    flat_data = np.asarray(data).flatten()
    counts = Counter(flat_data)

    if len(counts) <= 1:
        return len(flat_data), flat_data, {flat_data[0]: '0'}, counts

    heap = [[weight, [symbol, ""]] for symbol, weight in counts.items()]
    heapq.heapify(heap)

    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        for pair in lo[1:]:
            pair[1] = '0' + pair[1]
        for pair in hi[1:]:
            pair[1] = '1' + pair[1]
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])

    huff_dict = {pair[0]: pair[1] for pair in heap[0][1:]}
    total_bits = sum(counts[sym] * len(code) for sym, code in huff_dict.items())

    return total_bits, flat_data, huff_dict, counts


# --- Розділені функції ДКП та квантування ---
def process_dct(img, block_size):
    """Розбиває зображення на блоки та застосовує ТІЛЬКИ ДКП"""
    h, w = img.shape
    dct_coeffs = np.zeros_like(img, dtype=float)

    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = img[i:i + block_size, j:j + block_size]
            dct_coeffs[i:i + block_size, j:j + block_size] = dct2(block)

    return dct_coeffs


def process_quantization(dct_coeffs, block_size, quality_factor):
    """Застосовує квантування та перетворює спектральні компоненти у цілочисельні значення"""
    h, w = dct_coeffs.shape
    quantized_coeffs = np.zeros_like(dct_coeffs, dtype=np.int32) 
    
    step = max(1, 100 - quality_factor)

    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = dct_coeffs[i:i + block_size, j:j + block_size]
            quantized_coeffs[i:i + block_size, j:j + block_size] = np.round(block / step).astype(np.int32)

    return quantized_coeffs


# --- Побудова гістограми довжини кодів ---
def plot_code_length_hist(huff_dict, counts, title, ax):
    length_freq = {}
    for sym, code in huff_dict.items():
        l = len(code)
        length_freq[l] = length_freq.get(l, 0) + counts[sym]

    sorted_lengths = sorted(length_freq.keys())
    frequencies = [length_freq[l] for l in sorted_lengths]

    ax.bar(sorted_lengths, frequencies, color='green', alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel("Довжина коду (біти)")
    ax.set_ylabel("Кількість елементів")
    ax.set_yscale('log')
    ax.set_xticks(sorted_lengths)


def main():
    img_path = 'image.jpg'
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Помилка: не вдалося знайти '{img_path}'. Використовуємо тестове зображення.")
        img = np.random.randint(0, 256, (256, 256), dtype=np.uint8)

    h, w = img.shape
    img = img[:h - h % 32, :w - w % 32]
    print(f"Розмір зображення (обрізано для кратності): {w}x{h} пікселів\n")

    # 1. Хаффман БЕЗ ДКП (Оригінал)
    bits_raw, data_raw, dict_raw, counts_raw = huffman_encode(img)
    print(f"[БЕЗ ДКП] Розмір за Хаффманом: {bits_raw} біт ({(bits_raw / img.size):.2f} bpp)")

    block_sizes = [8, 16, 32]
    quality_factors = [10, 50, 90]

    results = {}
    dct_results = {}

    for bs in block_sizes:
        num_blocks = (h // bs) * (w // bs)
        print(f"\n=== Розмір блоку: {bs}x{bs} | Кількість блоків: {num_blocks} ===")

        dct_coeffs = process_dct(img, bs)
        dct_results[f"{bs}x{bs}"] = dct_coeffs.flatten()

        for qf in quality_factors:
            quantized_coeffs = process_quantization(dct_coeffs, bs, qf)
            
            spectral_array = get_spectral_components(quantized_coeffs, bs)
            
            bits_dct, data_dct, dict_dct, counts_dct = huffman_encode(spectral_array)

            print(f"  -> Якість {qf}: {bits_dct} біт ({(bits_dct / img.size):.2f} bpp)")

            results[f"{bs}x{bs}_Q{qf}"] = {
                'data': data_dct,
                'dict': dict_dct,
                'counts': counts_dct
            }

    print("\nГенерація графіків...")

    # =======================================================
    # ГРУПА 1: Розподіл значень
    # =======================================================
    fig1 = plt.figure(figsize=(22, 12))
    fig1.canvas.manager.set_window_title('Етап 1: Розподіл значень (Порівняння блоків)')

    for i, bs in enumerate(block_sizes):
        row_offset = i * 4 

        # 1. До ДКП
        plt.subplot(3, 4, row_offset + 1)
        plt.hist(data_raw, bins=256, color='gray', alpha=0.7)
        if i == 0: plt.title("1. До ДКП (Оригінальні пікселі)")
        plt.xlabel(f"Оригінал ({bs}x{bs})")
        plt.ylabel("Частота")

        # 2. Після ДКП
        plt.subplot(3, 4, row_offset + 2)
        dct_data = dct_results[f'{bs}x{bs}']
        filtered_dct = dct_data[(dct_data > -200) & (dct_data < 200)]
        plt.hist(filtered_dct, bins=100, color='orange', alpha=0.7)
        if i == 0: plt.title("2. Після ДКП (Коефіцієнти)")
        plt.xlabel(f"Коефіцієнти {bs}x{bs}")
        plt.yscale('log')

        # 3. Після ДКП і квантування (Якість 10)
        plt.subplot(3, 4, row_offset + 3)
        quantized_data_q10 = results[f'{bs}x{bs}_Q10']['data']
        filtered_quant_q10 = quantized_data_q10[(quantized_data_q10 > -50) & (quantized_data_q10 < 50)]
        plt.hist(filtered_quant_q10, bins=50, color='purple', alpha=0.7)
        if i == 0: plt.title("3. Спектр. комп. (Якість 10)")
        plt.xlabel(f"Квант. {bs}x{bs} (Q10)")
        plt.yscale('log')

        # 4. Після ДКП і квантування (Якість 50)
        plt.subplot(3, 4, row_offset + 4)
        quantized_data_q50 = results[f'{bs}x{bs}_Q50']['data']
        filtered_quant_q50 = quantized_data_q50[(quantized_data_q50 > -50) & (quantized_data_q50 < 50)]
        plt.hist(filtered_quant_q50, bins=50, color='blue', alpha=0.7)
        if i == 0: plt.title("4. Спектр. комп. (Якість 50)")
        plt.xlabel(f"Квант. {bs}x{bs} (Q50)")
        plt.yscale('log')

    plt.tight_layout()

    # =======================================================
    # ГРУПА 2: Довжини кодів Хаффмана
    # =======================================================
    fig2 = plt.figure(figsize=(15, 10))
    fig2.canvas.manager.set_window_title('Етап 2: Розподіл довжини кодів Хаффмана')

    ax1 = plt.subplot(2, 3, 1)
    plot_code_length_hist(dict_raw, counts_raw, "Коди: До ДКП", ax1)

    hist_keys = ['8x8_Q10', '8x8_Q90', '16x16_Q50', '32x32_Q10', '32x32_Q90']
    for idx, key in enumerate(hist_keys, start=2):
        ax = plt.subplot(2, 3, idx)
        plot_code_length_hist(results[key]['dict'], results[key]['counts'], f"Коди: {key}", ax)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
