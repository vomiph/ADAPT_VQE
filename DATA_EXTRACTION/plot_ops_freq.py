import argparse
import sys
import os
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np

def read_ops(file_path):
    """Đọc danh sách chỉ số toán tử từ file txt."""
    ops = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped.isdigit():
                    ops.append(int(stripped))
    except FileNotFoundError:
        print(f"❌ Lỗi: Không tìm thấy file '{file_path}'")
        sys.exit(1)
    return ops

def plot_multiple_operator_frequencies(input_files, labels=None, max_op=200, ylim_max=None, plot_type="bar", save_fig=True, output_name=None):
    num_files = len(input_files)
    if labels is None or len(labels) != num_files:
        labels = [os.path.splitext(os.path.basename(f))[0] for f in input_files]

    all_frequencies = []
    x_indices = np.arange(1, max_op + 1)

    for f_path in input_files:
        ops = read_ops(f_path)
        counts = Counter(ops)
        freq = [counts.get(op_id, 0) for op_id in x_indices]
        all_frequencies.append(freq)

    plt.figure(figsize=(15, 6), dpi=300)

    # 1. Bar Chart
    if plot_type == "bar":
        total_width = 0.85
        bar_width = total_width / num_files

        for i, (freq, label) in enumerate(zip(all_frequencies, labels)):
            offset = (i - (num_files - 1) / 2) * bar_width
            plt.bar(x_indices + offset, freq, width=bar_width, label=label, alpha=0.85)

    # 2. Line Chart
    elif plot_type == "line":
        for freq, label in zip(all_frequencies, labels):
            plt.step(x_indices, freq, where="mid", label=label, linewidth=1.5, alpha=0.85)

    plt.xlabel("Operator Index", fontsize=12, fontweight="bold")
    plt.ylabel("Frequency (Count)", fontsize=12, fontweight="bold")
    plt.title(f"Operator Frequency Distribution (1 to {max_op})", fontsize=14, fontweight="bold")

    plt.xlim(0, max_op + 1)
    
    # --- THIẾT LẬP GIỚI HẠN TRỤC Y ---
    if ylim_max is not None:
        plt.ylim(0, ylim_max)
    else:
        max_val = max([max(f) for f in all_frequencies]) if any(all_frequencies) else 1
        plt.ylim(0, max(max_val + 1, 4))

    plt.xticks(range(0, max_op + 1, 20), fontsize=10)
    plt.yticks(fontsize=10)
    
    plt.legend(frameon=True, fontsize=10, loc="upper right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    if save_fig:
        if not output_name:
            output_name = "comparison_ops_freq.png" if num_files > 1 else os.path.splitext(input_files[0])[0] + "_freq_plot.png"
        plt.savefig(output_name)
        print(f"✔ Đã lưu đồ thị thành công: {output_name}")

    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Vẽ và so sánh đồ thị tần suất xuất hiện của các toán tử từ một hoặc nhiều file log txt."
    )
    parser.add_argument(
        "input_files", 
        type=str, 
        nargs="+", 
        help="Danh sách các file txt cần vẽ"
    )
    parser.add_argument(
        "--labels", 
        type=str, 
        nargs="+", 
        default=None, 
        help="Danh sách nhãn chú thích"
    )
    parser.add_argument(
        "--max_op", 
        type=int, 
        default=200, 
        help="Giới hạn số lượng operator trên trục X (mặc định: 200)"
    )
    parser.add_argument(
        "--ylim_max", 
        type=float, 
        default=None, 
        help="Giới hạn trên cố định cho trục Y (ví dụ: 10, 20, 50)"
    )
    parser.add_argument(
        "--type", 
        type=str, 
        choices=["bar", "line"], 
        default="bar", 
        help="Kiểu đồ thị: 'bar' hoặc 'line'"
    )
    parser.add_argument(
        "-o", "--output", 
        type=str, 
        default=None, 
        help="Tên file ảnh xuất ra"
    )
    parser.add_argument(
        "--no_save", 
        action="store_true", 
        help="Không lưu ảnh PNG ra đĩa"
    )

    args = parser.parse_args()
    plot_multiple_operator_frequencies(
        input_files=args.input_files,
        labels=args.labels,
        max_op=args.max_op,
        ylim_max=args.ylim_max,
        plot_type=args.type,
        save_fig=not args.no_save,
        output_name=args.output
    )