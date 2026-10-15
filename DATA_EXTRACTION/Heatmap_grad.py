"""
Script vẽ 2D heatmap từ file txt
FIXED VERSION - Đồng bộ font size của Gradient Norm bằng với xlabel và ylabel (fontsize=28)
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import matplotlib.colors as colors

def read_triangular_data(input_file):
    """Đọc file txt với format tam giác"""
    data = {}
    
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    col_idx = 1
    line_idx = 0
    
    while line_idx < len(lines):
        col_data = []
        
        for _ in range(col_idx):
            if line_idx < len(lines):
                try:
                    val = float(lines[line_idx].strip())
                    col_data.append(val)
                    line_idx += 1
                except ValueError:
                    line_idx += 1
        
        if col_data:
            data[col_idx] = col_data
            col_idx += 1
    
    return data, max(data.keys()) if data else 0

def data_to_matrix(data, n_cols):
    """Chuyển đổi data tam giác thành matrix 2D"""
    max_rows = n_cols
    matrix = np.full((max_rows, n_cols), np.nan)
    
    for col_idx, values in data.items():
        for row_idx, val in enumerate(values):
            matrix[row_idx, col_idx - 1] = val
    
    return matrix

def plot_heatmap(
    matrix,
    output_file=None,
    title="Gradient Norm",
    cmap="Blues",
    log_scale=False,
    vmin=None,
    vmax=None,
):
    fig, ax = plt.subplots(figsize=(12, 8))

    # Thống kê dữ liệu
    valid_data = matrix[~np.isnan(matrix)]

    if len(valid_data) == 0:
        print("❌ No valid data!")
        return

    print(f"\nData statistics:")
    print(f"  Min: {np.nanmin(valid_data):.8f}")
    print(f"  Max: {np.nanmax(valid_data):.8f}")
    print(f"  Mean: {np.nanmean(valid_data):.8f}")

    # Căn vmin, vmax theo dữ liệu
    if vmax is None:
        vmax = np.nanmax(valid_data)
    if vmin is None:
        vmin = np.nanmin(valid_data)

    print(f"  vmin: {vmin:.8f}")
    print(f"  vmax: {vmax:.8f}")

    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    norm_label = "Gradient Norm"

    # Vẽ heatmap
    im = ax.imshow(
        matrix,
        aspect="auto",
        cmap=cmap,
        origin="lower",
        norm=norm,
        interpolation="nearest",
        rasterized=True,
    )

    # Đặt font size cho các trục
    label_size = 28
    ax.set_xlabel("Iteration", fontsize=label_size)
    ax.set_ylabel("Position", fontsize=label_size)
    ax.tick_params(axis="both", which="major", labelsize=24)

    # Colorbar: Thiết lập font size của label bằng 28
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(norm_label, fontsize=label_size)
    cbar.ax.tick_params(labelsize=24)  # Đưa tick labels về 24 để cân đối với tick các trục

    ax.set_facecolor("white")
    ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.5, color="gray")

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=200, bbox_inches='tight')
        print(f"\n✓ Saved to: {output_file}")
    else:
        plt.show()

    plt.close()

def main():
    if len(sys.argv) < 2:
        print("Usage: python Heatmap_grad_FIXED.py <input_file> [output_file]")
        print("\nExample:")
        print("  python Heatmap_grad_FIXED.py coeff_data.txt heatmap.png")
        print("\nColormap: Blues (trắng -> xanh đậm)")
        print("  - Trắng: gradient nhỏ (min)")
        print("  - Xanh đậm: gradient lớn (max)")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not os.path.exists(input_file):
        print(f"❌ File not found: {input_file}")
        sys.exit(1)
    
    print(f"{'='*80}")
    print(f"PLOT GRADIENT HEATMAP (BLUE COLORMAP - FIXED)")
    print(f"{'='*80}")
    print(f"Input file: {input_file}")
    print(f"Colormap: Blues (trắng -> xanh đậm)")
    
    print("Reading data...")
    data, n_cols = read_triangular_data(input_file)
    print(f"✓ Read {n_cols} columns")
    
    if n_cols == 0:
        print("❌ No data found!")
        sys.exit(1)
    
    print("Converting to matrix...")
    matrix = data_to_matrix(data, n_cols)
    print(f"✓ Matrix shape: {matrix.shape}")
    
    print("Plotting...")
    if output_file is None:
        base_name = os.path.splitext(input_file)[0]
        output_file = f"{base_name}_heatmap.png"
    
    plot_heatmap(matrix, output_file=output_file, cmap="Blues")
    
    print(f"{'='*80}")
    print("Done!")

if __name__ == "__main__":
    main()