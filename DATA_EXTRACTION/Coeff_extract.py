import re
import argparse
import sys

def scan_available_bondlengths(lines):
    """Quét toàn bộ file để lấy danh sách các bondlength xuất hiện theo thứ tự."""
    re_bl = re.compile(r"^Bondlength:\s*([0-9.]+)")
    bondlengths = []
    for line in lines:
        match = re_bl.match(line.strip())
        if match:
            bl_val = float(match.group(1))
            if bl_val not in bondlengths:
                bondlengths.append(bl_val)
    return bondlengths

def resolve_target_bondlength(target_input: str, available_bls: list):
    """
    Xác định bondlength mục tiêu từ giá trị float hoặc chỉ số index.
    Ưu tiên:
      1. Khớp giá trị thực (vd: '2.15' -> 2.15)
      2. Khớp chỉ số index nguyên (vd: '0' -> available_bls[0])
    """
    try:
        val = float(target_input)
        for idx, bl in enumerate(available_bls):
            if abs(bl - val) < 1e-4:
                return bl, idx
    except ValueError:
        pass

    try:
        idx = int(target_input)
        if 0 <= idx < len(available_bls):
            return available_bls[idx], idx
    except ValueError:
        pass

    return None, None

def extract_coeffs(input_file: str, target_arg: str, max_iters: int = None):
    with open(input_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    available_bls = scan_available_bondlengths(lines)
    if not available_bls:
        print(f"❌ Không tìm thấy dòng 'Bondlength:' nào trong file: {input_file}")
        sys.exit(1)

    target_bl, found_idx = resolve_target_bondlength(target_arg, available_bls)

    if target_bl is None:
        print(f"❌ Không tìm thấy bondlength phù hợp với tham số: '{target_arg}'")
        print("\nDanh sách Bondlength hiện có trong file:")
        print(f"{'Index':<8} {'Bondlength':<12}")
        print("-" * 22)
        for i, bl in enumerate(available_bls):
            print(f"{i:<8} {bl:<12.4f}")
        sys.exit(1)

    target_bl_str = f"{target_bl:.2f}"
    output_file = f"Coeff_grad_{target_bl_str}.txt"

    is_target_block = False
    in_new_ansatz = False
    collected_coeffs = []
    
    re_bondlength = re.compile(r"^Bondlength:\s*([0-9.]+)")
    re_iteration = re.compile(r"ADAPT-VQE iteration:\s*(\d+)")
    re_ansatz_entry = re.compile(r"^\s*\d+\s+([-+]?\d*\.\d+(?:[eE][-+]?\d+)?|\d+)")

    for line in lines:
        stripped = line.strip()

        # 1. Kiểm tra block Bondlength
        bl_match = re_bondlength.match(stripped)
        if bl_match:
            current_bl = float(bl_match.group(1))
            if abs(current_bl - target_bl) < 1e-4:
                is_target_block = True
            else:
                if is_target_block:
                    break
                is_target_block = False
            continue

        if not is_target_block:
            continue

        # 2. Kiểm tra chỉ số ADAPT-VQE iteration
        iter_match = re_iteration.search(stripped)
        if iter_match:
            current_iter = int(iter_match.group(1))
            if max_iters is not None and current_iter >= max_iters:
                break
            continue

        # 3. Nhận diện bảng New ansatz
        if "-----------New ansatz-----------" in stripped:
            in_new_ansatz = True
            continue

        # 4. Trích xuất giá trị cột Coeff và lấy giá trị tuyệt đối
        if in_new_ansatz:
            if "#" in stripped and "Coeff" in stripped:
                continue

            if "----------------" in stripped or stripped.startswith("ADAPT-VQE iteration"):
                in_new_ansatz = False
                continue

            entry_match = re_ansatz_entry.match(stripped)
            if entry_match:
                coeff_val = float(entry_match.group(1))
                # Lấy giá trị absolute và format thành chuỗi
                abs_val = abs(coeff_val)
                collected_coeffs.append(f"{abs_val:.8f}")
            else:
                if not stripped:
                    in_new_ansatz = False

    # Ghi toàn bộ dữ liệu ra file txt
    with open(output_file, "w", encoding="utf-8") as f_out:
        for coeff in collected_coeffs:
            f_out.write(f"{coeff}\n")

    iter_desc = f"{max_iters} iteration đầu" if max_iters is not None else "toàn bộ iteration"
    print(f"✔ Đã chọn: Bondlength = {target_bl:.4f} (Index: {found_idx})")
    print(f"✔ Phạm vi: {iter_desc}")
    print(f"✔ Tổng số giá trị Coeff (absolute) trích xuất: {len(collected_coeffs)}")
    print(f"✔ File kết quả: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trích xuất giá trị tuyệt đối của hệ số Coeff từ log ADAPT-VQE."
    )
    parser.add_argument("input_file", type=str, help="Đường dẫn file txt log data")
    parser.add_argument(
        "target", 
        type=str, 
        help="Giá trị Bondlength (vd: 2.15) HOẶC chỉ số Index (vd: 0, 1, 2...)"
    )
    parser.add_argument(
        "m",
        type=int,
        nargs="?",
        default=None,
        help="Số iteration đầu tiên cần lấy (tùy chọn, mặc định lấy hết)."
    )

    args = parser.parse_args()
    extract_coeffs(args.input_file, args.target, args.m)