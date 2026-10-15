import re
from pathlib import Path

INPUT_FILE = "LiH_ADAPTCUT_ROBMP2_r26_result.txt"
OUT1 = "robmp2_output1_LiH_r26.txt"
OUT2 = "robmp2_output2_LiH_r26.txt"

text = Path(INPUT_FILE).read_text(encoding="utf-8", errors="ignore")

# Tìm các block lớn bắt đầu từ "Start ADAPT-VQE algorithm" hoặc mỗi lần xuất hiện "Now start to grow the ansatz"
# Nếu file chỉ có 1 run lớn chứa nhiều block, ta sẽ lấy các lần xuất hiện ADAPT-VQE iteration để chia block.
iteration_matches = list(re.finditer(r"Now start to grow the ansatz", text))
if not iteration_matches:
    raise RuntimeError("Không tìm thấy 'ADAPT-VQE iteration' trong file.")

blocks = []
current_block = None

for i, m in enumerate(iteration_matches):
    iter_num = int(m.group(1))
    start = m.start()
    end = iteration_matches[i + 1].start() if i + 1 < len(iteration_matches) else len(text)
    seg = text[start:end]

    # Nếu đây là iteration 0 sau một đoạn "Now start to grow the ansatz", coi là mở block mới.
    # Trong file của bạn, block thường kết thúc khi có "Final ADAPT-VQE energy ...".
    if current_block is None:
        current_block = []

    current_block.append((iter_num, seg))

    if "Final ADAPT-VQE energy" in seg or "Ansatz Growth Converged!" in seg:
        blocks.append(current_block)
        current_block = None

# Nếu cuối file còn dở dang
if current_block:
    blocks.append(current_block)

def extract_latest_new_operator(seg):
    """
    Trong mỗi iteration:
    - lấy khối 'Check each new operator for coupling'
    - tìm operator được thêm qua 'Add operator X'
    - lấy gradient tương ứng của operator X từ list gradient trong khối đó
    - lấy tham số của operator X từ phần 'PARAMETERS' sau khi tối ưu xong iteration
    """
    add_m = re.search(r"Add operator\s+(\d+)", seg)
    if not add_m:
        return None
    op_idx = int(add_m.group(1))

    # Tìm gradient list gần đầu iteration: các dòng dạng "idx value ..."
    # Lấy gradient theo đúng operator index
    grad = None
    for line in seg.splitlines():
        s = line.strip()
        m = re.match(r"^(\d+)\s+([+-]?\d*\.\d+(?:[eE][+-]?\d+)?)\s+", s)
        if m:
            idx = int(m.group(1))
            val = float(m.group(2))
            if idx == op_idx:
                grad = abs(val)
                break

    # Lấy tham số ở block PARAMETERS, rồi map theo thứ tự index của ansatz cuối iteration
    # Trong log, ngay trước/after New ansatz có bảng index-value.
    # Ta lấy bảng cuối cùng sau PARAMETERS trong segment.
    param_match = re.search(r"PARAMETERS\s+([^\n]+)", seg)
    if not param_match:
        return None

    params = [float(x.strip()) for x in param_match.group(1).split(",") if x.strip()]

    # Trước PARAMETERS thường có một bảng "New ansatz" với index tương ứng 0..n
    # Ta tìm bảng gần nhất trước PARAMETERS và parse dòng bắt đầu bằng số.
    before_params = seg[:param_match.start()]
    lines = before_params.splitlines()
    table_rows = []
    for line in lines[::-1]:
        s = line.strip()
        if re.match(r"^\d+\s+", s):
            table_rows.append(s)
        elif table_rows and "TITLE Coeff Term" in s:
            break
    table_rows = table_rows[::-1]

    # Từ bảng cuối cùng, lấy tham số theo index operator
    param_val = None
    for row in table_rows:
        toks = row.split()
        if len(toks) >= 2:
            try:
                idx = int(toks[0])
                val = float(toks[1])
                if idx == op_idx:
                    param_val = abs(val)
                    break
            except:
                pass

    if param_val is None and op_idx < len(params):
        param_val = abs(params[op_idx])

    if grad is None or param_val is None:
        return None

    return op_idx, param_val, grad

def extract_final_iteration_params(seg):
    """
    Lấy toàn bộ tham số ở iteration cuối cùng của block:
    output gồm:
    block_id, operator_index, abs(parameter)
    """
    # Tìm phần New ansatz cuối cùng trong seg
    na_pos = seg.rfind("-----------New ansatz-----------")
    if na_pos == -1:
        return []

    post = seg[na_pos:]
    rows = []
    for line in post.splitlines():
        s = line.strip()
        if re.match(r"^\d+\s+", s):
            toks = s.split()
            try:
                idx = int(toks[0])
                val = float(toks[1])
                rows.append((idx, abs(val)))
            except:
                pass
        elif rows and ("TITLE Coeff Term" in s or "ADAPT-VQE iteration" in s or "Final ADAPT-VQE energy" in s):
            break
    return rows

# Output 1
out1_lines = []
block_counter = 0
for block in blocks:
    block_counter += 1
    for iter_num, seg in block:
        res = extract_latest_new_operator(seg)
        if res is None:
            continue
        op_idx, param_val, grad_val = res
        out1_lines.append(f"{block_counter}\t{iter_num}\t{param_val:.10f}\t{grad_val:.10f}")

# Output 2
out2_lines = []
block_counter = 0
for block in blocks:
    block_counter += 1
    if not block:
        continue
    last_iter_num, last_seg = block[-1]
    rows = extract_final_iteration_params(last_seg)
    for op_idx, param_val in rows:
        out2_lines.append(f"{block_counter}\t{op_idx}\t{param_val:.10f}")

Path(OUT1).write_text("\n".join(out1_lines) + "\n", encoding="utf-8")
Path(OUT2).write_text("\n".join(out2_lines) + "\n", encoding="utf-8")

print(f"Done. Wrote {OUT1} and {OUT2}")
print(f"Output 1 rows: {len(out1_lines)}")
print(f"Output 2 rows: {len(out2_lines)}")