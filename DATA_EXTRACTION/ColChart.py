import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

k = 2
try:
    df = pd.read_csv(f'output{k}_ADAPT_BeH2_r26.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

try:
    df0 = pd.read_csv(f'output{k}_HF_BeH2_r26.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df0)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

try:
    df1 = pd.read_csv(f'output{k}_ROBMP2_BeH2_r26.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df1)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()
adapt = df.iloc[:40, 2]
hf = df0.iloc[:40, 2]
robmp2 = df1.iloc[:40, 2]
ite = df.iloc[:40, 1]


fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)

width = 0.4  

ax.bar(ite, np.abs(adapt), 2*width, 
       label='Original ADAPT-VQE', color='orange', edgecolor='dimgray', linewidth=1.2)

ax.bar(ite - width/2, -np.abs(robmp2), width, 
       label='Elimination (OBMP2)', color="#F44343", edgecolor='dimgray', linewidth=1.2)

ax.bar(ite + width/2, -np.abs(hf), width, 
       label='Elimination (HF)', color="#4358F4", edgecolor='dimgray', linewidth=1.2)

ax.axhline(0, color='gray', linestyle='--', linewidth=0.8) # Đường phân cách y=0

v_lines = [2,4,6,8]
for x in v_lines:
    ax.axvline(x, color='#9aa2e0', linestyle='--', linewidth=1, alpha=0.3)

ax.grid(axis='y', linestyle='--', alpha=0.5, color='lightgray')
ax.set_axisbelow(True) # Đẩy lưới ra sau cột

# 4. Giới hạn và dán nhãn lại cho trục Y (biến giá trị âm thành dương hiển thị)
ymax= 1.1
ax.set_ylim(-ymax, ymax )
y_ticks = np.array([-ymax, -ymax/2, 0.0, ymax/2, ymax])
ax.set_yticks(y_ticks)
ax.set_yticklabels([f"{abs(y):.2f}" for y in y_ticks], fontsize=18)

ax.set_xlim(-0.5, 40)
ax.set_xticks(range(0, 40, 5))
#ax.set_xticklabels(range(0, 10, 5), fontsize=12)
vals = range(40,-1,-5)
ax.set_xticks(vals)
#ax.set_xticklabels([r'$1$', r'$2$', r'$3$', r'$4$', r'$5$', r'$6$', r'$7$', r'$8$', r'$9$', r'$10$'], fontsize=18) 


ax.set_xlabel('Iteration', fontsize=18)
ax.set_ylabel('|Initial Parameters|', fontsize=18)

for spine in ['top', 'bottom', 'left', 'right']:
    ax.spines[spine].set_linewidth(1.5)

ax.legend(frameon=False, loc='upper right', fontsize=10)

plt.tight_layout()

plt.savefig('compare_final_params_ElivsOri_BeH2.pdf', bbox_inches='tight')
plt.show()