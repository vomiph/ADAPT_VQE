import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


try:
    df = pd.read_csv('adapt_ouput2.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

try:
    df0 = pd.read_csv('hf_output2.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df0)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

try:
    df1 = pd.read_csv('robmp2_output2.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df1)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()
adapt = df.iloc[:, 2]
hf = df0.iloc[:, 2]
robmp2 = df1.iloc[:, 2]
ite = df.iloc[:, 0]


fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)

width = 0.4  

ax.bar(ite, adapt, 2*width, 
       label='Original ADAPT-VQE', color='orange', edgecolor='dimgray', linewidth=1.2)

ax.bar(ite - width/2, -robmp2, width, 
       label='Elimination (OBMP2)', color="#F44343", edgecolor='dimgray', linewidth=1.2)

ax.bar(ite + width/2, -hf, width, 
       label='Elimination (HF)', color="#4358F4", edgecolor='dimgray', linewidth=1.2)

ax.axhline(0, color='gray', linestyle='--', linewidth=0.8) # Đường phân cách y=0

v_lines = [2,4,6,8]
for x in v_lines:
    ax.axvline(x, color='#9aa2e0', linestyle='--', linewidth=1, alpha=0.3)

ax.grid(axis='y', linestyle='--', alpha=0.5, color='lightgray')
ax.set_axisbelow(True) # Đẩy lưới ra sau cột

# 4. Giới hạn và dán nhãn lại cho trục Y (biến giá trị âm thành dương hiển thị)
ax.set_ylim(-0.2, 0.2)
y_ticks = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
ax.set_yticks(y_ticks)
ax.set_yticklabels([f"{abs(y):.2f}" for y in y_ticks], fontsize=18)

ax.set_xlim(0.5, 11)
#ax.set_xticks(range(1, 11, 1))
#ax.set_xticklabels(range(1, 11, 1), fontsize=12)
vals = [1,2,3,4,5,6,7,8,9,10]
ax.set_xticks(vals)
ax.set_xticklabels([r'$1$', r'$2$', r'$3$', r'$4$', r'$5$', r'$6$', r'$7$', r'$8$', r'$9$', r'$10$'], fontsize=18) 


ax.set_xlabel('Operators', fontsize=18)
ax.set_ylabel('|Final Parameter|', fontsize=18)
for spine in ['top', 'bottom', 'left', 'right']:
    ax.spines[spine].set_linewidth(1.5)

ax.legend(frameon=False, loc='upper right', fontsize=10)

plt.tight_layout()

plt.savefig('compare_final_params_ElivsOri.pdf', bbox_inches='tight')
plt.show()