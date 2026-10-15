import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#')
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

r = df.iloc[:, 0]
rt_adapt =  df.iloc[:, 1]
rt_adaptcut = df.iloc[:, 2]
ops_num = df.iloc[:, 3]
ops_numcut = df.iloc[:, 4]
fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(10, 15))
size_ticks = 25
linewidth=1.25

axes[1].plot(r, rt_adapt, color="green",marker='s', markersize=5, linewidth=linewidth)
axes[1].plot(r, rt_adaptcut,linestyle=(1.5, (3, 1.5)),  color='blue',marker='s', markersize=5, linewidth=linewidth)
#axes[0].plot([], [], ' ', label='H6 Chain')
axes[1].set_ylabel('Computational time \n (seconds)',fontsize = 30, labelpad=15)
axes[1].grid(True, linewidth=0.3, which="both")
axes[1].set_xlabel('r(\u00c5)',fontsize = 30, labelpad=15)
axes[1].tick_params(axis='both', labelsize=size_ticks)

#axes[0].legend(loc='best', fontsize=20,frameon=False)
#bbox_to_anchor = (0.35, 0.15)
axes[0].plot(r, ops_num,linestyle=(1.5, (3, 1.5)),  color='green', marker='s', markersize=5,label='Without cutting operators', linewidth=linewidth)
axes[0].plot(r,  ops_numcut,  color='blue', markevery=1, marker='s', markersize=5, label='With cutting operators', linewidth=linewidth)
#axes[0].set_xlabel('r(\u00c5)',fontsize = 30, labelpad=15)
#line, = axes[0].plot([], [], ' ', label='H6 Ring')
axes[0].set_ylabel('Number of operators \n in ansatz',fontsize = 30, labelpad=50)
axes[0].grid(True ,linewidth=0.3, which="both")
axes[0].tick_params(axis='both', labelsize=size_ticks)
axes[0].legend(loc='best', fontsize=24)
plt.savefig('runtime_opsnum_N2_fer_cut.pdf', bbox_inches='tight')
plt.show()