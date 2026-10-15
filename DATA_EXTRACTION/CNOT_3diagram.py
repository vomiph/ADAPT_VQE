import pandas as pd
import numpy as np
import matplotlib.ticker as ticker
from matplotlib.ticker import LogFormatterMathtext
import matplotlib.pyplot as plt

try:
    df0 = pd.read_csv('H6_ccpvdz_04_30_depth_summary.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df0)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

try:
    df1 = pd.read_csv('H6R_ADAPTCUT_6o_04_30_result_depth_summary.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df1)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

try:
    df2 = pd.read_csv('ADAPT_H6_Lattice_6o_ccpvdz_04_10_result_depth_summary.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df2)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()
r1 = df0.iloc[2:53, 0]
h6 = df0.iloc[2:53, 4]
h6cut = df0.iloc[55:106, 4]

r2 = df1.iloc[:, 0]
h6r = df1.iloc[53:, 4]
h6rcut = df1.iloc[2:53, 4]

r3 = df2.iloc[2:53, 0]
h6l = df2.iloc[2:53, 4]
h6lcut = df2.iloc[55:106, 4]

r = []
for i in range(51):
    r.append(0.5 + i*0.05)
molecule = 'H6Systems'
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(35, 15), sharey = True)
vals = [0.5, 1, 1.5, 2, 2.5, 3]
valsy = [0, 2000, 4000, 6000, 8000]
r11 = [] 
for i in range(len(r1)):
    r11.append(0.5 + 0.05*i)
linewidth=3.0
lw = 0.05
size_ticks = 50
mrk_size = 8
axes[0].plot(r11, h6, label='With operator elimination', color='blue', marker='o', markersize=mrk_size, linewidth=linewidth)
axes[0].plot(r11, h6cut, label='Without operator elimination', color='green', marker='s', markersize=mrk_size, linewidth=linewidth)
axes[0].set_ylabel('Number of CNOT gates', fontsize=50, labelpad=30)
axes[0].grid(True, linewidth=lw, which="both")
axes[0].tick_params(axis='y', labelsize=size_ticks)
axes[0].tick_params(axis='x', labelsize=size_ticks)
axes[0].set_ylim([0, 8000])
axes[0].set_xticks(vals)
axes[0].set_xticklabels([r'$0.5$', r'$1.0$', r'$1.5$', r'$2.0$', r'$2.5$', r'$3.0$'], fontsize=40)
axes[0].set_yticks(valsy)
axes[0].set_yticklabels([r'$0$', r'$2000$', r'$4000$', r'$6000$', r'$8000$'], fontsize=40)


axes[1].plot(r, h6r, label='With operator elimination', color='blue', marker='o', markersize=mrk_size, linewidth=linewidth)
axes[1].plot(r, h6rcut, label='Without operator elimination', color='green', marker='s', markersize=mrk_size, linewidth=linewidth)
axes[1].set_xlabel('r (Å)', fontsize=50, labelpad=30)
axes[1].grid(True, linewidth=lw, which="both")
axes[1].tick_params(axis='x', labelsize=size_ticks)
axes[1].set_xticks(vals)
axes[1].set_xticklabels([r'$0.5$', r'$1.0$', r'$1.5$', r'$2.0$', r'$2.5$', r'$3.0$'], fontsize=40)

axes[2].plot(r, h6l, label='Without operator elimination', color='blue', marker='o', markersize=mrk_size, linewidth=linewidth)
axes[2].plot(r, h6lcut, label='With operator elimination', color='green', marker='s', markersize=mrk_size, linewidth=linewidth)
axes[2].legend(frameon=True, framealpha=1.0, fontsize=37, loc = 'best')
axes[2].grid(True, linewidth=lw, which="both")
axes[2].tick_params(axis='x', labelsize=size_ticks)
axes[2].set_xticks(vals)
axes[2].set_xticklabels([r'$0.5$', r'$1.0$', r'$1.5$', r'$2.0$', r'$2.5$', r'$3.0$'], fontsize=40)

plt.tight_layout()
plt.savefig(f'CNOT_{molecule}.pdf', dpi=600, format='pdf')
#plt.savefig('N2_ccpvdz_6o_[dR=0.05]_RPlot_data.eps', dpi=600, format='eps')
#plt.savefig('N2_ccpvdz_6o_[dR=0.05]_RPlot_data.png', dpi=600, format='png')
plt.show()