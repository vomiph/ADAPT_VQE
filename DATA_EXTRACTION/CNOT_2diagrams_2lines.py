import pandas as pd
import numpy as np
import matplotlib.ticker as ticker
from matplotlib.ticker import LogFormatterMathtext
import matplotlib.pyplot as plt

try:
    df0 = pd.read_csv('H6_ADAPTCUT_6o_04_30_result_depth_summary.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df0)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()
'''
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
'''

block = df0.iloc[0:51, 0]
ops_h6cut_hf = df0.iloc[0:51, 3]
cnot_h6cut_hf = df0.iloc[0:51, 4]
ops_h6cut_obmp2 = df0.iloc[51:102, 3]
cnot_h6cut_obmp2 = df0.iloc[51:102, 4]


molecule = 'H6Chain'
fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(20, 20), sharey = False)
r = [] 
print(len(block))
for i in range(len(block)):
    r.append(0.5 + 0.05*i)


linewidth=3.5
lw = 0.05
size_ticks = 40
mrk_size = 8
lbp = 50
fs = 42
ax[0].plot(r, ops_h6cut_hf, color='blue', marker='o', markersize=mrk_size, linewidth=linewidth, label='HF orbitals')
ax[0].plot(r, ops_h6cut_obmp2, color='red', marker='o', markersize=mrk_size, linewidth=linewidth, label='OBMP2 orbitals')
ax[0].legend(fontsize=45, loc='best')
ax[0].grid(True, which='both', linestyle='--', linewidth=0.5)
ax[0].set_ylabel('Number of operators in ansatz', fontsize=fs, labelpad=lbp)
ax[0].tick_params(axis='x', labelsize=size_ticks, labelbottom=False)
ax[0].tick_params(axis='y', labelsize=size_ticks)

ax[1].plot(r, cnot_h6cut_hf, color='blue', marker='o', markersize=mrk_size, linewidth=linewidth, label='HF orbitals')
ax[1].plot(r, cnot_h6cut_obmp2, color='red', marker='o', markersize=mrk_size, linewidth=linewidth, label='OBMP2 orbitals')
ax[1].grid(True, which='both', linestyle='--', linewidth=0.5)
ax[1].set_xlabel('r (Å)', fontsize=fs)
ax[1].set_ylabel('Number of CNOT gates', fontsize=fs, labelpad=30)
ax[1].tick_params(axis='x', labelsize=size_ticks)
ax[1].tick_params(axis='y', labelsize=size_ticks)
#plt.xticks(fontsize = size_ticks)
#plt.yticks(fontsize = size_ticks)
plt.tight_layout()
plt.savefig(f'ops_cnot_HFvsOBMP2_{molecule}.pdf', dpi=600, format='pdf')
#plt.savefig('N2_ccpvdz_6o_[dR=0.05]_RPlot_data.eps', dpi=600, format='eps')
#plt.savefig('N2_ccpvdz_6o_[dR=0.05]_RPlot_data.png', dpi=600, format='png')
plt.show()