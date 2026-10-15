import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    df0 = pd.read_csv('output1_ADAPT_BeH2_r26.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df0)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

try:
    df1 = pd.read_csv('output1_ROBMP2_BeH2_r26.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df1)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

try:
    df2 = pd.read_csv('output1_ADAPT_BeH2_r26.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df2)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

try:
    df3 = pd.read_csv('output1_Param_BeH2_r26.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df3)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

try:
    df4 = pd.read_csv('Result_Plot_0.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df4)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

iter_hf = df0.iloc[10:43, 1]
iter_robmp2 = df1.iloc[10:45, 1]
iter_adapt1e4 = df2.iloc[10:43, 1]
iter_adapt1e3 = df2.iloc[10:41, 1]
iter_param = df3.iloc[10:38, 1]
fci = -15.3447035768105027
hf = df0.iloc[10:43, 4]
robmp2 = df1.iloc[10:45, 4]
adapt1e4 = df2.iloc[10:43, 4]
adapt1e3 = df4.iloc[10:, 0]
param = df3.iloc[10:38, 2]

fig, ax = plt.subplots(figsize=(15,10), dpi=120)
kmol = 627.5094740631  # Conversion factor from Hartree to kcal/mol
lw = 2.5
ax.plot(iter_adapt1e4, (adapt1e4 - fci), label='Original ADAPT-VQE with HF orbitals (1e-4)', color='orange', marker='s', markersize=8, linewidth = lw)
ax.plot(iter_adapt1e3, (adapt1e3 - fci), label='Original ADAPT-VQE with HF orbitals (1e-3)', color='black', marker='s', markersize=8, linewidth = lw)
ax.plot(iter_hf, (hf - fci), label='Elimination with HF orbitals', color='blue', marker='o', markersize=6, linewidth = lw)
ax.plot(iter_robmp2, (robmp2 - fci), label='Elimination with OBMP2_orbitals', color='red', marker='^', markersize=4, linewidth = lw)
ax.plot(iter_param, param, label='Param-ADAPT-VQE', color='green', marker='d', markersize=6, linewidth = lw)
ax.axhspan(0, 1.6*1e-3, facecolor='#ADD8E6', alpha=0.5, label='Chemical Accuracy')

plt.tight_layout()
plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.xlabel('Iteration', fontsize=30)
plt.ylabel('Energy Difference (Hartree)', fontsize=30)

plt.grid(True, which='both', linestyle=':', alpha=0.5)

plt.legend(loc='best', fontsize=30)

plt.savefig('ChemAccuracy_BeH2_r26.pdf', bbox_inches='tight')
#plt.savefig('NormDiff_plot_H6Lattice_r25_fer_cut.pdf', bbox_inches='tight')
plt.show()