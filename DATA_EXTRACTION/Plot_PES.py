import pandas as pd
import numpy as np
import matplotlib.ticker as ticker
from matplotlib.ticker import LogFormatterMathtext
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

r = df.iloc[:, 0]
fci = df.iloc[:, 1]
hf = df.iloc[:, 2]
adapt = df.iloc[:, 4]
obmp2 = df.iloc[:, 3]
dfold = df.iloc[:, 5]

molecule = 'H6Lattice'
fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(15, 15),gridspec_kw={'height_ratios': [5, 1]})

linewidth=1.5
size_ticks = 30
axes[0].plot(r, fci, color="green", label='FCI', linewidth=3)
axes[0].plot(r, hf,linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=3)
axes[0].plot(r, adapt,  color='#D55E00', marker='s', markersize = 10, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[0].plot(r,  obmp2,  color='teal', marker='o', markersize = 10, markevery=1, label='OBMP2', linewidth=linewidth)
axes[0].plot(r, dfold ,  color='red', marker='^', markersize = 10, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[0].set_ylabel('E (Hartree)',fontsize = 45, labelpad=15)
axes[0].legend(frameon=True, framealpha=1.0, fontsize=30, loc = 'best'  )
axes[0].grid(True, linewidth=0.3, which="both")
axes[0].tick_params(axis='y', labelsize=size_ticks)
axes[0].tick_params(axis='x', labelbottom=False)

axes[1].plot(r, np.abs(hf - fci), linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=3)
axes[1].plot(r, np.abs(adapt - fci),  color='#D55E00', marker='s', markersize = 10, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[1].plot(r, np.abs(obmp2 - fci),  color='teal', marker='o', markersize = 10, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1].plot(r, np.abs(dfold - fci),  color='red', marker='^', markersize = 10, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1].set_xlabel('r(\u00c5)',fontsize = 45, labelpad=-1)
axes[1].grid(True, linewidth=0.3, which="both")
axes[1].tick_params(axis='both', labelsize=size_ticks)
axes[1].set_ylabel('\u0394E(Hartree)',fontsize = 45, labelpad=45)

plt.tight_layout()

plt.savefig(f'PES_{molecule}_6o.pdf', dpi=600, format='pdf')
#plt.savefig('N2_ccpvdz_6o_[dR=0.05]_RPlot_data.eps', dpi=600, format='eps')
#plt.savefig('N2_ccpvdz_6o_[dR=0.05]_RPlot_data.png', dpi=600, format='png')
plt.show()