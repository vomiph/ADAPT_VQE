import pandas as pd
import numpy as np
import matplotlib.ticker as ticker
from matplotlib.ticker import LogFormatterMathtext
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#')
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

r = df.iloc[:, 0]
fci = df.iloc[:, 1]
hf = df.iloc[:, 2]
obmp2 = df.iloc[:, 3]
vqe = df.iloc[:, 4]  
adapt = df.iloc[:, 5]
elimination = df.iloc[:, 6]
dfold = df.iloc[:, 7]

molecule = 'H6Chain'
orbs = 6
basis = 'ccpvdz'

linewidth=1.5
size_ticks = 30

fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(15, 15),gridspec_kw={'height_ratios': [5, 1]})

axes[0].plot(r, fci, color="green", label='FCI', linewidth=linewidth + 0.5)
axes[0].plot(r, hf,linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=linewidth)
axes[0].plot(r,  obmp2,  color='teal', marker='o', markersize = 10, markevery=1, label='OBMP2', linewidth=linewidth)
axes[0].plot(r, vqe, color = 'yellow',label='VQE', marker='x', linestyle='--')
axes[0].plot(r, adapt,  color='red', marker='s', markersize = 10, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[0].plot(r, elimination,  color='orange', marker='*', markersize = 10, markevery=1, label='Elimination', linewidth=linewidth)
axes[0].plot(r, dfold ,  color='red', marker='^', markersize = 10, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[0].set_ylabel('E(Hartree)',fontsize = 45, labelpad=15)
axes[0].legend(frameon=True, framealpha=1.0, fontsize=30)
axes[0].grid(True, linewidth=0.3, which="both")
axes[0].tick_params(axis='both', labelsize=size_ticks)

#color='#D55E00'
axes[1].plot(r, np.abs(hf - fci), linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=linewidth)
axes[1].plot(r, np.abs(obmp2 - fci),  color='teal', marker='o', markersize = 10, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1].plot(r, np.abs(vqe - fci), color = 'yellow',label='VQE', marker='x', linestyle='--')
axes[1].plot(r, np.abs(adapt - fci),  color='red', marker='s', markersize = 10, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[1].plot(r, np.abs(elimination - fci),  color='orange', marker='*', markersize = 10, markevery=1, label='Elimination', linewidth=linewidth)
axes[1].plot(r, np.abs(dfold - fci),  color='red', marker='^', markersize = 10, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1].xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
axes[1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1].set_ylim(0.018, 0.2)
axes[1].set_yticks([1e-5, 1e-1,1e-1])
axes[1].set_ylabel('\u0394E(Hartree)',fontsize = 45, labelpad=15)
axes[1].yaxis.set_major_formatter(ticker.LogFormatterMathtext())
axes[1].tick_params(axis='y', labelsize=10)
axes[1].grid(True, linewidth=0.3, which="both")
axes[1].set_xlabel('r(\u00c5)',fontsize = 45, labelpad=-5)
axes[1].tick_params(axis='both', labelsize=size_ticks)

plt.tight_layout()
#plt.savefig(f'PES_{molecule}_{orbs}o_{basis}.pdf', dpi=600, format='pdf')
#plt.savefig('[VQE] H6Ring_ccpvdz_6o_[dR=0.05]_RPlot_data.eps', dpi=600, format='eps')
#plt.savefig('[VQE] H6Ring_ccpvdz_6o_[dR=0.05]_RPlot_data.png', dpi=600, format='png')
plt.show()
