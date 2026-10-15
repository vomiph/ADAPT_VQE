import pandas as pd
import numpy as np
import matplotlib.ticker as ticker
from matplotlib.ticker import LogFormatterMathtext

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#',header=None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

r = df.iloc[:, 0]
#r = df.iloc[0:24, 1]
ccsdt = df.iloc[:,1]
hf = df.iloc[:, 2]
obmp2 = df.iloc[:, 3]
adapt = df.iloc[:, 4]
dfold = df.iloc[:, 5]
adaptcut = df.iloc[:, 6]


import matplotlib.pyplot as plt

plt.figure(figsize=(15, 15))

linewidth=1.5
size_ticks = 30
plt.plot(r, ccsdt, color="green", label='CCSD(T)', linewidth=linewidth)
plt.plot(r, hf,linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=linewidth)
plt.plot(r,  obmp2,  color='teal', marker='o', markersize = 10, markevery=1, label='OBMP2', linewidth=linewidth)
#plt.plot(r, vqe, color = 'green',label='VQE', marker='x', linestyle='--')
plt.plot(r, adapt,  color='#D55E00', marker='s', markersize = 10, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#plt.plot(r, adapt_cut,  color='blue', marker='^', markersize = 6, markevery=1, label='Modified ADAPT-VQE', linewidth=linewidth)
#plt.plot(r, dfold ,  color='red', marker='^', markersize = 10, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
#plt.set_title('6 spatial orbitals in active space',fontsize = 22)
#plt.set_xlabel('Distance (Angstrong)')
plt.ylabel('E (Hartree)',fontsize = 45, labelpad=15)
plt.xlabel('r(\u00c5)',fontsize = 45, labelpad=-1)
plt.legend(frameon=True, framealpha=1.0, fontsize=30, loc = 'best'   )
#, bbox_to_anchor=(0.45,0.8)
plt.grid(True, linewidth=0.3, which="both")
plt.tick_params(axis='both', labelsize=size_ticks)

#fig.supxlabel('r(\u00c5)', fontsize=14)

#plt.legend()

plt.tight_layout()
#plt.savefig('PES_N2_6o.pdf', dpi=600, format='pdf')
#plt.savefig('N2_ccpvdz_6o_[dR=0.05]_RPlot_data.eps', dpi=600, format='eps')
#plt.savefig('N2_ccpvdz_6o_[dR=0.05]_RPlot_data.png', dpi=600, format='png')
plt.show()

