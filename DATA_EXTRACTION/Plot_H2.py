import pandas as pd
import numpy as np
import matplotlib.ticker as ticker
from matplotlib.ticker import LogFormatterMathtext

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

r = df.iloc[:, 0]
fci = df.iloc[:,1]
hf = df.iloc[:, 2]
obmp21 = df.iloc[:, 3]
vqe1 = df.iloc[:, 4]  
adapt1 = df.iloc[:, 5]
elimination1 = df.iloc[:, 6]
dfold1 = df.iloc[:, 7]
obmp22 = df.iloc[:, 11]
vqe2 = df.iloc[:, 12]
adapt2 = df.iloc[:, 13]
elimination2 = df.iloc[:, 14]
dfold2 = df.iloc[:, 15]


import matplotlib.pyplot as plt

fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(15,10), gridspec_kw={'height_ratios': [4, 1]})

linewidth=1.25
size_ticks = 20

axes[0,0].plot(r, fci, color="green", label='FCI', linewidth=2)
axes[0,0].plot(r, hf, color='blue', linestyle=(1.5, (3, 1.5)), label='HF', linewidth=2)
axes[0,0].plot(r,  obmp21, color='teal', marker='o', markersize=5, markevery=1, label='OBMP2', linewidth=linewidth)
axes[0,0].plot(r, vqe1, color = 'orange',label='VQE', marker='^')
axes[0,0].plot(r, adapt1,  color='red', marker='s', markersize=3, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[0,0].plot(r, dfold1 ,  color='red', marker='^', markersize=5, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
#axes[0,0].set_title('2 spatial orbitals in active space',fontsize = 22)
#axes[0].set_xlabel('Distance (Angstrong)')
axes[0,0].set_ylabel('E (Hartree)',fontsize = 25, labelpad=15)
axes[0,0].tick_params(axis='x', labelbottom=False)
axes[0,0].tick_params(axis='y', labelsize=size_ticks)
axes[0,0].grid(True, linewidth=0.3, which="both")


axes[0,1].plot(r, fci, color="green", label='FCI', linewidth=2)
axes[0,1].plot(r, hf,linestyle=(1.5, (3, 1.5)),  color='blue', label='HF', linewidth=2)
axes[0,1].plot(r, obmp22,  color='teal', marker='o', markersize=5, markevery=1, label='OBMP2', linewidth=linewidth)
axes[0,1].plot(r, vqe2, color = 'orange',label='VQE', marker='^')
axes[0,1].plot(r, adapt2,  color='red', marker='s', markersize=3, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[0,1].plot(r, dfold2 ,  color='red', marker='^', markersize=5, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
#axes[0,1].set_title('4 spatial orbitals in active space',fontsize = 22)
#axes[0].set_xlabel('Distance (Angstrong)')
axes[0,1].tick_params(axis='y', length=0, labelleft=False)
axes[0,1].legend(frameon=True, framealpha=1.0, fontsize=20)
axes[0,1].tick_params(axis='x', labelbottom=False)
axes[0,1].tick_params(axis='y', labelsize=size_ticks)
axes[0,1].grid(True ,linewidth=0.3, which="both")



axes[1,0].plot(r, np.abs(hf - fci), linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=2)
axes[1,0].plot(r, np.abs(obmp21 - fci),  color='teal', marker='o', markersize=5, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1,0].plot(r, np.abs(vqe1 - fci), color = 'orange',label='VQE', marker='^')
axes[1,0].plot(r, np.abs(adapt1 - fci),  color='red', marker='s', markersize=3, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[1,0].plot(r, np.abs(dfold1 - fci),  color='red', marker='^', markersize=5, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1,0].xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
axes[1,0].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1,0].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1,0].set_ylim(0, 0.1)
axes[1,0].set_yticks([0, 0.05, 0.1])
axes[1,0].set_ylabel('\u0394E (Hartree)',fontsize = 25, labelpad=28)
axes[1,0].yaxis.set_major_formatter(ticker.LogFormatterMathtext())
axes[1,0].grid(True, linewidth=0.3, which="both")
axes[0,0].tick_params(axis='y', labelsize=size_ticks)
axes[1,0].set_xlabel('r(\u00c5)',fontsize = 20, labelpad=0)
axes[1,0].tick_params(axis='y', labelsize=size_ticks)
axes[1,0].tick_params(axis='x', labelsize=size_ticks)

axes[1,1].plot(r, np.abs(hf - fci),linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=2)
axes[1,1].plot(r, np.abs(obmp22 - fci),  color='teal', marker='o', markersize=5, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1,1].plot(r, np.abs(vqe2 - fci), color = 'orange',label='VQE', marker='^')
axes[1,1].plot(r, np.abs(adapt2 - fci),  color='red', marker='s', markersize=3, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[1,1].plot(r, np.abs(dfold2 - fci),  color='red', marker='^', markersize=5, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1,1].xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
axes[1,1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1,1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1,1].set_ylim(0, 0.1)
axes[1,1].tick_params(axis='y', length=0, labelleft=False)
axes[1,1].yaxis.set_major_formatter(ticker.LogFormatterMathtext())
axes[1,1].tick_params(axis='y', labelsize=10)
axes[1,1].grid(True, linewidth=0.3, which="both")
axes[1,1].set_xlabel('r(\u00c5)',fontsize = 20, labelpad=0)
axes[1,1].tick_params(axis='y', labelsize=size_ticks)
axes[1,1].tick_params(axis='x', labelsize=size_ticks)

plt.tight_layout()
plt.savefig('PES_H2_2o4o.pdf', dpi=600, format='pdf')
#plt.savefig('[VQE] H2_ccpvdz_2o4o_[dR=0.05]_RPlot_data.eps', dpi=500, format='eps')
#plt.savefig('[VQE] H2_ccpvdz_2o4o_[dR=0.05]_RPlot_data.png', dpi=500, format='png')
plt.show()
