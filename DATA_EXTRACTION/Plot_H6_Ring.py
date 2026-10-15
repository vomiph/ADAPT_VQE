import pandas as pd
import numpy as np
import matplotlib.ticker as ticker
from matplotlib.ticker import LogFormatterMathtext

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#', header = None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

r = df.iloc[:, 0]
rfci = df.iloc[0:25,1]
fci = df.iloc[0:25, 2]
hf = df.iloc[:, 3]
obmp2 = df.iloc[:, 4]
adapt = df.iloc[:, 5]  
dfold = df.iloc[:, 6]

hffci = df.iloc[0:25, 7]
obmp2fci = df.iloc[0:25, 8]
adaptfci = df.iloc[0:25, 9]  
dfoldfci = df.iloc[0:25, 10]


import matplotlib.pyplot as plt

'''
fig, ax = plt.subplots(figsize=(8, 6))

#ax.plot(r, hf, label='Hartree-Fock', marker='o', linestyle='-')
ax.plot(r, np.abs(adapt6 - hf), label='ADAPT-VQE', marker='x', linestyle='--')
ax.plot(r, np.abs(dfold6 - hf), label='DFold-ADAPT-VQE', marker='x', linestyle='--')
ax.set_title('H6 energy error of ADAPT-VQE and DFold-ADAPT-VQE with respect to HF')
ax.set_xlabel('Distance (Angstrong)')
ax.set_ylabel('Error (Hartree)')
'''
fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(15, 15),gridspec_kw={'height_ratios': [5, 1]})
'''
fig.suptitle('Energy of H2 for FCI, Hartree-Fock, VQE, ADAPT-VQE and DownFold-ADAPT-VQE in basis cc-pVDZ', 
             fontsize=16, 
             fontweight='bold', 
             y=0.985)

'''
linewidth=1.5
size_ticks = 30
axes[0].plot(rfci, fci, color="green", label='FCI', linewidth=linewidth)
axes[0].plot(r, hf,linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=linewidth)
#axes[0].plot(r, vqe, color = 'green',label='VQE', marker='x', linestyle='--')
axes[0].plot(r, adapt,  color='#D55E00', marker='s', markersize = 10, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[0].plot(r,  obmp2,  color='teal', marker='o', markersize = 10, markevery=1, label='OBMP2', linewidth=linewidth)
axes[0].plot(r, dfold ,  color='red', marker='^', markersize = 10, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
#axes[0].set_title('6 spatial orbitals in active space',fontsize = 22)
#axes[0].set_xlabel('Distance (Angstrong)')
axes[0].set_ylabel('E(Hartree)',fontsize = 45, labelpad=15)
axes[0].legend(frameon=True, framealpha=1.0, fontsize=30)
#, bbox_to_anchor=(0.45,0.8)
axes[0].grid(True, linewidth=0.3, which="both")
axes[0].tick_params(axis='both', labelsize=size_ticks)

'''
axes[1].plot(r, hf,linestyle=(1.5, (3, 1.5)),  color='blue', label='HF', linewidth=linewidth)
#axes[1].plot(r, vqe, color = 'green',label='VQE', marker='x', linestyle='--')
axes[1].plot(r,  obmp2,  color='teal', marker='o', markersize = 7, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1].plot(r, adapt,  color='#D55E00', marker='s', markersize = 7, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[1].plot(r, dfold ,  color='red', marker='^', markersize = 7, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1].plot(r, fci, color="green", label='FCI', linewidth=linewidth)
axes[1].set_title('4 spatial orbitals in active space',fontsize = 22)
axes[1].set_xlabel('r(\u00c5)',fontsize = 20, labelpad=-5)
axes[1].legend(frameon=True, framealpha=1.0, fontsize=18, bbox_to_anchor=(0.54,0.62))
axes[1].grid(True ,linewidth=0.3, which="both")
'''




axes[1].plot(rfci, np.abs(hffci - fci), linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=linewidth)
#axes[1].plot(r, np.abs(vqe - fci), color = 'green',label='VQE', marker='x', linestyle='--')
axes[1].plot(rfci, np.abs(adaptfci - fci),  color='#D55E00', marker='s', markersize = 10, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[1].plot(rfci, np.abs(obmp2fci - fci),  color='teal', marker='o', markersize = 10, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1].plot(rfci, np.abs(dfoldfci - fci),  color='red', marker='^', markersize = 10, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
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
'''
axes[1,1].plot(r, np.abs(hf - fci),linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=linewidth)
#axes[1,1].plot(r, np.abs(vqe - fci), color = 'green',label='VQE', marker='x', linestyle='--')
axes[1,1].plot(r, np.abs(obmp22 - fci),  color='teal', marker='o', markersize = 7, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1,1].plot(r, np.abs(adapt2 - fci),  color='#D55E00', marker='s', markersize = 7, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[1,1].plot(r, np.abs(dfold2 - fci),  color='red', marker='^', markersize = 7, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1,1].xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
axes[1,1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1,1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1,1].set_ylim(0.018, 0.2)
axes[1,1].set_yticks([1e-5, 1e-1,1e-1])
axes[1,1].yaxis.set_major_formatter(ticker.LogFormatterMathtext())
axes[1,1].tick_params(axis='y', labelsize=10)
axes[1,1].grid(True, linewidth=0.3, which="both")
axes[1,1].set_xlabel('r(\u00c5)',fontsize = 20, labelpad=-5)

'''

#fig.supxlabel('r(\u00c5)', fontsize=14)

#plt.legend()

plt.tight_layout()
plt.savefig('[VQE] H6Ring_ccpvdz_6o_[dR=0.05]_RPlot_data.pdf', dpi=600, format='pdf')
plt.savefig('[VQE] H6Ring_ccpvdz_6o_[dR=0.05]_RPlot_data.eps', dpi=600, format='eps')
plt.savefig('[VQE] H6Ring_ccpvdz_6o_[dR=0.05]_RPlot_data.png', dpi=600, format='png')
plt.show()


'''
linewidth=1.25
axes[0].plot(r, fci, color="green", label='FCI', linewidth=linewidth)
axes[0].plot(r, hf, linestyle=(0, (1, 0)), color='blue', label='HF', linewidth=linewidth)
#axes[0].plot(r, vqe, color = 'green',label='VQE', marker='x', linestyle='--')
axes[0].plot(r, adapt1, linestyle=(1.5, (3, 1.5)), color='#D55E00', marker='s', markersize = 7, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[0].plot(r,  obmp21, linestyle=(1.5, (3, 1.5)), color='teal', marker='o', markersize = 7, markevery=1, label='OBMP2', linewidth=linewidth)
axes[0].plot(r, dfold1 , linestyle=(0, (3, 1.5)), color='red', marker='^', markersize = 7, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[0].set_title('2 spatial orbitals in active space',fontsize = 15)
#axes[0].set_xlabel('Distance (Angstrong)')
axes[0].set_ylabel('E(Hartree)',fontsize = 25, labelpad=15)
axes[0].grid(True, linewidth=0.3, which="both")

axes[1].plot(r, fci, color="green", label='FCI', linewidth=linewidth)
axes[1].plot(r, hf, linestyle=(0, (1, 0)), color='blue', label='HF', linewidth=linewidth)
#axes[1].plot(r, vqe, color = 'green',label='VQE', marker='x', linestyle='--')
axes[1].plot(r, adapt2, linestyle=(1.5, (3, 1.5)), color='#D55E00', marker='s', markersize = 7, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[1].plot(r,  obmp22, linestyle=(1.5, (3, 1.5)), color='teal', marker='o', markersize = 7, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1].plot(r, dfold2 , linestyle=(0, (3, 1.5)), color='red', marker='^', markersize = 7, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1].set_title('4 spatial orbitals in active space',fontsize = 15)
#axes[0].set_xlabel('Distance (Angstrong)')
axes[1].legend(frameon=True, framealpha=1.0, fontsize=15, bbox_to_anchor=(0.44,0.91))
axes[1].grid(True ,linewidth=0.3, which="both")



axes[1].plot(r, np.abs(hf - fci), linestyle=(0, (1, 0)), color='blue', label='HF', linewidth=linewidth)
#axes[1].plot(r, np.abs(vqe - fci), color = 'green',label='VQE', marker='x', linestyle='--')
axes[1].plot(r, np.abs(obmp21 - fci), linestyle=(1.5, (3, 1.5)), color='teal', marker='o', markersize = 7, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1].plot(r, np.abs(adapt1 - fci), linestyle=(1.5, (3, 1.5)), color='#D55E00', marker='s', markersize = 7, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[1].plot(r, np.abs(dfold1 - fci), linestyle=(0, (3, 1.5)), color='red', marker='^', markersize = 7, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1].xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
axes[1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1].set_ylim(0.018, 0.2)
axes[1].set_yticks([1e-5, 1e-1,1e-1])
axes[1].set_ylabel('\u0394E(Hartree)',fontsize = 25, labelpad=15)
axes[1].yaxis.set_major_formatter(ticker.LogFormatterMathtext())
axes[1].tick_params(axis='y', labelsize=10)
axes[1].grid(True, linewidth=0.3, which="both")
axes[1].set_xlabel('r(\u00c5)',fontsize = 20, labelpad=-10)

axes[1,1].plot(r, np.abs(hf - fci), linestyle=(0, (1, 0)), color='blue', label='HF', linewidth=linewidth)
#axes[1,1].plot(r, np.abs(vqe - fci), color = 'green',label='VQE', marker='x', linestyle='--')
axes[1,1].plot(r, np.abs(obmp22 - fci), linestyle=(1.5, (3, 1.5)), color='teal', marker='o', markersize = 7, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1,1].plot(r, np.abs(adapt2 - fci), linestyle=(1.5, (3, 1.5)), color='#D55E00', marker='s', markersize = 7, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
axes[1,1].plot(r, np.abs(dfold2 - fci), linestyle=(0, (3, 1.5)), color='red', marker='^', markersize = 7, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1,1].xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
axes[1,1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1,1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1,1].set_ylim(0.018, 0.2)
axes[1,1].set_yticks([1e-5, 1e-1,1e-1])
axes[1,1].yaxis.set_major_formatter(ticker.LogFormatterMathtext())
axes[1,1].tick_params(axis='y', labelsize=10)
axes[1,1].grid(True, linewidth=0.3, which="both")
axes[1,1].set_xlabel('r(\u00c5)',fontsize = 20, labelpad=-10)

#fig.supxlabel('r(\u00c5)', fontsize=14)

#plt.legend()

plt.tight_layout()
plt.savefig('[VQE] H2_ccpvdz_2o4o_[dR=0.05]_RPlot_data.pdf', dpi=500, format='pdf')
plt.savefig('[VQE] H2_ccpvdz_2o4o_[dR=0.05]_RPlot_data.eps', dpi=500, format='eps')
plt.savefig('[VQE] H2_ccpvdz_2o4o_[dR=0.05]_RPlot_data.png', dpi=500, format='png')
plt.show()


'''