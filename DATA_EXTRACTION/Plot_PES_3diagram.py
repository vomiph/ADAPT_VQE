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

r1 = df.iloc[:, 0]
fci1 = df.iloc[:, 1]
hf1 = df.iloc[:, 2]
obmp21 = df.iloc[:, 3]
vqe1 = df.iloc[:, 4]
adapt1 = df.iloc[:, 5]
elimination1 = df.iloc[:, 6]
dfold1 = df.iloc[:, 7]

r2= df.iloc[:, 8]
fci2 = df.iloc[:, 9]
hf2 = df.iloc[:, 10]
obmp22 = df.iloc[:, 11]
vqe2 = df.iloc[:, 12]
adapt2 = df.iloc[:, 13]
elimination2 = df.iloc[:, 14]
dfold2 = df.iloc[:, 15]

r3 = df.iloc[:, 16]
fci3 = df.iloc[:, 17]
hf3 = df.iloc[:, 18]
obmp23 = df.iloc[:, 19]
vqe3 = df.iloc[:, 20]
adapt3 = df.iloc[:, 21]
elimination3 = df.iloc[:, 22]
dfold3 = df.iloc[:, 23]

molecule = 'H6System'
fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(30, 15),sharey='row',gridspec_kw={'height_ratios': [5, 1]})

linewidth=1.5
size_ticks = 35
mrk_size = 7
axes[0, 0].plot(r1, fci1, color="green", label='FCI', linewidth=3)
axes[0, 0].plot(r1, hf1,linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=3)
axes[0,0].plot(r1,  obmp21,  color='teal', marker='o', markersize = mrk_size, markevery=1, label='OBMP2', linewidth=linewidth)
axes[0,0].plot(r1, vqe1,  color='orange', marker='^', markersize = mrk_size, markevery=1, label='VQE', linewidth=linewidth)
axes[0,0].plot(r1, adapt1,  color='red', marker='s', markersize = mrk_size, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[0,0].plot(r1, elimination1,  color='orange', marker='D', markersize = mrk_size, markevery=1, label='Elimination', linewidth=linewidth)
#axes[0,0].plot(r1, dfold1 ,  color='red', marker='^', markersize = mrk_size, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[0,0].set_ylabel('E (Hartree)',fontsize = 45, labelpad=15)
axes[0,0].legend(frameon=True, framealpha=1.0, fontsize=43, loc = 'best'  )
axes[0,0].grid(True, linewidth=0.3, which="both")
axes[0,0].tick_params(axis='y', labelsize=size_ticks)
axes[0,0].tick_params(axis='x', labelbottom=False)

axes[1,0].plot(r1, np.abs(hf1 - fci1), linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=3)
axes[1,0].plot(r1, np.abs(obmp21 - fci1),  color='teal', marker='o', markersize = mrk_size, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1,0].plot(r1, np.abs(vqe1 - fci1),  color='orange', marker='^', markersize = mrk_size, markevery=1, label='VQE', linewidth=linewidth)
axes[1,0].plot(r1, np.abs(adapt1 - fci1),  color='red', marker='s', markersize = mrk_size, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[1,0].plot(r1, np.abs(dfold1 - fci1),  color='red', marker='^', markersize = mrk_size, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1,0].grid(True, linewidth=0.3, which="both")
axes[1,0].tick_params(axis='both', labelsize=size_ticks)
axes[1,0].set_ylabel('\u0394E (Hartree)',fontsize = 45, labelpad=15)
axes[1,0].set_ylim(0, 0.15)
vals_10 = [0, 0.15]
axes[1,0].set_yticks(vals_10)
axes[1,0].set_yticklabels([r'$0$', r'$0.15$'], fontsize=size_ticks)

axes[0, 1].plot(r2, fci2, color="green", label='FCI', linewidth=3)
axes[0, 1].plot(r2, hf2,linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=3)
axes[0,1].plot(r2, obmp22,  color='teal', marker='o', markersize = mrk_size, markevery=1, label='OBMP2', linewidth=linewidth)
axes[0,1].plot(r2, vqe2,  color='orange', marker='^', markersize = mrk_size, markevery=1, label='VQE', linewidth=linewidth)
axes[0,1].plot(r2, adapt2,  color='red', marker='s', markersize = mrk_size, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[0,1].plot(r2, dfold2 ,  color='red', marker='^', markersize = mrk_size, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[0,1].grid(True, linewidth=0.3, which="both")
axes[0,1].tick_params(axis='y', labelsize=size_ticks)
axes[0,1].tick_params(axis='x', labelbottom=False)
vals_01 = [-3.4, -3.1, -2.8, -2.5, -2.2, -1.9]
axes[0,1].set_yticks(vals_01)
axes[0,1].set_yticklabels([r'$-3.4$', r'$-3.1$', r'$-2.8$', r'$-2.5$', r'$-2.2$', r'$-1.9$'], fontsize=35) 

axes[1,1].plot(r2, np.abs(hf2 - fci2), linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=3)
axes[1,1].plot(r2, np.abs(obmp22 - fci2),  color='teal', marker='o', markersize = mrk_size, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1,1].plot(r2, np.abs(vqe2 - fci2),  color='orange', marker='^', markersize = mrk_size, markevery=1, label='VQE', linewidth=linewidth)
axes[1,1].plot(r2, np.abs(adapt2 - fci2),  color='red', marker='s', markersize = mrk_size, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[1,1].plot(r2, np.abs(dfold2 - fci2),  color='red', marker='^', markersize = mrk_size, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1,1].grid(True, linewidth=0.3, which="both")
axes[1,1].tick_params(axis='both', labelsize=size_ticks)
axes[1,1].set_xlabel('r(\u00c5)',fontsize = 45, labelpad=-1)
axes[1,1].set_ylim(0, 0.15)
vals_11 = [0, 0.15]
axes[1,1].set_yticks(vals_11)
axes[1,1].set_yticklabels([r'$0$', r'$0.15$'], fontsize=size_ticks)

axes[0,2].plot(r3, fci3, color="green", label='FCI', linewidth=3)
axes[0, 2].plot(r3, hf3,linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=3)
axes[0,2].plot(r3, obmp23,  color='teal', marker='o', markersize = mrk_size, markevery=1, label='OBMP2', linewidth=linewidth)
axes[0,2].plot(r3, vqe3,  color='orange', marker='^', markersize = mrk_size, markevery=1, label='VQE', linewidth=linewidth)
axes[0,2].plot(r3, adapt3,  color='red', marker='s', markersize = mrk_size, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[0,2].plot(r3, dfold3 ,  color='red', marker='^', markersize = mrk_size, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[0,2].grid(True, linewidth=0.3, which="both")
axes[0,2].tick_params(axis='y', labelsize=size_ticks)
axes[0,2].tick_params(axis='x', labelbottom=False)
vals_02 = [-3.4, -3.0, -2.6, -2.2, -1.8, -1.4]
axes[0,2].set_yticks(vals_02)
axes[0,2].set_yticklabels([r'$-3.4$', r'$-3.0$', r'$-2.6$', r'$-2.2$', r'$-1.8$', r'$-1.4$'], fontsize=35)

axes[1,2].plot(r3, np.abs(hf3 - fci3), linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=3)
axes[1,2].plot(r3, np.abs(obmp23 - fci3),  color='teal', marker='o', markersize = mrk_size, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1,2].plot(r3, np.abs(vqe3 - fci3),  color='orange', marker='^', markersize = mrk_size, markevery=1, label='VQE', linewidth=linewidth)
axes[1,2].plot(r3, np.abs(adapt3 - fci3),  color='red', marker='s', markersize = mrk_size, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[1,2].plot(r3, np.abs(dfold3 - fci3),  color='red', marker='^', markersize = mrk_size, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1,2].grid(True, linewidth=0.3, which="both")
axes[1,2].tick_params(axis='both', labelsize=size_ticks)
axes[1,2].set_ylim(0, 0.15)
vals_12 = [0, 0.15]
axes[1,2].set_yticks(vals_12)
axes[1,2].set_yticklabels([r'$0$', r'$0.15$'], fontsize=size_ticks)

plt.tight_layout()

plt.savefig(f'PES_{molecule}_6o.pdf', dpi=500, format='pdf')
#plt.savefig('N2_ccpvdz_6o_[dR=0.05]_RPlot_data.eps', dpi=600, format='eps')
#plt.savefig('N2_ccpvdz_6o_[dR=0.05]_RPlot_data.png', dpi=600, format='png')
plt.show()