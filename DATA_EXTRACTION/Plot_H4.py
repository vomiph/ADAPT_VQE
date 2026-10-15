import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#')
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

r = df.iloc[:, 0]
fci = df.iloc[:,1]
hf = df.iloc[:, 2]
obmp2 = df.iloc[:, 3]
vqe = df.iloc[:, 4]
adapt = df.iloc[:, 5]
elimination = df.iloc[:, 6]
dfold = df.iloc[:, 7]

fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(10,10), gridspec_kw={'height_ratios': [4, 1]})
linewidth=1.25
size_ticks = 20

axes[0].plot(r, fci, color="green", label='FCI', linewidth=2)
axes[0].plot(r, hf, color='blue', linestyle=(1.5, (3, 1.5)), label='HF', linewidth=2)
axes[0].plot(r,  obmp2, color='teal', marker='o', markersize=5, markevery=1, label='OBMP2', linewidth=linewidth)
axes[0].plot(r, vqe, color = 'orange',label='VQE', marker='^')
axes[0].plot(r, adapt,  color='red', marker='s', markersize=3, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[0].plot(r, dfold ,  color='red', marker='^', markersize=5, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[0].set_ylabel('E (Hartree)',fontsize = 25, labelpad=15)
axes[0].tick_params(axis='x', labelbottom=False)
axes[0].tick_params(axis='y', labelsize=size_ticks)
axes[0].grid(True, linewidth=0.3, which="both")
axes[0].legend(frameon=True, framealpha=1.0, fontsize=20)

axes[1].plot(r, np.abs(hf - fci), linestyle=(1.5, (3, 1.5)), color='blue', label='HF', linewidth=2)
axes[1].plot(r, np.abs(obmp2 - fci),  color='teal', marker='o', markersize=5, markevery=1, label='OBMP2', linewidth=linewidth)
axes[1].plot(r, np.abs(vqe - fci), color = 'orange',label='VQE', marker='^')
axes[1].plot(r, np.abs(adapt - fci),  color='red', marker='s', markersize=3, markevery=1, label='ADAPT-VQE', linewidth=linewidth)
#axes[1].plot(r, np.abs(dfold1 - fci),  color='red', marker='^', markersize=5, markevery=1, label='OBDF-ADAPT-VQE', linewidth=linewidth)
axes[1].xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
axes[1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1].xaxis.set_major_locator(ticker.MultipleLocator(0.5))
axes[1].set_ylim(0, 0.1)
axes[1].set_yticks([0, 0.05, 0.1])
axes[1].set_ylabel('\u0394E (Hartree)',fontsize = 25, labelpad=20)
axes[1].yaxis.set_major_formatter(ticker.LogFormatterMathtext())
axes[1].grid(True, linewidth=0.3, which="both")
axes[1].tick_params(axis='y', labelsize=size_ticks)
axes[1].set_xlabel('r(\u00c5)',fontsize = 20, labelpad=0)
axes[1].tick_params(axis='y', labelsize=size_ticks)
axes[1].tick_params(axis='x', labelsize=size_ticks)


plt.grid(True)
plt.tight_layout()
plt.savefig("PES_H4_4o_ccpvdz.pdf", format="pdf", bbox_inches='tight')
plt.show()

