import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()
r = df.iloc[:, 0]
line1 = df.iloc[:, 1]
line2 = df.iloc[:, 2]

threshold = []
for i in range(len(r)):
    threshold.append(1e-4)

fig, ax = plt.subplots(figsize=(10,6))
lw = 1
ax.plot(r,  line1, label='HF ref', color='blue', linewidth = lw)
ax.plot(r,  line2,   label='OBMP2 ref', color='red', linewidth = lw)
#plt.plot(r, adapt - fci, label='E_adapt - E_fci', color='green', marker='s', markersize=5)
#plt.title(f'Energy difference - H4 Chain (4o)', fontsize=20)
ax.set_ylabel('\u0394E (Hartree)', fontsize=20)
#ax.legend(loc='best', fontsize=15)
#vals = [-3e-3, -2e-3, -1e-3, 0, 1e-3, 2e-3, 3e-3]
#ax.set_yticks(vals)
#ax.set_yticklabels([r'$-3 \times 10^{-3}$', r'$-2 \times 10^{-3}$', r'$-1 \times 10^{-3}$', r'$0$', r'$1 \times 10^{-3}$', r'$2 \times 10^{-3}$', r'$3 \times 10^{-3}$'], fontsize=35)

#plt.xticks(r)
#plt.yticks(np.arange(-0.01, 0.01, 0.002))  # Điều chỉnh khoảng cách giữa các tick trên trục y

plt.tight_layout()
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.xlabel('r (Å)', fontsize=20)

plt.grid(True, which='both', linestyle=':', alpha=0.5)

plt.legend(loc='best', fontsize=15)

#plt.savefig('EneDiff_ADAPTCUT_HFvsOBMP2_H6Chain.pdf', bbox_inches='tight')
#plt.savefig('NormDiff_plot_H6Lattice_r25_fer_cut.pdf', bbox_inches='tight')
plt.show()