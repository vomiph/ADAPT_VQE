import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#')
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

radapt = df.iloc[:, 0]
rmodi = df.iloc[0:17, 1]
fci_adapt = df.iloc[:, 2]
fci_modi = df.iloc[0:17, 2]
adapt =  df.iloc[0:17, 3]
modi = df.iloc[0:17, 4]
#rt_adaptcut1 = df.iloc[:, 6]
#rt_adaptcut2 = df.iloc[:, 8]
plt.figure(figsize=(8, 6))

# 2. Vẽ các đường dữ liệu
plt.plot(modi - adapt, rmodi,  label='E_modify - E_adapt', color='green', linestyle='--', marker = 's', markersize=3) 
#plt.plot(rmodi, np.abs(fci_adapt- adapt), label='With modification', color='orange', marker='^', markersize=3) 
#plt.plot(rmodi, np.abs(fci_modi - modi), label='With modification', color='orange', marker='^', markersize=3) 
#plt.plot(r, rt_adaptcut1, label='TETRIS-ADAPT-VQE', color='orange', marker='^', markersize=5) 
#plt.plot(r, rt_adaptcut2, label='QEB-TETRIS-ADAPT-VQE', color='red', marker='d', markersize=5) 

# 3. Định dạng trục và lưới
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.xlabel('Iteration', fontsize=20)
plt.ylabel('\u0394E(Hartree)', fontsize=20)
plt.grid(True, which='both', linestyle=':', alpha=0.5)

# 4. Chú thích và tiêu đề
plt.legend(loc='best', fontsize=15)
#plt.title('Runtime of fermionic ADAPT-VQE, enhanced fermionic ADAPT-VQE, \n TETRIS-ADAPT-VQE, and QEB-TETRIS-ADAPT-VQE for H6 Chain', fontsize=14)
#, bbox_to_anchor=(0.6, 0.75)
# 5. Lưu và hiển thị
plt.savefig('iter_plot_H4_4o_r10_fer_cut_FCI.pdf', bbox_inches='tight')
plt.show()

