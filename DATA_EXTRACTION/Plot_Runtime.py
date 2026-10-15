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

r = df.iloc[:, 0]
rt_adapt =  df.iloc[:, 1]
rt_adaptcut = df.iloc[:, 2]
#rt_adaptcut1 = df.iloc[:, 6]
#rt_adaptcut2 = df.iloc[:, 8]
plt.figure(figsize=(8, 6))

# 2. Vẽ các đường dữ liệu
plt.plot(r, rt_adapt, label='Without cutting operators', color='green', linestyle='--', marker = 's', markersize=5) 
plt.plot(r, rt_adaptcut, label='With cutting operators', color='blue', marker='o', markersize=5) 
#plt.plot(r, rt_adaptcut1, label='TETRIS-ADAPT-VQE', color='orange', marker='^', markersize=5) 
#plt.plot(r, rt_adaptcut2, label='QEB-TETRIS-ADAPT-VQE', color='red', marker='d', markersize=5) 

# 3. Định dạng trục và lưới
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.xlabel(r'$r (\AA)$', fontsize=20)
plt.ylabel(r'Runtime (seconds)', fontsize=20)
plt.grid(True, which='both', linestyle=':', alpha=0.5)

# 4. Chú thích và tiêu đề
plt.legend(loc='best', fontsize=15)
#plt.title('Runtime of fermionic ADAPT-VQE, enhanced fermionic ADAPT-VQE, \n TETRIS-ADAPT-VQE, and QEB-TETRIS-ADAPT-VQE for H6 Chain', fontsize=14)
#, bbox_to_anchor=(0.6, 0.75)
# 5. Lưu và hiển thị
plt.savefig('runtime_plot_N2_fer_cut.pdf', bbox_inches='tight')
plt.show()

