import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, LSTM, Dense, MultiHeadAttention, GlobalAveragePooling1D, LayerNormalization, Add
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


#设置画图风格 (让图表好看一点)
sns.set(style='whitegrid')
plt.rcParams['font.sans-serif'] = ['SimHei'] # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


# 1. 读取并清洗数据

print("步骤 1: 正在读取真实数据 T1.csv ...")
df = pd.read_csv('T1.csv')

# 重命名列名 (为了防止原始列名里的空格和括号报错，我们统一改成英文简写)

df.columns = ['Time', 'Power', 'WindSpeed', 'Theoretical', 'WindDirection']

# 数据清洗：去掉空值，去掉 Power 小于 0 的异常值 (负功率通常是停机耗电)
df = df.dropna()
df = df[df['Power'] >= 0]

# 选择我们要用的特征
# 我们用 [Power, WindSpeed, WindDirection] 来预测未来的 [Power]
# 为什么要把 Power 也作为输入？因为“上一时刻的功率”对预测“下一时刻”非常重要！
features = ['Power', 'WindSpeed', 'WindDirection']
data = df[features].values




# 2. 数据切分与归一化 (防泄露版)



# 80% 做训练，20% 做考试 (测试)
train_size = int(len(data) * 0.8)
train_data = data[:train_size]
test_data = data[train_size:]

# 归一化 (把所有数据压缩到 0-1 之间，让神经网络更好消化)
# 注意：必须只用训练集来计算规则 (fit)，然后应用到测试集 (transform)
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)


# 构造时间序列窗口 

# 定义窗口函数：用过去 24 个点，预测下一个点
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])       # 过去 24 点的所有特征
        y.append(data[i+seq_length, 0])      # 第 25 点的 Power (第0列是 Power)
    return np.array(X), np.array(y)

SEQ_LENGTH = 24  # 窗口大小 (Lookback window)

# 正在构造时间序列样本
X_train, y_train = create_sequences(train_scaled, SEQ_LENGTH)
X_test, y_test = create_sequences(test_scaled, SEQ_LENGTH)

print(f"训练集形状: {X_train.shape} (样本数, 时间步, 特征数)")
print(f"测试集形状: {X_test.shape}")


# 4. 搭建 CNN-LSTM-Attention 模型

print("步骤 3: 正在搭建并训练模型...")

inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

# CNN 层
x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)

# LSTM 层
x = LSTM(64, return_sequences=True)(x)

# Attention 层
attn_output = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
x = LayerNormalization(epsilon=1e-6)(Add()([x, attn_output])) # 残差连接

# 输出层
x = GlobalAveragePooling1D()(x)
x = Dense(32, activation='relu')(x)
outputs = Dense(1)(x)

model = Model(inputs=inputs, outputs=outputs)
model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')


# 5. 训练与预测

# batch_size=64, epochs=5 (你可以自己改大 epochs 让它学得更好)
history = model.fit(X_train, y_train, batch_size=64, epochs=5, validation_data=(X_test, y_test))

# 预测
print("步骤 4: 正在进行最终预测...")
y_pred = model.predict(X_test)


# 6. 结果反归一化与画图

# 因为预测出来的 y 是 0-1 的小数，我们要把它还原成真实的千瓦 (kW)
# 我们构建一个临时矩阵来帮我们做反归一化
temp_matrix = np.zeros((len(y_pred), 3)) # 3 是因为我们有 3 个特征
temp_matrix[:, 0] = y_pred.flatten()     # 把预测值填入第 0 列 (Power)
y_pred_real = scaler.inverse_transform(temp_matrix)[:, 0]

temp_matrix[:, 0] = y_test               # 把真实值填入第 0 列
y_test_real = scaler.inverse_transform(temp_matrix)[:, 0]

# 画图
plt.figure(figsize=(12, 6))
# 为了图表清晰，我们只画最后 200 个小时的对比
plt.plot(y_test_real[-200:], label='真实功率 (Real Power)', color='blue')
plt.plot(y_pred_real[-200:], label='预测功率 (Predicted Power)', color='red', linestyle='--')
plt.title('CNN-LSTM-Attention 风电功率预测结果 (部分展示)')
plt.xlabel('时间步 (x10mins)')
plt.ylabel('功率 (kW)')
plt.legend()

# 关闭图片后，代码会继续运行到这里


# 计算 RMSE (均方根误差)
rmse = math.sqrt(mean_squared_error(y_test_real, y_pred_real))

# 计算 MAE (平均绝对误差)
mae = mean_absolute_error(y_test_real, y_pred_real)

# 计算 R2 Score (决定系数，越接近 1 越好)
r2 = r2_score(y_test_real, y_pred_real)

print("="*40)
print("   🎓 毕业设计/简历 核心指标结果   ")
print("="*40)
print(f"1. RMSE (均方根误差): {rmse:.4f} kW")
print(f"   -> 解释: 平均预测偏差约 {rmse:.1f} 千瓦")
print(f"2. MAE  (平均绝对误差): {mae:.4f} kW")
print(f"3. R²   (拟合优度)  : {r2:.4f}")
print(f"   -> 解释: 你的模型解释了 {r2*100:.2f}% 的功率变化")
print("="*40)
plt.show()
