import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, LSTM, Dense, MultiHeadAttention, GlobalAveragePooling1D, LayerNormalization, Add
from tensorflow.keras.optimizers import Adam

# 设置画图风格
sns.set(style='white')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 数据准备 (和之前完全一样)
# ==========================================
print("步骤 1: 读取数据...")
df = pd.read_csv('T1.csv')
df.columns = ['Time', 'Power', 'WindSpeed', 'Theoretical', 'WindDirection']
df = df.dropna()
df = df[df['Power'] >= 0]
features = ['Power', 'WindSpeed', 'WindDirection']
data = df[features].values

# 归一化
train_size = int(len(data) * 0.8)
scaler = MinMaxScaler()
train_data = scaler.fit_transform(data[:train_size])
test_data = scaler.transform(data[train_size:])

# 构造窗口
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length, 0])
    return np.array(X), np.array(y)

SEQ_LENGTH = 24
X_train, y_train = create_sequences(train_data, SEQ_LENGTH)
X_test, y_test = create_sequences(test_data, SEQ_LENGTH)

# ==========================================
# 2. 搭建“双胞胎”模型 (关键修改！)
# ==========================================
print("步骤 2: 搭建可解释模型...")

inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

# 定义层对象 (先把零件造好，不要直接连起来)
cnn_layer = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')
lstm_layer = LSTM(64, return_sequences=True)
# 关键：这里要把它定义为一个变量，方便后面调用
mha_layer = MultiHeadAttention(num_heads=4, key_dim=64) 
norm_layer = LayerNormalization(epsilon=1e-6)
gap_layer = GlobalAveragePooling1D()
dense_layer = Dense(1)

# --- 组装模型 A (用于训练) ---
x = cnn_layer(inputs)
x = lstm_layer(x)
# 注意：训练时我们不需要 attention scores，只需要 output
attn_out, attn_scores = mha_layer(x, x, return_attention_scores=True)
x = norm_layer(Add()([x, attn_out]))
x = gap_layer(x)
outputs = dense_layer(x)

model_train = Model(inputs=inputs, outputs=outputs)
model_train.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

# --- 组装模型 B (用于可视化) ---
# 它和模型 A 共享 inputs 和上面的所有层
# 但它的输出直接指向了 attn_scores (注意力权重)
model_viz = Model(inputs=inputs, outputs=attn_scores)

# ==========================================
# 3. 训练 (只训练模型 A)
# ==========================================
print("步骤 3: 开始训练 (模型 B 会自动同步变聪明)...")
model_train.fit(X_train, y_train, batch_size=64, epochs=3, validation_split=0.2, verbose=1)

# ==========================================
# 4. 提取并绘制 Attention 热力图
# ==========================================
print("步骤 4: 抽取 Attention 权重并画图...")

# 挑选一个测试样本 (比如第 100 个样本)
sample_idx = 100
input_sample = X_test[sample_idx:sample_idx+1] # 形状是 (1, 24, 3)

# 让模型 B 预测这个样本的注意力权重
# 形状通常是 (batch, num_heads, query_steps, key_steps) -> (1, 4, 24, 24)
attentions = model_viz.predict(input_sample)

# 我们把 4 个头的注意力取平均值，变成 (24, 24) 的矩阵
# 这样能看到模型整体关注哪里
attention_matrix = np.mean(attentions[0], axis=0)

# 画热力图
plt.figure(figsize=(10, 8))
sns.heatmap(attention_matrix, cmap='viridis', xticklabels=True, yticklabels=True)

plt.title(f'Attention 权重热力图 (样本索引: {sample_idx})')
plt.xlabel('输入的历史时间步 (Past Time Steps)')
plt.ylabel('当前的时间步 (Current Time Steps)')
plt.show()

