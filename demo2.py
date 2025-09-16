import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Multiply, Permute, Flatten
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler
import joblib
import os

# 设置页面配置
st.set_page_config(
    page_title="热解过程预测系统",
    page_icon="🔥",
    layout="wide"
)


# 自定义注意力机制层（需要在加载模型前定义）
def attention_block(inputs, time_steps):
    a = Permute((2, 1))(inputs)  # (batch_size, features, time_steps)
    a = Dense(time_steps, activation='softmax')(a)  # 为每个特征学习权重
    a = Permute((2, 1), name='attention_weights')(a)  # 恢复原始维度
    output = Multiply()([inputs, a])  # 应用注意力权重
    return output


# 标题和介绍
st.title("🔥 热解过程预测系统")
st.markdown("""
本系统基于Attention-LSTM模型，预测不同条件下的热解产物分布。
请输入以下三个参数，系统将预测七个输出参数的结果。
""")

# 创建两列布局
col1, col2 = st.columns([1, 2])

with col1:
    st.header("输入参数")

    # 创建输入表单 - 使用文本输入框
    with st.form("input_form"):
        # 三个输入参数 - 使用文本输入框
        sludge_ratio = st.text_input("污泥添加比例（%）")
        carbon_content = st.text_input("C含量（%）")
        temperature = st.text_input("热解温度（℃）")

        # 预测按钮
        predict_button = st.form_submit_button("🚀 开始预测")

with col2:
    st.header("预测结果")

    # 如果点击了预测按钮
    if predict_button:
        # 检查模型和标准化器是否存在
        model_path = "attention_lstm_model.h5"
        scaler_x_path = "scaler_X.pkl"
        scaler_y_path = "scaler_y.pkl"

        if not all([os.path.exists(path) for path in [model_path, scaler_x_path, scaler_y_path]]):
            st.error("模型或标准化器文件未找到，请确保以下文件存在：")
            st.write("- attention_lstm_model.h5")
            st.write("- scaler_X.pkl")
            st.write("- scaler_y.pkl")
        else:
            try:
                # 将输入转换为数值
                try:
                    sludge_ratio_val = float(sludge_ratio)
                    carbon_content_val = float(carbon_content)
                    temperature_val = float(temperature)
                except ValueError:
                    st.error("输入参数必须是有效的数值！")
                    st.stop()

                # 加载模型和标准化器
                model = load_model(model_path, custom_objects={'attention_block': attention_block})
                scaler_X = joblib.load(scaler_x_path)
                scaler_y = joblib.load(scaler_y_path)

                # 准备输入数据
                input_data = np.array([[sludge_ratio_val, carbon_content_val, temperature_val]])

                # 标准化输入数据
                input_scaled = scaler_X.transform(input_data)

                # 重塑为LSTM输入格式
                input_reshaped = input_scaled.reshape(1, 1, 3)

                # 进行预测
                prediction_scaled = model.predict(input_reshaped)

                # 反标准化预测结果
                prediction = scaler_y.inverse_transform(prediction_scaled)

                # 显示预测结果
                st.success("预测完成！")

                # 创建结果表格
                results = pd.DataFrame({
                    "输出参数": [
                        "液体产率（%）",
                        "气体产率（%）",
                        "气体中CO2含量（%）",
                        "气体中CH4含量（%）",
                        "热解油中酸含量（%）",
                        "热解油中酚含量（%）",
                        "热解油中含氮化合物含量（%）"
                    ],
                    "预测值": prediction[0]
                })

                st.table(results)

                # 可选：添加可视化图表
                st.subheader("结果可视化")

                # 创建柱状图
                chart_data = pd.DataFrame({
                    "参数": results["输出参数"],
                    "值": results["预测值"]
                })

                st.bar_chart(chart_data.set_index("参数"))

            except Exception as e:
                st.error(f"预测过程中出现错误: {str(e)}")
    else:
        st.info("请在左侧输入参数并点击'开始预测'按钮")

# 侧边栏信息
with st.sidebar:
    st.header("关于")
    st.markdown("""
    ### 模型信息
    - 模型类型: Attention-LSTM
    - 输入参数: 3个
    - 输出参数: 7个

    ### 输入参数说明
    1. 污泥添加比例（%）: 可输入任意数值（整数或小数）
    2. C含量（%）: 可输入任意数值（整数或小数）
    3. 热解温度（℃）: 可输入任意数值（整数或小数）

    ### 输出参数说明
    1. 液体产率（%）
    2. 气体产率（%）
    3. 气体中CO2含量（%）
    4. 气体中CH4含量（%）
    5. 热解油中酸含量（%）
    6. 热解油中酚含量（%）
    7. 热解油中含氮化合物含量（%")
    """)

# 添加一些使用说明
st.markdown("---")
st.subheader("使用说明")
st.markdown("""
1. 在左侧面板输入三个参数的值（可以是整数或小数）
2. 点击"开始预测"按钮
3. 查看右侧面板的预测结果
4. 结果包括表格和可视化图表两种形式

注意: 使用前请确保模型文件(attention_lstm_model.h5)和标准化器文件(scaler_X.pkl, scaler_y.pkl)已放置在正确位置。
""")