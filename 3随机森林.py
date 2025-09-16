import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

st.title('交互式随机森林模型')
mydata=st.file_uploader('上传你的数据')

if mydata:
    df=pd.read_excel(mydata)
    st.dataframe(df,800,400)

option=st.selectbox('选择criterion',('squared_error','absolute_error', 'poisson'))
n_estimator=st.slider('n_estimator',1,100)
max_depth=st.number_input('max_depth')
st.write('You selected:', 'criterion:', option, 'n_estimator:', n_estimator, 'max_depth:', max_depth)

def RF_model(n_estimator, option, max_depth):
    features=df[['污泥添加比例', 'C含量', '热解温度']]
    target=df['液体产率']
    clf = RandomForestRegressor(n_estimators=n_estimator, criterion=option, max_depth=int(max_depth))
    clf.fit(features, target)
    target_pred=clf.predict(features)
    r2 = r2_score(target_pred, target)
    return r2

run_button=st.button('run_RFmodel')
if run_button:
    r2=RF_model(n_estimator, option, max_depth)
    st.write('RandomForestRegressor R2_score:', r2)
else:
    st.warning('请先上传数据')