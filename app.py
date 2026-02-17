import streamlit as st
import pandas as pd

import pickle
import numpy as np

pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))

st.title('Laptop Predictor')

company = st.selectbox('Brand', df['Company'].unique())

#Type of laptop

type = st.selectbox('Type', df['TypeName'].unique())

#Ram
ram = st.selectbox('RAM (GB)', [2,4,6,8,12,16,24,32,64])


weight = st.number_input("Enter Laptop Weight:")

#Touchscreen
touchscreen = st.selectbox('Touchscreen',['No','Yes'])

ips = st.selectbox('IPS',['No','Yes'])

#Screen size
screen_size = st.number_input('Screen Size')

#Resolution
resolution = st.selectbox('Screen Resolution',['1920x1080','1366x768','1600x900','3840x1800',
                                               '2880x1800','2560x1600','2560x1440','2304x1440'])

#Cpu
cpu = st.selectbox('Brand', df['Cpu brand'].unique())

hdd = st.selectbox('HDD(in GB)',[0,128,256,512,1024,2828])

ssd = st.selectbox('SSD(in GB)',[0,8,128,256,512,1024])



gpu = st.selectbox('GPU', df['Gpu Brand'].unique())

os = st.selectbox('OS', df['os'].unique())

if st.button('Predict Price'):

    # convert touchscreen input
    touchscreen_val = 1 if touchscreen == 'Yes' else 0

    # convert ips input
    ips_val = 1 if ips == 'Yes' else 0

    # resolution processing
    res = resolution.lower().replace(" ", "")
    x_res = int(res.split('x')[0])
    y_res = int(res.split('x')[1])

    # calculate ppi
    ppi = ((x_res**2 + y_res**2)**0.5) / screen_size

    # create dataframe for prediction
    query = pd.DataFrame(
        [[company, type, ram, weight, touchscreen_val, ips_val, ppi,
          cpu, hdd, ssd, gpu, os]],
        columns=pipe.feature_names_in_
    )

    # prediction
    prediction = np.exp(pipe.predict(query)[0])

    # display result
    st.success(f"💻 Estimated Laptop Price: ₹ {round(prediction,2)}")

