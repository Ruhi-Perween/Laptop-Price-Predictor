import streamlit as st
import pickle
import numpy as np
import streamlit as st

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #EDE7F6,
        #E3F2FD
    );
}

/* Sidebar background */
section[data-testid="stSidebar"] {
    background-color: #D1C4E9;
}

/* Input text boxes */
div[data-testid="stTextInput"] input {
    background-color: #FFF0F5;
    color: #333333;
    border: 2px solid #CE93D8;
    border-radius: 10px;
}
h1 {
    background: linear-gradient(90deg, #9575CD, #42A5F5);
    color: white;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    font-size: 35px;
    font-weight: bold;
}



/* Text area */
div[data-testid="stTextArea"] textarea {
    background-color: #E8F5E9;
    border: 2px solid #81C784;
    border-radius: 10px;
}

/* Buttons */
.stButton > button {
    background-color: #9575CD;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
}

/* BLUE SELECTBOXES */

.st-key-brand_box [data-baseweb="select"] > div,
.st-key-ram_box [data-baseweb="select"] > div,
.st-key-TS_box [data-baseweb="select"] > div,
.st-key-res_box [data-baseweb="select"] > div,
.st-key-hdd_box [data-baseweb="select"] > div,
.st-key-gpu_box [data-baseweb="select"] > div {

    background-color: #E3F2FD !important;
    border: 2px solid #42A5F5 !important;
    border-radius: 10px !important;
}

/* PURPLE SELECTBOXES */

.st-key-type_box [data-baseweb="select"] > div,
.st-key-ips_box [data-baseweb="select"] > div,
.st-key-cpu_box [data-baseweb="select"] > div,
.st-key-ssd_box [data-baseweb="select"] > div,
.st-key-os_box [data-baseweb="select"] > div {

    background-color: #F3E5F5 !important;
    border: 2px solid #BA68C8 !important;
    border-radius: 10px !important;
}

/* SELECTBOX TEXT */

.st-key-brand_box [data-baseweb="select"],
.st-key-ram_box [data-baseweb="select"],
.st-key-TS_box [data-baseweb="select"],
.st-key-res_box [data-baseweb="select"],
.st-key-hdd_box [data-baseweb="select"],
.st-key-gpu_box [data-baseweb="select"],
.st-key-type_box [data-baseweb="select"],
.st-key-ips_box [data-baseweb="select"],
.st-key-cpu_box [data-baseweb="select"],
.st-key-ssd_box [data-baseweb="select"],
.st-key-os_box [data-baseweb="select"] {
    color: #333333 !important;
}

/* Hide Deploy button */
.stDeployButton {
    display: none;
}

/* Hide three-dot menu */
#MainMenu {
    visibility: hidden;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}
/* Headings */
h1, h2, h3 {
    color: #45276B;
}

</style>
""", unsafe_allow_html=True)


# import the model
pipe = pickle.load(open('pipe.pkl','rb'))
df = pickle.load(open('df.pkl','rb'))

st.title("Laptop Price Predictor")

# brand
company = st.selectbox('Brand',df['Company'].unique(),key="brand_box")

# type of laptop
type = st.selectbox('Type',df['TypeName'].unique(),key="type_box")

# Ram
ram = st.selectbox('RAM(in GB)',[2,4,6,8,12,16,24,32,64],key="ram_box")

# weight
weight = st.number_input('Weight of the Laptop',key="wt_box")

# Touchscreen
touchscreen = st.selectbox('Touchscreen',['No','Yes'],key="TS_box")

# IPS
ips = st.selectbox('IPS',['No','Yes'],key="ips_box")

# screen size
screen_size = st.slider('Scrensize in inches', 10.0, 18.0, 13.0)

# resolution
resolution = st.selectbox('Screen Resolution',['1920x1080','1366x768','1600x900','3840x2160','3200x1800','2880x1800','2560x1600','2560x1440','2304x1440'],key="res_box")

#cpu
cpu = st.selectbox('CPU',df['Cpu brand'].unique(),key="cpu_box")

hdd = st.selectbox('HDD(in GB)',[0,128,256,512,1024,2048],key="hdd_box")

ssd = st.selectbox('SSD(in GB)',[0,8,128,256,512,1024],key="ssd_box")

gpu = st.selectbox('GPU',df['Gpu brand'].unique(),key="gpu_box")

os = st.selectbox('OS',df['os'].unique(),key="os_box")

if st.button('Predict Price'):

    # query
    ppi = None
    if touchscreen == 'Yes':
        touchscreen = 1
    else:
        touchscreen = 0

    if ips == 'Yes':
        ips = 1
    else:
        ips = 0

    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])
    ppi = ((X_res**2) + (Y_res**2))**0.5/screen_size
    query = np.array([company,type,ram,weight,touchscreen,ips,ppi,cpu,hdd,ssd,gpu,os])

    query = query.reshape(1,12)
    st.title("The predicted price of this configuration is " + str(int(np.exp(pipe.predict(query)[0]))))
