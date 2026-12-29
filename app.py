"""Streamlit entry point. Never cache patient inputs or predictions."""
import base64
import streamlit as st
from force import force_svg
from predict import EXAMPLE, LEVELS, NAMES, THRESHOLD, describe, load_model, predict

st.set_page_config(page_title="CLNM prediction in older patients with DTC", layout="centered")
st.markdown("""
<style>
.block-container{max-width:960px;padding-top:3.3rem;padding-bottom:3rem}
[data-testid="stWidgetLabel"] p{font-weight:600;font-size:1.02rem}
h1{letter-spacing:-.035em;line-height:1.16}
.kicker{font-weight:650;color:#ab1941;font-size:.85rem;letter-spacing:.08em}
.readout{font-size:1.13rem;color:#30323f;font-style:italic}
.readout strong{font-size:1.7rem;font-style:normal;white-space:nowrap}
.plot{display:block;width:100%;height:auto}
.plot.mobile{display:none}
@media(max-width:660px){.plot.mobile{display:block}.plot.desktop{display:none}h1{font-size:1.85rem}}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def booster():
    return load_model()

def clear():
    st.session_state.pop("result",None)

def reset():
    clear()
    for i,default in enumerate(EXAMPLE):
        st.session_state[f"field_{i}"]=LEVELS[i][default] if i in LEVELS else default

st.markdown('<div class="kicker">DTC &nbsp; / &nbsp; RESEARCH CALCULATOR</div>', unsafe_allow_html=True)
st.title("A Prediction Model for CLNM in Older Patients with DTC")
st.write("Cervical lymph node metastasis (CLNM) in differentiated thyroid cancer (DTC).")
st.caption("Ages 60–90 years · Seven-predictor XGBoost model · Example values prefilled")
st.info("Research use only. Inputs are processed on the server. Use simulated or de-identified examples only.")
if "field_0" not in st.session_state:
    reset()

row = [None]*7
for i in (4,2,1,5,3,6,0):
    k=f"field_{i}"
    if i in LEVELS:
        label = NAMES[i] + (" (6th edition)" if i==6 else "")
        value=st.selectbox(label,LEVELS[i],key=k,on_change=clear)
        row[i]=LEVELS[i].index(value)
    elif i==0:
        row[i]=st.number_input("Age (years)", min_value=60,max_value=90,step=1,key=k,on_change=clear)
    else:
        row[i]=st.number_input("Tumor size (cm)",min_value=0.1,max_value=50.1,step=0.1,
                               format="%.2f",key=k,on_change=clear)
left,right=st.columns([1,2])
clicked=left.button("Predict",type="primary",width="stretch")
right.button("Reset example",on_click=reset)
if clicked:
    clear()
    try:
        p,base,phi=predict(booster(),[row])
        st.session_state.result=(tuple(row),float(p[0]),float(base[0]),phi[0].tolist())
    except ValueError as exc:
        st.error(str(exc))

result=st.session_state.get("result")
if result and result[0]==tuple(row):
    _,p,b,shap=result
    st.divider()
    st.markdown(f'<div class="readout">Predicted probability of CLNM &nbsp;<strong>{p:.3%}</strong></div>',unsafe_allow_html=True)
    st.caption(("At or above" if p>=THRESHOLD else "Below")+f" the model threshold of {THRESHOLD:.3%}.")
    values=describe(row)
    svg=force_svg(p,b,shap,values)
    small=force_svg(p,b,shap,values,compact=True)
    def image(code,name):
        src=base64.b64encode(code.encode()).decode("ascii")
        return f'<img class="plot {name}" alt="SHAP force plot, predicted CLNM probability {p:.3%}" src="data:image/svg+xml;base64,{src}">'
    st.subheader("SHAP force plot")
    st.markdown(image(svg,"desktop")+image(small,"mobile"),unsafe_allow_html=True)
    st.caption("Red raises the prediction and blue lowers it. Segment widths represent absolute SHAP values in log-odds. The axis shows the corresponding probabilities.")
    with st.expander("View all seven contributions"):
        order=sorted(range(7),key=lambda j:-abs(shap[j]))
        lines=["| Predictor | Value | SHAP (log-odds) |","|:---|:---|---:|"]
        lines.extend(f"| {NAMES[j]} | {values[j]} | {shap[j]:+.3f} |" for j in order)
        st.markdown("\n".join(lines))
        st.caption(f"Base log-odds {b:.3f} · Predicted log-odds {b+sum(shap):.3f}")
    st.download_button("Download force plot (SVG)",svg.encode("utf-8"),
                       file_name="CLNM-SHAP.svg",mime="image/svg+xml")
st.divider()
st.caption("Outcome definition. The study used regional lymph node positivity as a proxy for CLNM. Central and lateral cervical nodes were not distinguished.")
st.caption("Exploratory internal evaluation only. Do not use it for diagnosis or treatment decisions.")

