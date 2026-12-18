import streamlit as st
from predictor import predict, train
st.set_page_config(page_title="Wearable intent lab")
st.caption("WEARABLE SDK  /  OFFLINE MODEL")
st.title("Which function fits?")
st.write("Local logistic regression trained from the SDK catalog. No device commands are executed.")
command = st.text_input("Command", "Please begin my yoga session", max_chars=200)
if command:
    result = predict(command)
    if result["function"]:
        st.success(result["function"])
    else:
        st.warning("Abstained · " + result["reason"])
    st.subheader("Top matches")
    for name, score in result["ranking"]:
        st.progress(score, text=f"{name} · {score:.1%}")
    _, model = train()
    st.caption(f"{len(model.classes_)} functions · {model.coef_.nbytes/1e6:.2f} MB coefficient array · Uncalibrated model scores")
