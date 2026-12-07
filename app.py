import joblib
import gradio as gr

vectorizer = joblib.load("vectorizer.pkl")
model = joblib.load("model.pkl")

def predict(Headline):
    X_emb = vectorizer.transform([Headline])
    pred = model.predict(X_emb)
    return pred[0]

iface = gr.Interface(fn=predict, inputs="text", outputs="text")
iface.launch(server_name=("0.0.0.0"))
