import gradio as gr, joblib, os
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
def predict(text):
    return model.predict(vectorizer.transform([text]))[0]
demo = gr.Interface(predict, "text", "text")
demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
