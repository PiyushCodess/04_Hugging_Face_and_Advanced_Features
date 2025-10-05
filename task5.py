import gradio as gr
from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

def generate_text(prompt):
    output = generator(prompt, max_length=100, num_return_sequences=1)
    return output[0]["generated_text"]

iface = gr.Interface(fn=generate_text, inputs="text", outputs="text", title="Text Generator")

iface.launch()
