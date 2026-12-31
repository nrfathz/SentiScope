import gradio as gr

def greet(name):
    return f"Hello, {name}! Welcome to SentiScope."

demo = gr.Interface(
    fn=greet,
    inputs=gr.Textbox(label="Enter your name"),
    outputs=gr.Textbox(label="Message"),
    title="SentiScope",
    description="My first Gradio website"
)

demo.launch()