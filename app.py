"""Local Gradio interface for the Plant Doctor classifier."""

import gradio as gr

from inference import CONFIDENCE_THRESHOLD, TOP_K, load_model, predict_image

model = load_model()


def display_label(name):
    crop, _, condition = name.partition("___")
    return f"{crop} · {condition.replace('_', ' ').capitalize()}"


def diagnose_plant(image):
    if not image:
        return "Upload a leaf image first.", {}
    try:
        result = predict_image(image, model)
    except (FileNotFoundError, ValueError, OSError):
        return "Could not read this image. Try a JPEG or PNG file.", {}
    scores = {
        display_label(item["class_name"]): item["confidence"] / 100
        for item in result["top_k_predictions"]
    }
    best = display_label(result["predicted_class"])
    message = f"### {best}\n\nModel score **{result['confidence']:.2f}%**"
    if result["confidence"] / 100 < CONFIDENCE_THRESHOLD:
        message += "\n\n**Low confidence.** Try a clearer photo and ask a specialist to review the leaf."
    return message, scores


with gr.Blocks(title="Plant Doctor") as demo:
    gr.Markdown(
        "# Plant Doctor\n"
        "Upload a single **tomato, potato or pepper** leaf to compare its three most likely conditions."
    )
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                label="Leaf photo", type="filepath", height=340, sources=["upload"]
            )
            with gr.Row():
                predict_button = gr.Button("Classify leaf", variant="primary")
                clear_button = gr.Button("Clear")
        with gr.Column():
            diagnosis_output = gr.Markdown()
            top_k_output = gr.Label(label="Top predictions", num_top_classes=TOP_K)
            gr.Markdown(
                f"Scores below **{CONFIDENCE_THRESHOLD:.0%}** trigger a review warning. "
                f"The model always chooses from {len(model.class_names)} classes, even for unsupported images."
            )
    gr.Markdown(
        "**Educational use only.** Lighting and background can change predictions. "
        "Confirm the diagnosis with an agricultural specialist before making treatment decisions."
    )
    predict_button.click(diagnose_plant, image_input, [diagnosis_output, top_k_output])
    clear_button.click(
        lambda: (None, "", None), outputs=[image_input, diagnosis_output, top_k_output]
    )
if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="emerald"))
