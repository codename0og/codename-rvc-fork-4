import gradio as gr

from rvc.train.process.extract_small_model import extract_small_model


def extract_small_model_tab():
    with gr.Column():
        gr.Markdown(
            """
            # Checkpoint Extractor ⚙️
            """
        )

        with gr.Row():
            model_path_input = gr.File(
                label="1. Generator network checkpoint (.pth)",
                file_types=[".pth"],
                file_count="single",
                interactive=True,
                scale=2
            )
            model_name_input = gr.Textbox(
                label="Output Model Name",
                info="The output file will be saved as `<name>.pth`.",
                value="My_extracted_model_123",
                interactive=True,
                scale=1
            )
            output_dir_input = gr.Textbox(
                label="Output Directory",
                info="The directory where the final .pth file will be saved.",
                value="logs/EXTRACTED_SMALL_MODELS",
                interactive=True,
                scale=1
            )

        with gr.Row():
            sr_input = gr.Dropdown(
                label="Sample Rate of the model (sr)",
                choices=[32000, 40000, 48000],
                value=48000,
                type="value",
                interactive=True,
                scale=1
            )
            pitch_guidance_input = gr.Checkbox(
                label="F0-guided model",
                value=True,
                info="Check if the model was trained with pitch (F0) guidance.",
                interactive=True,
                scale=1
            )
            version_input = gr.Dropdown(
                label="Version",
                info="Select one that corresponds to your training.",
                choices=['v1', 'v2'],
                value='v2',
                interactive=True,
                scale=1
            )

        with gr.Row():
            vocoder_input = gr.Dropdown(
                label="Vocoder (new format only)",
                info="Used to build the config from the matching rvc/configs JSON.",
                choices=["HiFi-GAN", "APEX-GAN", "RefineGAN", "RingFormer_v1", "RingFormer_v2", "Wavehax"],
                value="HiFi-GAN",
                interactive=True,
                scale=1
            )
            format_input = gr.Dropdown(
                label="Output Format",
                info="New: 13-item config + vocoder_params. Legacy: old 18-item config map.",
                choices=["New", "Legacy"],
                value="New",
                interactive=True,
                scale=1
            )

        extract_button = gr.Button("Extract Small Model", variant="primary")

        output_info = gr.Textbox(
            label="Output Information",
            info="Status messages and final file path will be displayed here.",
            value="",
            max_lines=8,
            interactive=False
        )

        extract_button.click(
            fn=extract_small_model,
            inputs=[
                model_path_input,
                model_name_input,
                output_dir_input,
                sr_input,
                pitch_guidance_input,
                version_input,
                vocoder_input,
                format_input,
            ],
            outputs=[output_info],
        )


if __name__ == "__main__":
    with gr.Blocks() as demo:
        extract_small_model_tab()
