# Demo app

Streamlit front-end for the microscopy U-Net, deployed at https://nuclei-segmentation-unet.streamlit.app/
Weights: https://huggingface.co/muhamedkhaleed/nuclei-unet

Run it locally from the repository root:

```sh
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

`examples_data.py` holds the two bundled BBBC039 test-field examples (image + ground-truth mask) as base64.
