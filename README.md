# ANPR-viskom — License Plate Recognition

A computer-vision demo for reading license plates from images. It uses OpenCV to locate and
crop a plate, then EasyOCR to read the characters, with a Streamlit interface for trying the
pipeline interactively.

## Features

- Streamlit page for uploading a vehicle image and inspecting each processing step.
- Grayscale conversion and bilateral filtering for noise reduction.
- Canny edge detection with adjustable thresholds.
- Contour and polygon approximation with an adjustable epsilon value to find the plate
  region.
- Plate masking and cropping before OCR.
- EasyOCR recognition of the cropped plate and a visual overlay of the detected region and
  text.
- Companion Jupyter notebook (`plat.ipynb`) and an exported HTML version (`plat.html`)
  showing the same workflow, including a sample recognition result.

## Tech stack

- Python
- Streamlit
- OpenCV, NumPy, Pillow, imutils
- EasyOCR
- Matplotlib
- Jupyter Notebook

## Run the Streamlit demo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run home.py
```

Open the displayed local URL, then choose **ANPR** in the Streamlit sidebar. Upload a clear
image containing a license plate. The app shows the grayscale image, edge image, masked
plate, cropped plate, and final recognition overlay; the threshold and epsilon sliders let
you tune the detection.

EasyOCR downloads its recognition models on first use, so the first run can take a while.
CPU inference works; a GPU is optional.

## Run the notebook

```bash
jupyter notebook plat.ipynb
```

Or open [`plat.ipynb`](plat.ipynb) in Jupyter/Colab. The notebook includes the same
contour-based plate detection and EasyOCR steps, with a sample result visualisation.

## Project layout

```text
home.py           Streamlit entry point
pages/ANPR.py     Streamlit ANPR workflow
plat.ipynb        notebook version of the pipeline
plat.html         exported notebook output
003.jpg           sample vehicle image
img/color.jpg     working image written during detection
```

## Notes and limitations

- Detection is contour-based rather than a trained plate detector, so the sliders may need
  tuning for different lighting, angles, and image resolutions.
- The Streamlit page assumes a plate contour is found. Use clear, well-lit images with one
  visible plate for best results.
- The recognition model is configured for English characters.
- The current `home.py` landing page lists image-editing topics; only the ANPR page is
  implemented in this repository.
