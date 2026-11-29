# Document Scanner

Turns a phone photo of a document into a flat, clean scan: it finds the page outline, corrects the perspective, removes the desk around the page and boosts the contrast. It runs fully in the browser with OpenCV.js, so photos are never uploaded, and a tested Python version of the same pipeline is included for batch use.

## Live Demo

https://mq-document-scanner.netlify.app/

## Tech Stack

HTML, CSS, JavaScript, OpenCV.js, jsPDF, Python, OpenCV, NumPy, pytest, Netlify

## Getting Started

```bash
git clone https://github.com/Qasim00760/document-scanner.git
cd document-scanner
```

Web app: serve the `web` folder and open http://localhost:8000.

```bash
python -m http.server 8000 --directory web
```

Python pipeline and tests:

```bash
pip install -r requirements.txt
python scripts/scan_image.py samples/input.jpg -o scanned.png --detection outline.png
pytest
```

The tests use generated photos of a printed page on a dark desk with known corners, so detection accuracy is measured exactly. A photo with no visible page edges falls back to enhancing the full image.

## Environment Variables

None. The project does not use API keys or secrets. `.env.example` is included and explains this.

## Screenshots

![Original photo, detected page outline and the flattened scan](docs/screenshots/app.png)

## Project Structure

```
web/index.html   browser app deployed on Netlify
docscan/         Python pipeline: detect, order corners, warp, clean, enhance
scripts/         command line scanner and sample builder
tests/           pytest suite
samples/         example input and outputs
docs/            screenshots and figures
```
