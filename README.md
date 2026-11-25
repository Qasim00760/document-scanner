# Document Scanner

Turns a phone photo of a document into a flat, clean scan. The page outline is
found automatically, the perspective is corrected, the desk around the page is
removed, and the contrast is boosted for reading or printing.

**Live demo:** https://mq-document-scanner.netlify.app/

The web app runs entirely in the browser with OpenCV.js, so images are never
uploaded to a server. The same pipeline is also implemented in Python
(`docscan/`) with tests, for batch use and to check the method.

![Detection, enhanced scan and black and white scan](docs/images/pipeline.jpg)

## How it works

| Step | What happens | OpenCV calls |
|---|---|---|
| 1. Find the page | Grayscale, resize to 500 px high, blur, Canny edges, dilate, then take the largest convex 4-point contour covering at least 5% of the image | `GaussianBlur`, `Canny`, `dilate`, `findContours`, `approxPolyDP` |
| 2. Order corners | Top-left has the smallest x+y, bottom-right the largest; top-right the smallest y-x, bottom-left the largest. This stays correct when the page is rotated | |
| 3. Flatten | Four-point perspective transform to a rectangle sized from the longest opposite edges, then a thin edge trim | `getPerspectiveTransform`, `warpPerspective` |
| 4. Remove background | Dark regions that touch the image border become white; dark text and figures inside the page are kept | `connectedComponents` |
| 5. Enhance | CLAHE contrast boost and bilateral denoise, optional Otsu black and white | `createCLAHE`, `bilateralFilter`, `threshold` |

If no page outline is found, the full image is enhanced instead and the app
reports "No corners".

## Web app features

- Drag and drop or browse for a JPG, PNG or BMP photo
- Original, detection and result panels side by side
- Color (enhanced) or black and white output, brightness and contrast sliders
- Rotate by 90 or 180 degrees
- Download as PNG, JPEG or PDF (jsPDF), or copy to the clipboard

## Project structure

```
document-scanner/
├── web/index.html          # browser app (HTML, CSS, OpenCV.js, jsPDF), deployed on Netlify
├── docscan/
│   ├── core.py             # Python pipeline: detect, order, warp, clean, enhance
│   └── synthetic.py        # realistic test photos with known page corners
├── scripts/
│   ├── scan_image.py       # command-line scanner
│   └── make_samples.py     # builds samples/ and the README figure
├── tests/test_core.py      # pytest suite
├── samples/                # example input and outputs
├── docs/images/            # README figure
├── netlify.toml            # publishes web/
└── requirements.txt
```

## Run it

Web app: open `web/index.html` in a browser (it loads OpenCV.js from the CDN).

Python:

```bash
pip install -r requirements.txt
python scripts/scan_image.py samples/input.jpg -o scanned.png --detection outline.png
python scripts/scan_image.py samples/input.jpg -o scanned_bw.png --bw
pytest
```

## Testing

The tests use generated photos of a printed page on a dark desk, with uneven
lighting and sensor noise. Because the true corners are known, detection can be
measured exactly:

- page corners are found within 1.5% of the image diagonal on five different photos
- a page rotated 40 degrees is still detected with correctly ordered corners
- the scan matches a warp from the true corners within 3% in size
- black and white output is binary, has no desk left at the borders, and keeps the text
- dark blocks inside the page survive background removal
- a photo with no page falls back to enhancing the full image
- grayscale and RGBA inputs work

## Limitations

- Detection needs the four page edges to be visible and in contrast with the background. A white page on a white table, or a page with a corner cut off by the frame, falls back to the full image.
- The output size comes from the edge lengths in the photo, so a page shot at a steep angle comes out slightly shorter or wider than the true paper ratio. Fixing this exactly needs the camera's focal length.
- Curved or folded pages are flattened only along their four corners; there is no dewarping of bends.

## Tech stack

Python, OpenCV, NumPy, pytest, HTML, CSS, JavaScript, OpenCV.js, jsPDF, Netlify
