# Application screenshots

The README references actual application screenshots captured locally. The documentation package intentionally does not include fabricated UI screenshots or demo records.

## Automatic capture (Windows)

1. Prepare the real dataset, train the VAE, and complete the integrated evaluation.
2. Start the application in one PowerShell terminal:

```powershell
.\start.bat
```

3. In a second terminal, open the same repository folder and run:

```powershell
.\capture_screenshots.bat
```

The helper installs the optional Playwright package if missing and uses Microsoft Edge, Chrome, or an already installed Playwright Chromium. It captures the live localhost application; it does not make language model requests or create example security records. Headless captures depend on the Streamlit application successfully loading the corpus, trained VAE, and evaluation summaries.

If necessary, run `capture_screenshots.bat --manual` to open a visible browser and capture each viewport interactively. If no compatible browser is available, install a browser through Playwright (`python -m playwright install chromium` from the activated virtual environment) or use the manual procedure below.

## Manual capture

Use the real application at http://127.0.0.1:8501. A 1600x1080 or wider browser window works well. Save cropped browser-content screenshots (PNG, without browser tabs or desktop information) using the following filenames in `docs/screenshots/`:

| File | Application view |
|---|---|
| `investigation.png` | Investigate: case selector and unusual-record review, or an investigation result |
| `evidence.png` | Evidence explorer: timeline and original evidence |
| `vae.png` | Investigate: expanded generated feature profiles panel after sampling |
| `evaluation.png` | Evaluation: integrated retrieval comparisons or the comparison chart |

The screenshots should display the real running system. If a view cannot load, fix the local app rather than creating mock results.

Review each image before publishing. Remove screenshots showing sensitive identities, private logs, tokens or organization information that should not be public. Use public, sanitized dataset records and do not upload raw data, model checkpoints, or private investigation exports.

The README uses relative image paths; commit all four PNGs with the documentation.
