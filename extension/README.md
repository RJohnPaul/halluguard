# Hallucination Check Extension

This Chrome extension adds a popup to quickly assess ChatGPT responses using a lightweight heuristic.

## Install (Developer mode)

1. Open Chrome and go to `chrome://extensions`.
2. Enable **Developer mode**.
3. Click **Load unpacked**.
4. Select the `extension/` folder from this repository.

## How it works

- **Analyze latest response**: Extracts the most recent assistant response from the current ChatGPT tab.
- **Analyze selection**: Uses your highlighted text on the page.
- **Auto-check on click**: Runs the latest analysis whenever you switch to the tab.

## Limitations

- Heuristic-only, not a verified checker.
- DOM selectors on chatgpt.com may change.
- For stronger checks, wire the extension to the local API.
