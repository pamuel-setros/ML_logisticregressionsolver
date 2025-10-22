# ML_logisticregressionsolver

This workspace contains a small web tool to perform logistic regression on 2D points.

Files at the repository root (open with VS Code Live Server):

- `index.html` - main UI
- `styles.css` - styling
- `script.js` - CSV parsing, training, and plotting
- `sample.csv` - small sample dataset

How to use

1. Install the Live Server extension in VS Code.
2. Open this workspace and start Live Server on `index.html` (it must be opened from the root -- no containing folder).
3. Upload a CSV file with rows `x,y,label` (label 0 or 1) or click the provided sample CSV link.
4. Adjust learning rate and epochs, then click Train. Click on the canvas to add new points (toggle class with the checkbox).

Notes

- The page normalizes input X and Y before training for numeric stability.
- Training uses simple batch gradient descent with a sigmoid activation.
- This is a minimal educational tool; for production or large datasets, use established ML libraries.

Enjoy!
# ML_logisticregressionsolver