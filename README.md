# Customer Segmentation Web App

A Flask web application that segments customers from an uploaded CSV dataset using K-Means clustering.

## Overview

This project helps group customers into meaningful segments based on numeric features such as age, income, spending score, purchase frequency, or any other numeric customer data included in a CSV file.

Users can upload a dataset, choose the features to use for clustering, select the number of customer segments, preview the results, and download the segmented CSV file.

## Features

- Upload customer data as a CSV file
- Automatically detect numeric columns
- Select numeric features for segmentation
- Choose the number of customer segments
- Segment customers using K-Means clustering
- Standardize selected features before clustering
- Calculate silhouette score
- Generate PCA coordinates for 2D cluster representation
- Preview segmented customer records
- Download segmented results as a CSV file

## Technologies Used

- Python
- Flask
- pandas
- NumPy
- scikit-learn
- HTML
- CSS

## Project Structure

```text
Customer segmentation/
├── app.py
├── requirements.txt
├── README.md
├── how to open.txt
├── templates/
│   └── index.html
└── static/
    └── styles.css
```

## Installation

1. Clone the repository:

```bash
git clone <your-repository-url>
cd "Customer segmentation"
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the virtual environment:

```bash
.\.venv\Scripts\activate
```

4. Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the App

Start the Flask app:

```bash
python app.py
```

Open the app in your browser:

```text
http://127.0.0.1:5513
```

## How to Use

1. Open the app in your browser.
2. Upload a CSV file containing customer data.
3. Select at least two numeric columns for segmentation.
4. Choose the number of clusters.
5. Submit the form to generate customer segments.
6. Review the preview, cluster counts, and silhouette score.
7. Download the segmented CSV file.

## Expected Dataset

The uploaded CSV should contain customer records with at least two numeric columns. Example numeric columns include:

- Age
- Annual income
- Spending score
- Purchase frequency
- Total amount spent
- Number of orders

## Notes

- Non-numeric columns are ignored for clustering.
- Rows with missing or invalid values in the selected features are removed before segmentation.
- The number of clusters is limited between 2 and 10.

## License

This project is available for learning and portfolio use.
