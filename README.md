# F1 Gulf GP Performance Predictor

This project predicts the winner of the **Qatar Grand Prix** and **Abu Dhabi Grand Prix** using machine learning. It specifically compares the performance of **Red Bull Racing** (Max Verstappen) and **McLaren** (Lando Norris/Oscar Piastri) at these tracks.

## Features

-   **Targeted Prediction**: Focuses exclusively on Qatar and Abu Dhabi GPs.
-   **Data Source**: Uses `fastf1` to fetch real-time telemetry and timing data.
-   **Machine Learning**: Utilizes a Gradient Boosting Classifier to predict team performance.
-   **Historical Data**: Trains on data from 2021 to 2025 to capture recent form and track characteristics.

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/utsav1122/f1-gulf-gp-performance-predictor.git
    cd f1-gulf-gp-performance-predictor
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Run the predictor script:

```bash
python f1_constructor_predictor.py
```

## How it Works

1.  **Data Collection**: Fetches lap times, sector times, speed data, and weather conditions for Qatar and Abu Dhabi GPs from 2021-2025.
2.  **Feature Engineering**: Calculates average lap times, consistency (std dev), top speeds, and relative performance metrics.
3.  **Model Training**: Trains a Gradient Boosting model to identify the "Best Team" based on historical performance.
4.  **Prediction**: Predicts the probability of Red Bull or McLaren winning at the target tracks.

## License

[MIT](LICENSE)
# f1-gulf-gp-performance-predictor
