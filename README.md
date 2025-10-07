# Energy Forecasting Project

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run

- Place your data in `data/raw/`
- Run preprocessing and feature scripts in `src/`
- Train models using `src/train.py`
- Evaluate and visualize with `src/evaluate.py` and `src/visualize.py`

---

## File Structure

- `data/`: Raw and processed data
- `notebooks/`: Jupyter notebooks for experiments
- `src/`: All main code files (data loading, models, training, etc.)