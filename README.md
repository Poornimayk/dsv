# Machine Health Monitor

A local Streamlit web app for the supplied predictive maintenance models. It accepts machine sensor readings, estimates failure risk, and displays likely failure mechanisms.

## Run locally

Install Python 3.10 or newer, then from this project folder run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the environment with `.venv\\Scripts\\activate` instead. Streamlit prints a local address (usually `http://localhost:8501`) to open in a browser. The app reads the saved models from `models/`.

If loading a saved model fails because it was created with a different scikit-learn version, install the training dependencies and regenerate the models with:

```bash
python -m src.train
```

The app runs on the user's computer; it does not create a public website link. A separate hosting service is needed for a link accessible to other people.
