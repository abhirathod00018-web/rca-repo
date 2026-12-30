# Diabetes Progression Predictor (RCA CIE 2 – Activity 1)

Multiple Linear Regression project using the built-in `scikit-learn` Diabetes dataset (442 patients, 10 standardized physiological features).

## Quick Deployment
1. **Backend (Render):**
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
2. **Frontend (GitHub Pages / Vercel):**
   - Replace `YOUR_RENDER_URL` in `index.html` with your live Render URL.
   - Enable GitHub Pages (Settings -> Pages -> `main` branch) or import into Vercel.
