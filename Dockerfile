FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src

# Run the full pipeline: data -> train -> predict -> UI
CMD bash -c "python src/data/prepare_ipl_data.py && python src/train_model.py && python src/predict_ipl_2027.py --simulations 5000 && streamlit run src/ui/app.py --server.port=8501 --server.address=0.0.0.0"
