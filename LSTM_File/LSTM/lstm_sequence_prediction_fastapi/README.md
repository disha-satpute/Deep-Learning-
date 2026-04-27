# LSTM-Based Sequence Prediction System (FastAPI Deployment)

This project implements a complete end-to-end **next-word sequence prediction** system using an LSTM model and deploys it via **FastAPI**.

## 1) Problem Statement

Given a seed text, predict the most likely next word(s) using an LSTM-based neural architecture.

## 2) Dataset Declaration

- **Dataset name**: Custom educational mini-corpus for language modeling
- **Source**: Created for assignment demonstration (`data/sample_corpus.txt`)
- **Description**: Sentences related to AI, LSTM, deployment, and sequence learning
- **Preprocessing**:
  - Lowercasing
  - Non-alphanumeric cleanup (except apostrophe)
  - Sequence generation via n-grams
  - Left padding to fixed maximum sequence length

## 3) LSTM Mathematical Model (Mandatory Explanation)

At time step `t`, with input `x_t`, previous hidden state `h_{t-1}`, and previous cell state `c_{t-1}`:

- **Forget Gate**  
  `f_t = sigma(W_f [h_{t-1}, x_t] + b_f)`  
  Decides what fraction of old memory to keep.

- **Input Gate**  
  `i_t = sigma(W_i [h_{t-1}, x_t] + b_i)`  
  Controls what new information should be written.

- **Candidate Cell State**  
  `c~_t = tanh(W_c [h_{t-1}, x_t] + b_c)`  
  Proposed new memory content.

- **Cell State Update**  
  `c_t = f_t * c_{t-1} + i_t * c~_t`  
  Combines retained history + new information.

- **Output Gate**  
  `o_t = sigma(W_o [h_{t-1}, x_t] + b_o)`  
  Controls visible output from memory.

- **Hidden State**  
  `h_t = o_t * tanh(c_t)`  
  Passed to the next time step and dense output layer.

**How sequence learning happens**:  
The recurrence over `t=1...T` allows information flow over many time steps. The cell state is a memory highway; gates mitigate vanishing gradients and help preserve useful long-range context for next-token prediction.

## 4) Project Structure

```text
lstm_sequence_prediction_fastapi/
├── data/sample_corpus.txt
├── artifacts/                    # generated after training
├── src/
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   └── api.py
├── tests/test_api.py
├── requirements.txt
├── ACKNOWLEDGEMENT.md
└── README.md
```

## 5) Setup and Training

1. Create environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Train model:

```bash
python -m src.train --epochs 25 --batch-size 32
```

Artifacts created:
- `artifacts/lstm_next_word.keras`
- `artifacts/tokenizer.joblib`
- `artifacts/metadata.joblib`

## 6) FastAPI Deployment

Run API:

```bash
uvicorn src.api:app --reload --port 8000
```

Open docs:
- Swagger UI: `http://127.0.0.1:8000/docs`

### Predict Endpoint

- **Method**: `POST`
- **URL**: `/predict`
- **Body example**:

```json
{
  "text": "long short term",
  "num_words": 3,
  "temperature": 0.9
}
```

### Health Endpoint

- **Method**: `GET`
- **URL**: `/health`

## 7) Testing and Validation

Run tests:

```bash
pytest -q
```

Manual validation using curl:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"text\":\"the model learns\",\"num_words\":2,\"temperature\":1.0}"
```

Evaluation indicators:
- Training/validation accuracy in `metadata.joblib`
- Plausibility of generated next words
- Endpoint response correctness and input validation handling

## 8) Rubric Alignment

- **Model + mathematics**: LSTM equations and gate-level explanation included.
- **Dataset + training**: Dataset declaration, preprocessing, and train pipeline included.
- **Deployment**: FastAPI `/predict` + `/health` endpoints with Swagger docs.
- **Agent significance**: Real-time model inference API mimics production AI service patterns.

## 9) Industry Significance

This pipeline reflects practical workflows used in production AI:
- reproducible preprocessing,
- model artifact versioning,
- API-first deployment,
- runtime validation and testing.

