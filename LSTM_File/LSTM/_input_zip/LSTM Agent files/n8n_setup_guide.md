# n8n Workflow Setup Guide — Stock Prediction Agent

## Prerequisites

Before importing the workflow, ensure:
- n8n is running (locally or on desktop)
- FastAPI backend is running on port 8000 (`uvicorn stock_agent:api --port 8000`)
- Twilio account with WhatsApp Sandbox activated
- Your phone joined Twilio WhatsApp sandbox

---

## STEP 1: Install n8n (if not already installed)

**Option A — npm (Desktop, no Docker):**
```bash
npm install -g n8n
n8n start
```
Opens at `http://localhost:5678`

**Option B — npx (one-time run):**
```bash
npx n8n
```

---

## STEP 2: Set Up Twilio Credentials in n8n

1. Open n8n → click **Settings** (bottom left) → **Credentials**
2. Click **"+ Add Credential"**
3. Search for **"Twilio API"**
4. Fill in:
   - **Account SID**: `ACxxxxxxxxxxxx` (from Twilio console)
   - **Auth Token**: `your_auth_token`
5. Click **Save** → name it `Twilio account`

---

## STEP 3: Import the Workflow

1. In n8n, click **Workflows** (left sidebar)
2. Click **"+ Add workflow"** → **"Import from File"**
3. Select `stock_prediction_workflow.json`
4. Workflow loads with all 9 nodes pre-configured

---

## STEP 4: Configure Per-Environment Settings

### 4.1 Update the WhatsApp Recipient Number

1. Click the **"Send WhatsApp via Twilio"** node
2. Update the **"To"** field to your number:
   - Format: `whatsapp:+91XXXXXXXXXX` (include country code)
3. Verify the **"From"** field matches your Twilio sandbox number
   - Default: `whatsapp:+14155238886`
4. Link the Twilio credential created in Step 2

### 4.2 Update FastAPI URL (if needed)

1. Click **"Call LSTM Prediction API"** node
2. Check the URL:
   - If n8n runs in Docker: `http://host.docker.internal:8000/predict`
   - If n8n runs natively: `http://localhost:8000/predict`
   - If FastAPI on another machine: `http://YOUR_IP:8000/predict`

### 4.3 Customize the Watchlist

1. Click **"Set Tickers"** node
2. Edit the tickers array:
```javascript
const tickers = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'NVDA'];
// Add your own: 'INFY.NS', 'RELIANCE.NS' for Indian stocks
```

### 4.4 Adjust Schedule (Optional)

1. Click **"Schedule (Market Hours)"** node
2. Current cron: `0 9-16 * * 1-5` (every hour, 9 AM–4 PM, Mon–Fri)
3. Common alternatives:
   - Every 30 min during market: `*/30 9-16 * * 1-5`
   - Once daily at close: `0 16 * * 1-5`
   - Every 15 min: `*/15 9-16 * * 1-5`

---

## STEP 5: Test the Workflow

### 5.1 Manual Test Run
1. Click **"Execute Workflow"** (top right)
2. Watch nodes turn green as they complete
3. Check each node's output by clicking it

### 5.2 Test Single Node
1. Click **"Call LSTM Prediction API"** node
2. In the input panel, add test data:
```json
{"ticker": "AAPL"}
```
3. Click **"Test step"**
4. Verify you get back JSON with `signal`, `current_price`, `predicted_price`

### 5.3 Test WhatsApp Delivery
1. Temporarily edit **"Set Tickers"** to force a signal:
```javascript
return [{ json: { ticker: 'TSLA' } }]; // pick a volatile stock
```
2. Execute workflow → check your WhatsApp

---

## STEP 6: Activate the Workflow

1. Toggle **"Active"** switch (top right) to ON
2. Workflow now runs on the schedule automatically
3. View past runs in **"Executions"** tab

---

## Workflow Node Reference

| # | Node | Purpose |
|---|------|---------|
| 1 | Schedule Trigger | Runs workflow on cron schedule |
| 2 | Set Tickers (Code) | Defines watchlist array |
| 3 | Loop Over Tickers | Processes one ticker at a time |
| 4 | HTTP Request | Calls your FastAPI `/predict` endpoint |
| 5 | IF Condition | Routes BUY/SELL vs HOLD |
| 6 | Format Message (Code) | Builds WhatsApp message with emojis |
| 7 | Twilio WhatsApp | Sends alert |
| 8 | Log HOLD (Code) | Logs HOLD signals silently |

---

## Troubleshooting

**"Connection refused" on HTTP Request node:**
- FastAPI isn't running. Start with `uvicorn stock_agent:api --port 8000`
- If n8n is in Docker, use `http://host.docker.internal:8000`, not `localhost`

**WhatsApp message not received:**
- Rejoin Twilio sandbox by sending the join code to `+1 415 523 8886`
- Verify recipient number format: `whatsapp:+` + country code + number
- Check Twilio console → Messaging → Logs for delivery status

**Timeout on LSTM API:**
- First call trains the model (can take 1–2 min). Increase timeout to 120000 ms
- Pre-train models by calling `/train/AAPL` endpoint once

**"Signal" field undefined:**
- FastAPI returned an error. Check terminal where uvicorn runs
- Test endpoint directly: `curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"ticker":"AAPL"}'`

---

## Optional Enhancements

**Add AI Agent for reasoning** (requires n8n LangChain nodes):
- Insert an **"AI Agent"** node between IF and Format Message
- Use GPT-4 or Claude to generate contextual rationale

**Add Telegram fallback:**
- Duplicate the WhatsApp branch
- Replace Twilio node with Telegram node
- Send if Twilio fails

**Store history in Google Sheets:**
- Add a **Google Sheets "Append Row"** node after the IF
- Log every signal for later backtesting

**Add RSI/MACD indicators:**
- Extend the FastAPI `/predict` to return technical indicators
- Display them in the WhatsApp message

---

## Disclaimer

LSTM on raw close prices is a learning project, not a trading strategy. Markets react to earnings, news, sentiment, and macro events that this model cannot see. Never trade real capital based on these signals. Not financial advice.
