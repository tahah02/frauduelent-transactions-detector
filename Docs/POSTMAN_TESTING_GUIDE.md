# Postman Testing Guide for Refactored Fraud Detection API

## 🚀 Starting the Server

**Step 1: Start the API Server**
```bash
# In your terminal, navigate to the project directory and run:
cd frauduelent-transactions-detector
python -m uvicorn backend.api:app --host 0.0.0.0 --port 8000 --reload
```

**Expected Output:**
```
INFO:     Will watch for changes in these directories: ['/path/to/project']
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Started reloader process [xxxxx] using WatchFiles
INFO:     Started server process [xxxxx]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

**Base URL:** `http://localhost:8000`

---

## 🧪 Testing Endpoints with Postman

### **1. Health Check (GET)**
**Endpoint:** `GET http://localhost:8000/health`

**Expected Response:**
```json
{
  "status": "healthy",
  "models_loaded": "3/3",
  "message": "All systems operational"
}
```

---

### **2. Detailed System Health (GET)**
**Endpoint:** `GET http://localhost:8000/api/v1/system/health`

**Expected Response:**
```json
{
  "overall_status": "healthy",
  "message": "All systems operational",
  "startup_completed": true,
  "models_available": {
    "isolation_forest": true,
    "autoencoder": true,
    "feature_data": true
  },
  "models_loaded_count": "3/3",
  "cache_statistics": {...},
  "background_tasks": {...}
}
```

---

### **3. Transaction Analysis (POST) - Main Endpoint**
**Endpoint:** `POST http://localhost:8000/api/v1/transaction/analyze`

**Headers:**
```
Content-Type: application/json
```

**Request Body (JSON):**
```json
{
  "customer_id": 1001.0,
  "account_no": 4001.0,
  "amount": 1000.0,
  "transfer_type": "L",
  "ben_id": 2001.0,
  "bank_country": "UAE"
}
```

**Expected Response:**
```json
{
  "status": "APPROVED" or "AWAITING_USER_CONFIRMATION",
  "message": "Transaction is safe to process" or "Unusual activity detected...",
  "txn_id": null or "1001.0_4001.0_20260105123456789",
  "risk_score": -0.045,
  "risk_interpretation": "Normal behavior - transaction pattern is consistent...",
  "threshold": 2500.0,
  "transfer_type": "L",
  "applied_limit": 2500.0,
  "reasons": [],
  "flags": {
    "rule_flag": false,
    "ml_flag": false,
    "ae_flag": false
  }
}
```

---

### **4. Account Limits (GET)**
**Endpoint:** `GET http://localhost:8000/api/v1/account/limits/1001.0/4001.0`

**Expected Response:**
```json
{
  "customer_id": 1001.0,
  "account_no": 4001.0,
  "current_month_spending": 0.0,
  "csv_spending": 0.0,
  "session_spending": 0.0,
  "user_avg_amount": 1000.0,
  "user_std_amount": 500.0,
  "limits_by_transfer_type": {
    "S": {"limit": 3000.0, "remaining": 3000.0},
    "Q": {"limit": 3250.0, "remaining": 3250.0},
    "L": {"limit": 2500.0, "remaining": 2500.0},
    "I": {"limit": 2750.0, "remaining": 2750.0},
    "O": {"limit": 3000.0, "remaining": 3000.0}
  }
}
```

---

### **5. Session Statistics (GET)**
**Endpoint:** `GET http://localhost:8000/api/v1/session/stats/1001.0/4001.0`

**Expected Response:**
```json
{
  "customer_id": 1001.0,
  "account_no": 4001.0,
  "total_transactions_in_session": 0,
  "txn_count_30s": 0,
  "txn_count_10min": 0,
  "txn_count_1hour": 0,
  "session_spending": 0.0,
  "time_since_last": 3600
}
```

---

### **6. Pending Transactions (GET)**
**Endpoint:** `GET http://localhost:8000/api/v1/pending/all`

**Expected Response:**
```json
{
  "total_pending": 0,
  "message": "Transactions awaiting user confirmation...",
  "pending_transactions": []
}
```

---

### **7. Cache Statistics (GET)**
**Endpoint:** `GET http://localhost:8000/api/v1/system/cache/stats`

**Expected Response:**
```json
{
  "cache_statistics": {
    "account_cache": {
      "size": 0,
      "max_size": 1000,
      "hits": 0,
      "misses": 0,
      "hit_rate": 0,
      "total_requests": 0
    },
    "beneficiary_cache": {...},
    "velocity_tracker_accounts": 0
  },
  "message": "Cache statistics retrieved successfully"
}
```

---

## 🔄 Testing Workflow

### **Complete Transaction Flow Test:**

1. **Start with Health Check**
   - `GET /health` → Should return "healthy"

2. **Analyze a Transaction**
   - `POST /api/v1/transaction/analyze` with sample data
   - Note the `status` and `txn_id` in response

3. **Check Session Stats**
   - `GET /api/v1/session/stats/{customer_id}/{account_no}`
   - Should show updated transaction counts

4. **Check Account Limits**
   - `GET /api/v1/account/limits/{customer_id}/{account_no}`
   - Should show updated spending amounts

5. **If Transaction was Flagged (status = "AWAITING_USER_CONFIRMATION"):**
   - `GET /api/v1/pending/all` → Should show the pending transaction
   - `POST /api/v1/pending/confirm/{customer_id}/{account_no}/{txn_id}` → Confirm it
   - `GET /api/v1/pending/all` → Should be empty now

---

## 🧪 Test Scenarios

### **Scenario 1: Normal Transaction (Should be APPROVED)**
```json
{
  "customer_id": 1001.0,
  "account_no": 4001.0,
  "amount": 500.0,
  "transfer_type": "O",
  "ben_id": 2001.0,
  "bank_country": "UAE"
}
```

### **Scenario 2: High Amount Transaction (Might be Flagged)**
```json
{
  "customer_id": 1001.0,
  "account_no": 4001.0,
  "amount": 50000.0,
  "transfer_type": "S",
  "ben_id": 2001.0,
  "bank_country": "USA"
}
```

### **Scenario 3: Foreign Transfer (Higher Risk)**
```json
{
  "customer_id": 1001.0,
  "account_no": 4001.0,
  "amount": 10000.0,
  "transfer_type": "S",
  "ben_id": 2001.0,
  "bank_country": "USA"
}
```

---

## 🔍 What to Look For

### **Successful Responses:**
- ✅ **Status Code**: 200 OK
- ✅ **Response Time**: < 2 seconds for transaction analysis
- ✅ **Headers**: Should include `X-Correlation-ID`
- ✅ **JSON Structure**: Matches expected format

### **Error Handling:**
- ❌ **Invalid Amount**: Try amount = -100 → Should get 400 error
- ❌ **Missing Fields**: Remove required fields → Should get validation error
- ❌ **Invalid Customer ID**: Try customer_id = 0 → Should get 400 error

### **Performance:**
- 📊 **Transaction Analysis**: Should complete in < 2 seconds
- 📊 **Health Checks**: Should be instant (< 100ms)
- 📊 **Cache Operations**: Should be very fast (< 50ms)

---

## 🚨 Troubleshooting

### **Server Won't Start:**
- Check if port 8000 is already in use
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check for Python path issues

### **500 Internal Server Error:**
- Check server logs in terminal
- Verify model files exist in `models/` directory
- Check data files exist in `data/` directory

### **404 Not Found:**
- Verify endpoint URL is correct
- Check if server is running on correct port
- Ensure base URL is `http://localhost:8000`

### **Slow Response Times:**
- First request might be slower (model loading)
- Subsequent requests should be faster (caching)
- Check system resources (CPU/Memory)

---

## 🎯 Success Criteria

Your refactored API is working correctly if:
- ✅ Health check returns "healthy" status
- ✅ Transaction analysis completes successfully
- ✅ All endpoints return proper JSON responses
- ✅ Error handling works for invalid inputs
- ✅ Session tracking updates correctly
- ✅ Cache statistics show activity
- ✅ Pending transaction workflow functions

**Happy Testing! 🚀**