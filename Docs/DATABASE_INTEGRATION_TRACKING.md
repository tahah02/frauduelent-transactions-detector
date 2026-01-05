# Database Integration Tracking

## Project: Replace CSV Files with SQL Server Database Connection

**Branch:** `feature/database-integration`  
**Start Date:** January 5, 2026  
**Estimated Time:** 3-4 hours

---

## Integration Goals

### **Current State:**
- **Data Source**: CSV files (`Clean.csv`, `featured_dataset.csv`)
- **Storage**: In-memory dictionaries for sessions and pending transactions
- **Limitations**: Static data, no real-time updates, not production-ready

### **Target State:**
- **Data Source**: SQL Server database (Bank of Ajman's existing database)
- **Storage**: Database tables for persistent storage
- **Benefits**: Real-time data, scalable, production-ready

---

## Database Integration Steps

### ⏳ Step 1: Database Connection Setup (45 min) - PENDING
**Objective:** Set up SQL Server connection and configuration

**Tasks:**
- [ ] Add database connection dependencies (pyodbc, sqlalchemy)
- [ ] Create database configuration in config.py
- [ ] Create database connection manager
- [ ] Add connection pooling and error handling
- [ ] Test database connectivity

**Files to Create/Update:**
- [ ] `backend/database.py` - Database connection manager
- [ ] `backend/config.py` - Add database configuration
- [ ] `requirements.txt` - Add database dependencies

---

### ⏳ Step 2: Data Service Database Integration (60 min) - PENDING
**Objective:** Replace CSV file operations with database queries

**Functions to Update:**
- [ ] `get_account_stats()` - Query customer transaction history
- [ ] `get_velocity_stats()` - Query recent transactions for velocity
- [ ] `get_beneficiary_stats()` - Query beneficiary transaction history
- [ ] `save_transaction_to_history()` - Insert into transaction log table

**Database Tables Needed:**
- [ ] `transactions` - Main transaction history
- [ ] `customers` - Customer information
- [ ] `accounts` - Account details
- [ ] `beneficiaries` - Beneficiary information
- [ ] `fraud_decisions` - Fraud detection audit log

---

### ⏳ Step 3: Persistent Storage for Sessions (30 min) - PENDING
**Objective:** Replace in-memory storage with database tables

**Tasks:**
- [ ] Create session tracking table
- [ ] Create pending transactions table
- [ ] Update SessionService to use database
- [ ] Update PendingService to use database
- [ ] Add cleanup procedures for old data

**Database Tables:**
- [ ] `session_transactions` - Real-time session tracking
- [ ] `pending_transactions` - Transactions awaiting confirmation

---

### ⏳ Step 4: Feature Engineering Database Integration (45 min) - PENDING
**Objective:** Generate features from live database data

**Tasks:**
- [ ] Update feature engineering to work with database queries
- [ ] Optimize queries for performance
- [ ] Add caching for computed features
- [ ] Update ML model training to use database data

---

### ⏳ Step 5: Testing & Validation (30 min) - PENDING
**Objective:** Ensure database integration works correctly

**Tasks:**
- [ ] Test all database operations
- [ ] Validate data consistency
- [ ] Performance testing
- [ ] Error handling validation
- [ ] Integration testing with existing API

---

## Database Schema Design

### **Core Tables:**

```sql
-- Main transaction history
CREATE TABLE transactions (
    id BIGINT IDENTITY(1,1) PRIMARY KEY,
    customer_id BIGINT NOT NULL,
    account_no BIGINT NOT NULL,
    amount DECIMAL(15,2) NOT NULL,
    transfer_type VARCHAR(10) NOT NULL,
    beneficiary_id BIGINT,
    bank_country VARCHAR(100),
    create_date DATETIME2 NOT NULL,
    channel_id VARCHAR(50),
    status VARCHAR(50) NOT NULL,
    INDEX IX_customer_account (customer_id, account_no),
    INDEX IX_create_date (create_date)
);

-- Fraud detection audit log
CREATE TABLE fraud_decisions (
    id BIGINT IDENTITY(1,1) PRIMARY KEY,
    transaction_id BIGINT,
    customer_id BIGINT NOT NULL,
    account_no BIGINT NOT NULL,
    amount DECIMAL(15,2) NOT NULL,
    decision_status VARCHAR(50) NOT NULL, -- APPROVED, AWAITING_CONFIRMATION
    risk_score DECIMAL(10,6),
    rule_flag BIT DEFAULT 0,
    ml_flag BIT DEFAULT 0,
    ae_flag BIT DEFAULT 0,
    reasons NVARCHAR(MAX), -- JSON array of reasons
    decision_time DATETIME2 NOT NULL,
    correlation_id VARCHAR(50)
);

-- Session tracking
CREATE TABLE session_transactions (
    id BIGINT IDENTITY(1,1) PRIMARY KEY,
    customer_id BIGINT NOT NULL,
    account_no BIGINT NOT NULL,
    amount DECIMAL(15,2) NOT NULL,
    transaction_time DATETIME2 NOT NULL,
    session_id VARCHAR(100),
    INDEX IX_customer_session (customer_id, account_no, transaction_time)
);

-- Pending transactions
CREATE TABLE pending_transactions (
    id BIGINT IDENTITY(1,1) PRIMARY KEY,
    txn_id VARCHAR(100) NOT NULL UNIQUE,
    customer_id BIGINT NOT NULL,
    account_no BIGINT NOT NULL,
    amount DECIMAL(15,2) NOT NULL,
    transfer_type VARCHAR(10) NOT NULL,
    beneficiary_id BIGINT,
    bank_country VARCHAR(100),
    reasons NVARCHAR(MAX), -- JSON array
    created_at DATETIME2 NOT NULL,
    expires_at DATETIME2 NOT NULL,
    status VARCHAR(50) DEFAULT 'PENDING' -- PENDING, CONFIRMED, CANCELLED, EXPIRED
);
```

---

## Configuration Changes

### **Database Connection String:**
```python
# In config.py
DATABASE_CONFIG = {
    'server': 'bank-sql-server.domain.com',
    'database': 'BankingCore',
    'username': 'fraud_detection_user',
    'password': 'secure_password',
    'driver': 'ODBC Driver 17 for SQL Server',
    'connection_timeout': 30,
    'command_timeout': 60
}
```

---

## Progress Tracking

- **Completed Steps:** 0/5
- **Current Focus:** Setting up database connection infrastructure
- **Next Milestone:** Database connectivity and basic queries working

---

## Notes

- Maintain backward compatibility with CSV files during transition
- Add comprehensive error handling for database operations
- Implement connection pooling for performance
- Add database health checks to system monitoring
- Consider read replicas for heavy analytical queries

---

**Status:** 🚀 **READY TO START DATABASE INTEGRATION**