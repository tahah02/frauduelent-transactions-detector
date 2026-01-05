import time
from datetime import datetime
from typing import Dict, Any, Optional
from pydantic import BaseModel

from .base_service import BaseService
from .data_service import DataService
from backend.hybrid_decision import make_decision
from backend.rule_engine import calculate_threshold
from backend.exceptions import (
    InvalidTransactionError, AccountNotFoundError,
    create_error_response
)
from backend.logging_config import (
    log_transaction_start, log_transaction_result
)


class TransactionRequest(BaseModel):
    customer_id: float
    account_no: float
    amount: float
    transfer_type: str
    ben_id: Optional[float] = None
    bank_country: Optional[str] = "UAE"


class TransactionResponse(BaseModel):
    status: str
    message: str
    txn_id: Optional[str] = None  
    risk_score: float
    risk_interpretation: str  
    threshold: float
    transfer_type: str  
    applied_limit: float  
    reasons: list
    flags: dict


class TransactionService(BaseService): 
    def __init__(self, data_service: DataService = None, pending_service = None):
        super().__init__('transaction')
        self.data_service = data_service or DataService()
        self.pending_service = pending_service  # Will be injected later
        
        # These will be injected by the system service
        self.model = None
        self.features = None
        self.scaler = None
        self.autoencoder = None
    
    def set_models(self, model, features, scaler, autoencoder):
        self.model = model
        self.features = features
        self.scaler = scaler
        self.autoencoder = autoencoder
        self.logger.info("ML models set for transaction service")
    
    def analyze_transaction(self, request: TransactionRequest) -> TransactionResponse:
        operation = f"analyze_transaction({request.customer_id}, {request.account_no}, {request.amount})"
        self.log_operation_start(operation, {
            'amount': request.amount,
            'transfer_type': request.transfer_type,
            'bank_country': request.bank_country
        })
        
        try:
            # Log transaction start for audit trail
            log_transaction_start(
                request.customer_id, request.account_no, 
                request.amount, request.transfer_type
            )
            
            # Step 1: Input Validation
            self._validate_transaction_input(request)
            
            # Step 2: Gather Data
            transaction_data = self._gather_transaction_data(request)
            
            # Step 3: Feature Engineering
            transaction_features = self._build_transaction_features(request, transaction_data)
            
            # Step 4: Fraud Decision
            fraud_result = self._make_fraud_decision(transaction_features, transaction_data['account_stats'])
            
            # Step 5: Process Result
            response = self._process_fraud_result(request, fraud_result, transaction_data)
            
            # Step 6: Log Result
            log_transaction_result(
                response.status, 
                response.risk_score, 
                response.reasons
            )
            
            self.log_operation_success(operation, {
                'status': response.status,
                'risk_score': response.risk_score,
                'reasons_count': len(response.reasons)
            })
            
            return response
            
        except (InvalidTransactionError, AccountNotFoundError) as e:
            self.log_operation_error(operation, e)
            raise e
        except Exception as e:
            self.log_operation_error(operation, e)
            raise Exception(f"Transaction analysis failed: {str(e)}")
    
    def _validate_transaction_input(self, request: TransactionRequest) -> None:
        if request.amount <= self.config.MIN_TRANSACTION_AMOUNT:
            self.logger.warning(f"Invalid amount: {request.amount}")
            raise InvalidTransactionError(
                "Transaction amount must be positive",
                error_code="INVALID_TRANSACTION",
                context={'amount': request.amount}
            )
        
        if request.amount > self.config.MAX_TRANSACTION_AMOUNT:
            self.logger.warning(f"Amount exceeds limit: {request.amount}")
            raise InvalidTransactionError(
                "Transaction amount exceeds maximum limit",
                error_code="INVALID_TRANSACTION",
                context={
                    'amount': request.amount, 
                    'limit': self.config.MAX_TRANSACTION_AMOUNT
                }
            )
    
    def _gather_transaction_data(self, request: TransactionRequest) -> Dict[str, Any]:
        try:
            # Get account statistics
            account_stats = self.data_service.get_account_stats(
                request.customer_id, request.account_no
            )
            self.logger.debug(f"Account stats retrieved for {request.customer_id}/{request.account_no}")
            
        except AccountNotFoundError:
            self.logger.warning(f"Unknown account: {request.customer_id}/{request.account_no}, using defaults")
            account_stats = self.data_service._get_default_account_stats()
        
        # Get velocity statistics
        velocity_stats = self.data_service.get_velocity_stats(
            request.customer_id, request.account_no
        )
        self.logger.debug(f"Velocity stats: {velocity_stats['txn_count_10min']} txns in 10min")
        
        # Update current month spending with session spending
        account_stats['current_month_spending'] = (
            account_stats.get('current_month_spending', 0) + 
            velocity_stats['session_spending']
        )
        
        # Get beneficiary statistics
        beneficiary_stats = self.data_service.get_beneficiary_stats(request.ben_id)
        
        # Geographic analysis
        is_geo_anomaly = 0 if self.config.is_local_country(request.bank_country) else 1
        if is_geo_anomaly:
            self.logger.info(f"Foreign country detected: {request.bank_country}")
        
        return {
            'account_stats': account_stats,
            'velocity_stats': velocity_stats,
            'beneficiary_stats': beneficiary_stats,
            'geo_anomaly_flag': is_geo_anomaly
        }
    
    def _build_transaction_features(self, request: TransactionRequest, 
                                  transaction_data: Dict[str, Any]) -> Dict[str, Any]:
        velocity_stats = transaction_data['velocity_stats']
        beneficiary_stats = transaction_data['beneficiary_stats']
        
        # Build time features
        current_datetime = datetime.now()
        
        # Combine all features
        features = {
            # Basic transaction features
            'amount': request.amount,
            'transfer_type': request.transfer_type.upper(),
            
            # Velocity features (incremented by 1 for current transaction)
            'txn_count_10min': velocity_stats['txn_count_10min'] + 1,
            'txn_count_1hour': velocity_stats['txn_count_1hour'] + 1,
            'txn_count_30s': velocity_stats.get('txn_count_30s', 0) + 1,
            'time_since_last': velocity_stats['time_since_last'],
            
            # Time features
            'hour': current_datetime.hour,
            'day_of_week': current_datetime.weekday(),
            'is_weekend': 1 if current_datetime.weekday() >= 5 else 0,
            'is_night': 1 if current_datetime.hour < 6 or current_datetime.hour >= 22 else 0,
            
            # Channel and geographic features
            'channel_encoded': 0,  # Default channel
            'geo_anomaly_flag': transaction_data['geo_anomaly_flag'],
            
            # Beneficiary features
            **beneficiary_stats,
        }
        
        self.logger.debug(f"Built {len(features)} features for transaction analysis")
        return features
    
    def _make_fraud_decision(self, transaction_features: Dict[str, Any], 
                           account_stats: Dict[str, Any]) -> Dict[str, Any]:
        try:
            decision_start_time = time.time()
            
            # Call hybrid decision system (Rules + ML + Autoencoder)
            fraud_result = make_decision(
                transaction_features, 
                account_stats, 
                self.model, 
                self.features, 
                self.autoencoder, 
                self.scaler
            )
            
            decision_time = (time.time() - decision_start_time) * 1000
            self.logger.debug(f"Fraud decision completed in {decision_time:.2f}ms")
            
            return fraud_result
            
        except Exception as e:
            self.logger.error(f"Error in fraud decision: {e}")
            
            # Fallback to rule-based decision only
            self.logger.info("Falling back to rule-engine only")
            return self._fallback_rule_decision(transaction_features, account_stats)
    
    def _fallback_rule_decision(self, transaction_features: Dict[str, Any], 
                              account_stats: Dict[str, Any]) -> Dict[str, Any]:
        from backend.rule_engine import check_rule_violation
        
        rule_violated, reasons, threshold = check_rule_violation(
            amount=transaction_features['amount'],
            user_avg=account_stats.get('user_avg_amount', 0),
            user_std=account_stats.get('user_std_amount', 0),
            transfer_type=transaction_features['transfer_type'],
            txn_count_10min=transaction_features['txn_count_10min'],
            txn_count_1hour=transaction_features['txn_count_1hour'],
            monthly_spending=account_stats.get('current_month_spending', 0)
        )
        
        return {
            'is_fraud': rule_violated,
            'reasons': reasons,
            'risk_score': 0.5 if rule_violated else 0.0,
            'threshold': threshold,
            'ml_flag': False,
            'ae_flag': False
        }
    
    def _process_fraud_result(self, request: TransactionRequest, 
                            fraud_result: Dict[str, Any],
                            transaction_data: Dict[str, Any]) -> TransactionResponse:
        account_stats = transaction_data['account_stats']
        
        # Determine transaction status and message
        if fraud_result['is_fraud']:
            status = "AWAITING_USER_CONFIRMATION"
            message = "Unusual activity detected. Please confirm this transaction."
            
            # Add to pending transactions (will be handled by PendingService later)
            txn_id = self._generate_transaction_id(request)
            
            # Save to history as awaiting confirmation
            self.data_service.save_transaction_to_history(
                request.customer_id, request.account_no, request.amount,
                request.transfer_type.upper(), "Awaiting Confirmation"
            )
            
            self.logger.info(f"Transaction flagged for confirmation: {len(fraud_result['reasons'])} reasons")
            
        else:
            status = "APPROVED"
            message = "Transaction is safe to process"
            txn_id = None
            
            # Add to session tracking
            self.data_service.add_transaction_to_session(
                request.customer_id, request.account_no, request.amount
            )
            
            # Save to history as approved
            self.data_service.save_transaction_to_history(
                request.customer_id, request.account_no, request.amount,
                request.transfer_type.upper(), "Approved"
            )
            
            self.logger.info("Transaction approved")
        
        # Calculate applied limit
        applied_limit = calculate_threshold(
            account_stats['user_avg_amount'], 
            account_stats['user_std_amount'], 
            request.transfer_type.upper()
        )
        
        # Generate risk interpretation
        risk_score = fraud_result.get('risk_score', 0.0)
        risk_interpretation = self._generate_risk_interpretation(risk_score)
        
        return TransactionResponse(
            status=status,
            message=message,
            txn_id=txn_id,
            risk_score=risk_score,
            risk_interpretation=risk_interpretation,
            threshold=fraud_result.get('threshold', applied_limit),
            transfer_type=request.transfer_type.upper(),
            applied_limit=round(applied_limit, 2),
            reasons=fraud_result.get('reasons', []),
            flags={
                'rule_flag': len([r for r in fraud_result.get('reasons', []) 
                               if 'Velocity' in r or 'spending' in r]) > 0,
                'ml_flag': fraud_result.get('ml_flag', False),
                'ae_flag': fraud_result.get('ae_flag', False),
            }
        )
    
    def _generate_transaction_id(self, request: TransactionRequest) -> str:
        now = datetime.now()
        return f"{request.customer_id}_{request.account_no}_{now.strftime('%Y%m%d%H%M%S%f')}"
    
    def _generate_risk_interpretation(self, risk_score: float) -> str:
        if risk_score < 0:
            return "Normal behavior - transaction pattern is consistent with user history"
        elif risk_score < 0.5:
            return "Slightly unusual - minor deviation from typical behavior"
        elif risk_score < 1.0:
            return "Moderately unusual - noticeable deviation from typical behavior"
        else:
            return "Highly unusual - significant anomaly detected in transaction pattern"