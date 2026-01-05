"""
Data Service - Handles all data access operations.
Extracted from api.py to provide clean separation of data access logic.
"""

import os
import pandas as pd
from typing import Dict, Any, Optional
from datetime import datetime

from .base_service import BaseService
from backend.exceptions import (
    InvalidTransactionError, AccountNotFoundError, 
    DataValidationError, create_error_response
)
from backend.cache import (
    get_cached_account_stats, set_cached_account_stats,
    get_cached_beneficiary_stats, set_cached_beneficiary_stats,
    velocity_tracker
)


class DataService(BaseService):
    def __init__(self):
        super().__init__('data')
        self.df_features: Optional[pd.DataFrame] = None
        self._load_feature_data()
    
    def _load_feature_data(self) -> None:
        try:
            self.df_features = pd.read_csv(self.config.FEATURED_CSV_PATH)
            self.logger.info(f"Loaded {len(self.df_features)} feature records")
        except Exception as e:
            self.logger.error(f"Failed to load feature data: {e}")
            self.df_features = pd.DataFrame()
    
    def get_account_stats(self, customer_id: float, account_no: float) -> Dict[str, Any]:
        operation = f"get_account_stats({customer_id}, {account_no})"
        self.log_operation_start(operation)
        
        try:
            # Input validation
            if customer_id <= 0:
                raise InvalidTransactionError(
                    "Invalid customer ID",
                    error_code="INVALID_TRANSACTION",
                    context={'customer_id': customer_id}
                )
            
            if account_no <= 0:
                raise InvalidTransactionError(
                    "Invalid account number",
                    error_code="INVALID_TRANSACTION", 
                    context={'account_no': account_no}
                )
            
            # Try cache first
            cached_stats = get_cached_account_stats(customer_id, account_no)
            if cached_stats is not None:
                self.logger.debug(f"Cache hit for account {customer_id}/{account_no}")
                self.log_operation_success(operation, "cached")
                return cached_stats
            
            # Check if data is available
            if self.df_features.empty:
                self.logger.warning("Feature data not available, using defaults")
                return self._get_default_account_stats()
            
            # Query account data
            account_data = self.df_features[
                (self.df_features['CustomerId'] == customer_id) & 
                (self.df_features['FromAccountNo'] == account_no)
            ]
            
            if account_data.empty:
                raise AccountNotFoundError(
                    f"Account not found: Customer {customer_id}, Account {account_no}",
                    error_code="ACCOUNT_NOT_FOUND",
                    context={'customer_id': customer_id, 'account_no': account_no}
                )
            
            # Extract statistics from latest record
            latest_record = account_data.iloc[-1]
            
            stats = {
                'user_avg_amount': latest_record.get('user_avg_amount', 0),
                'user_std_amount': latest_record.get('user_std_amount', 0),
                'user_max_amount': latest_record.get('user_max_amount', 0),
                'user_txn_frequency': latest_record.get('user_txn_frequency', 0),
                'intl_ratio': latest_record.get('intl_ratio', 0),
                'user_high_risk_txn_ratio': latest_record.get('user_high_risk_txn_ratio', 0),
                'user_multiple_accounts_flag': latest_record.get('user_multiple_accounts_flag', 0),
                'cross_account_transfer_ratio': latest_record.get('cross_account_transfer_ratio', 0),
                'rolling_std': latest_record.get('rolling_std', 0),
                'transaction_velocity': latest_record.get('transaction_velocity', 1),
                'current_month_spending': latest_record.get('current_month_spending', 0),
            }
            
            # Cache the result
            set_cached_account_stats(customer_id, account_no, stats)
            self.logger.debug(f"Account stats cached for {customer_id}/{account_no}")
            
            self.log_operation_success(operation, stats)
            return stats
            
        except (InvalidTransactionError, AccountNotFoundError) as e:
            self.log_operation_error(operation, e)
            raise e
        except Exception as e:
            self.logger.error(f"Unexpected error getting account stats: {e}")
            # Return default stats as fallback
            return self._get_default_account_stats()
    
    def _get_default_account_stats(self) -> Dict[str, Any]:
        return {
            'user_avg_amount': 1000,
            'user_std_amount': 500,
            'user_max_amount': 5000,
            'user_txn_frequency': 10,
            'intl_ratio': 0.1,
            'user_high_risk_txn_ratio': 0.2,
            'user_multiple_accounts_flag': 0,
            'cross_account_transfer_ratio': 0.1,
            'rolling_std': 300,
            'transaction_velocity': 1,
            'current_month_spending': 2000,
        }
    
    def get_velocity_stats(self, customer_id: float, account_no: float) -> Dict[str, Any]:
        operation = f"get_velocity_stats({customer_id}, {account_no})"
        self.log_operation_start(operation)
        
        try:
            # Get historical data from CSV (if available)
            historical_data = {'txn_count_10min': 0, 'txn_count_1hour': 0, 'txn_count_30s': 0}
            
            if not self.df_features.empty:
                account_historical = self.df_features[
                    (self.df_features['CustomerId'] == customer_id) & 
                    (self.df_features['FromAccountNo'] == account_no)
                ]
                
                if not account_historical.empty:
                    latest_record = account_historical.iloc[-1]
                    historical_data = {
                        'txn_count_10min': latest_record.get('txn_count_10min', 0),
                        'txn_count_1hour': latest_record.get('txn_count_1hour', 0),
                        'txn_count_30s': latest_record.get('txn_count_30s', 0),
                    }

            # Get real-time session data from velocity tracker
            session_stats = velocity_tracker.get_velocity_stats(customer_id, account_no)
            
            # Combine historical and session data
            result = {
                'txn_count_30s': session_stats['txn_count_30s'],
                'txn_count_10min': session_stats['txn_count_10min'],
                'txn_count_1hour': session_stats['txn_count_1hour'],
                'time_since_last': session_stats['time_since_last'],
                'session_spending': session_stats['session_spending'],
            }
            
            self.log_operation_success(operation, result)
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                'txn_count_30s': 1, 'txn_count_10min': 1, 'txn_count_1hour': 1,
                'time_since_last': 3600, 'session_spending': 0
            })
    
    def get_beneficiary_stats(self, ben_id: Optional[float]) -> Dict[str, Any]:
        operation = f"get_beneficiary_stats({ben_id})"
        self.log_operation_start(operation)
        
        try:
            # Handle null/invalid beneficiary IDs
            if ben_id is None or ben_id <= 0:
                default_stats = {
                    'is_new_beneficiary': 1, 
                    'beneficiary_txn_count_30d': 0, 
                    'beneficiary_risk_score': 0.5
                }
                self.log_operation_success(operation, "default_for_invalid_id")
                return default_stats
            
            # Try cache first
            cached_stats = get_cached_beneficiary_stats(ben_id)
            if cached_stats is not None:
                self.logger.debug(f"Cache hit for beneficiary {ben_id}")
                self.log_operation_success(operation, "cached")
                return cached_stats
            
            # Query from data
            if self.df_features.empty:
                stats = {
                    'is_new_beneficiary': 1, 
                    'beneficiary_txn_count_30d': 0, 
                    'beneficiary_risk_score': 0.5
                }
            else:
                beneficiary_data = self.df_features[self.df_features['BenId'] == ben_id]
                
                if beneficiary_data.empty:
                    stats = {
                        'is_new_beneficiary': 1, 
                        'beneficiary_txn_count_30d': 0, 
                        'beneficiary_risk_score': 0.5
                    }
                else:
                    latest_record = beneficiary_data.iloc[-1]
                    stats = {
                        'is_new_beneficiary': 0,
                        'beneficiary_txn_count_30d': latest_record.get('beneficiary_txn_count_30d', 0),
                        'beneficiary_risk_score': latest_record.get('beneficiary_risk_score', 0.5),
                    }
            
            # Cache the result
            set_cached_beneficiary_stats(ben_id, stats)
            self.logger.debug(f"Beneficiary stats cached for {ben_id}")
            
            self.log_operation_success(operation, stats)
            return stats
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                'is_new_beneficiary': 1, 
                'beneficiary_txn_count_30d': 0, 
                'beneficiary_risk_score': 0.5
            })
    
    def save_transaction_to_history(self, customer_id: float, account_no: float, 
                                  amount: float, transfer_type: str, status: str) -> None:
        operation = f"save_transaction_to_history({customer_id}, {account_no}, {amount}, {transfer_type}, {status})"
        self.log_operation_start(operation)
        
        try:
            history_file = self.config.TRANSACTION_HISTORY_PATH
            now = datetime.now()

            # Create file with headers if it doesn't exist
            if not os.path.exists(history_file):
                with open(history_file, 'w') as f:
                    f.write('CustomerID,AccountNo,Amount,Type,Status,Timestamp\n')
            
            # Append transaction
            with open(history_file, 'a') as f:
                f.write(f'{customer_id},{account_no},{amount},{transfer_type},{status},{now}\n')
            
            self.log_operation_success(operation)
            
        except Exception as e:
            self.log_operation_error(operation, e)
            # Don't raise error for history logging failures
    
    def add_transaction_to_session(self, customer_id: float, account_no: float, amount: float) -> None:
        operation = f"add_transaction_to_session({customer_id}, {account_no}, {amount})"
        self.log_operation_start(operation)
        
        try:
            velocity_tracker.add_transaction(customer_id, account_no, amount)
            self.logger.debug(f"Added transaction to velocity tracker: {customer_id}/{account_no}, amount: {amount}")
            self.log_operation_success(operation)
            
        except Exception as e:
            self.log_operation_error(operation, e)
            # Don't raise error for session tracking failures
    
    def get_account_limits(self, customer_id: float, account_no: float) -> Dict[str, Any]:
        operation = f"get_account_limits({customer_id}, {account_no})"
        self.log_operation_start(operation)
        
        try:
            from backend.rule_engine import calculate_all_limits
            
            # Get user statistics
            user_stats = self.get_account_stats(customer_id, account_no)
            
            # Get session velocity for current spending
            velocity_stats = self.get_velocity_stats(customer_id, account_no)
            
            # Calculate limits for all transfer types
            limits = calculate_all_limits(
                user_stats['user_avg_amount'],
                user_stats['user_std_amount']
            )
            
            # Calculate current spending (CSV + session)
            current_spending = user_stats['current_month_spending'] + velocity_stats['session_spending']
            
            # Calculate remaining amounts
            remaining = {}
            for transfer_type, limit in limits.items():
                remaining[transfer_type] = {
                    "limit": round(limit, 2),
                    "remaining": round(max(0, limit - current_spending), 2)
                }
            
            result = {
                "customer_id": customer_id,
                "account_no": account_no,
                "current_month_spending": round(current_spending, 2),
                "csv_spending": round(user_stats['current_month_spending'], 2),
                "session_spending": round(velocity_stats['session_spending'], 2),
                "user_avg_amount": round(user_stats['user_avg_amount'], 2),
                "user_std_amount": round(user_stats['user_std_amount'], 2),
                "limits_by_transfer_type": remaining
            }
            
            self.log_operation_success(operation, result)
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "error": "Unable to calculate limits",
                "customer_id": customer_id,
                "account_no": account_no
            })