"""
Session Service - Handles session and velocity tracking.
Extracted from api.py to provide clean separation of session management logic.
"""

from typing import Dict, Any
from backend.cache import velocity_tracker, cleanup_all_caches
from .base_service import BaseService


class SessionService(BaseService):
    """
    Service for handling session management including:
    - Session velocity tracking
    - Transaction counting and statistics
    - Session cleanup and maintenance
    - Real-time session monitoring
    """
    
    def __init__(self):
        super().__init__('session')
        
        # Legacy session storage (kept for compatibility)
        # Note: Most session functionality now handled by velocity_tracker in cache.py
        self.session_transactions: Dict[tuple, list] = {}
    
    def get_session_stats(self, customer_id: float, account_no: float) -> Dict[str, Any]:
        """
        Get comprehensive session statistics for an account.
        
        Args:
            customer_id: Customer identifier
            account_no: Account number
            
        Returns:
            Dictionary containing session statistics
        """
        operation = f"get_session_stats({customer_id}, {account_no})"
        self.log_operation_start(operation)
        
        try:
            # Get velocity statistics from the efficient tracker
            velocity_stats = velocity_tracker.get_velocity_stats(customer_id, account_no)
            
            result = {
                "customer_id": customer_id,
                "account_no": account_no,
                "total_transactions_in_session": velocity_stats['txn_count_1hour'],
                "txn_count_30s": velocity_stats['txn_count_30s'],
                "txn_count_10min": velocity_stats['txn_count_10min'],
                "txn_count_1hour": velocity_stats['txn_count_1hour'],
                "session_spending": velocity_stats['session_spending'],
                "time_since_last": velocity_stats['time_since_last']
            }
            
            self.log_operation_success(operation, {
                'total_txns': result['total_transactions_in_session'],
                'session_spending': result['session_spending']
            })
            
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "customer_id": customer_id,
                "account_no": account_no,
                "total_transactions_in_session": 0,
                "txn_count_30s": 0,
                "txn_count_10min": 0,
                "txn_count_1hour": 0,
                "session_spending": 0,
                "time_since_last": 3600
            })
    
    def add_transaction_to_session(self, customer_id: float, account_no: float, amount: float) -> None:
        """
        Add a transaction to the session tracking system.
        
        Args:
            customer_id: Customer identifier
            account_no: Account number
            amount: Transaction amount
        """
        operation = f"add_transaction_to_session({customer_id}, {account_no}, {amount})"
        self.log_operation_start(operation)
        
        try:
            # Add to velocity tracker (primary session tracking)
            velocity_tracker.add_transaction(customer_id, account_no, amount)
            
            # Also maintain legacy session storage for compatibility
            key = (customer_id, account_no)
            if key not in self.session_transactions:
                self.session_transactions[key] = []
            
            self.session_transactions[key].append({
                'amount': amount,
                'timestamp': velocity_tracker._data.get(key, {})
            })
            
            self.logger.debug(f"Transaction added to session: {customer_id}/{account_no}, amount: {amount}")
            self.log_operation_success(operation)
            
        except Exception as e:
            self.log_operation_error(operation, e)
            # Don't raise error for session tracking failures
    
    def clear_session_data(self) -> Dict[str, Any]:
        """
        Clear all session data and caches.
        
        Returns:
            Dictionary containing cleanup statistics
        """
        operation = "clear_session_data"
        self.log_operation_start(operation)
        
        try:
            # Clear legacy session storage
            session_count = len(self.session_transactions)
            self.session_transactions.clear()
            
            # Clear all caches (includes velocity tracker)
            cleanup_stats = cleanup_all_caches()
            
            result = {
                "status": "cleared",
                "message": "Session and cache data cleared",
                "legacy_sessions_cleared": session_count,
                "cleanup_stats": cleanup_stats
            }
            
            self.logger.info("All session and cache data cleared")
            self.log_operation_success(operation, result)
            
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "status": "error",
                "message": "Failed to clear session data",
                "legacy_sessions_cleared": 0,
                "cleanup_stats": {}
            })
    
    def get_session_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics for all active sessions.
        
        Returns:
            Dictionary containing session summary statistics
        """
        operation = "get_session_summary"
        self.log_operation_start(operation)
        
        try:
            # Get velocity tracker statistics
            velocity_accounts = len(velocity_tracker._data) if hasattr(velocity_tracker, '_data') else 0
            
            # Get legacy session statistics
            legacy_accounts = len(self.session_transactions)
            total_legacy_txns = sum(len(txns) for txns in self.session_transactions.values())
            
            result = {
                "active_velocity_accounts": velocity_accounts,
                "legacy_session_accounts": legacy_accounts,
                "total_legacy_transactions": total_legacy_txns,
                "session_tracking_method": "velocity_tracker (primary) + legacy (compatibility)"
            }
            
            self.log_operation_success(operation, result)
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "active_velocity_accounts": 0,
                "legacy_session_accounts": 0,
                "total_legacy_transactions": 0,
                "session_tracking_method": "error"
            })
    
    def cleanup_old_sessions(self) -> Dict[str, int]:
        """
        Clean up old session data and perform maintenance.
        
        Returns:
            Dictionary containing cleanup statistics
        """
        operation = "cleanup_old_sessions"
        self.log_operation_start(operation)
        
        try:
            # Clean up velocity tracker data
            velocity_cleaned = velocity_tracker.cleanup_old_data()
            
            # Clean up legacy session data (keep only recent sessions)
            # For simplicity, we'll clear all legacy data since velocity_tracker is primary
            legacy_cleared = len(self.session_transactions)
            self.session_transactions.clear()
            
            result = {
                "velocity_buckets_cleaned": velocity_cleaned,
                "legacy_sessions_cleared": legacy_cleared
            }
            
            if velocity_cleaned > 0 or legacy_cleared > 0:
                self.logger.info(f"Session cleanup: {velocity_cleaned} velocity buckets, {legacy_cleared} legacy sessions")
            
            self.log_operation_success(operation, result)
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "velocity_buckets_cleaned": 0,
                "legacy_sessions_cleared": 0
            })
    
    def get_velocity_health_check(self) -> Dict[str, Any]:
        """
        Perform health check on velocity tracking system.
        
        Returns:
            Dictionary containing velocity tracker health information
        """
        operation = "get_velocity_health_check"
        self.log_operation_start(operation)
        
        try:
            # Check velocity tracker status
            has_velocity_data = hasattr(velocity_tracker, '_data')
            velocity_accounts = len(velocity_tracker._data) if has_velocity_data else 0
            
            # Calculate total buckets across all accounts
            total_buckets = 0
            if has_velocity_data:
                for account_data in velocity_tracker._data.values():
                    total_buckets += len(account_data)
            
            # Determine health status
            if not has_velocity_data:
                status = "error"
                message = "Velocity tracker not properly initialized"
            elif velocity_accounts == 0:
                status = "idle"
                message = "No active sessions"
            else:
                status = "healthy"
                message = f"Tracking {velocity_accounts} accounts with {total_buckets} data buckets"
            
            result = {
                "status": status,
                "message": message,
                "active_accounts": velocity_accounts,
                "total_data_buckets": total_buckets,
                "bucket_size_seconds": velocity_tracker.bucket_size,
                "cleanup_hours": 2  # From velocity tracker configuration
            }
            
            self.log_operation_success(operation, result)
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "status": "error",
                "message": f"Health check failed: {str(e)}",
                "active_accounts": 0,
                "total_data_buckets": 0,
                "bucket_size_seconds": 30,
                "cleanup_hours": 2
            })
    
    def get_account_session_details(self, customer_id: float, account_no: float) -> Dict[str, Any]:
        """
        Get detailed session information for a specific account.
        
        Args:
            customer_id: Customer identifier
            account_no: Account number
            
        Returns:
            Dictionary containing detailed session information
        """
        operation = f"get_account_session_details({customer_id}, {account_no})"
        self.log_operation_start(operation)
        
        try:
            # Get basic session stats
            session_stats = self.get_session_stats(customer_id, account_no)
            
            # Get velocity tracker raw data (if available)
            key = (customer_id, account_no)
            has_velocity_data = (hasattr(velocity_tracker, '_data') and 
                               key in velocity_tracker._data)
            
            velocity_buckets = 0
            if has_velocity_data:
                velocity_buckets = len(velocity_tracker._data[key])
            
            # Get legacy session data
            legacy_transactions = len(self.session_transactions.get(key, []))
            
            result = {
                **session_stats,
                "session_details": {
                    "has_velocity_data": has_velocity_data,
                    "velocity_buckets": velocity_buckets,
                    "legacy_transactions": legacy_transactions,
                    "primary_tracking": "velocity_tracker"
                }
            }
            
            self.log_operation_success(operation, {
                'has_data': has_velocity_data,
                'buckets': velocity_buckets
            })
            
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "customer_id": customer_id,
                "account_no": account_no,
                "error": "Failed to get session details"
            })