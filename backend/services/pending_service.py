from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from fastapi import HTTPException

from .base_service import BaseService
from .data_service import DataService


class PendingService(BaseService):
    def __init__(self, data_service: DataService = None):
        super().__init__('pending')
        self.data_service = data_service or DataService()
        
        # In-memory storage for pending transactions
        # Key: (customer_id, account_no), Value: List of pending transactions
        self.pending_transactions: Dict[tuple, List[Dict]] = {}
    
    def add_to_pending(self, customer_id: float, account_no: float, amount: float,
                      transfer_type: str, ben_id: Optional[float], bank_country: str, 
                      reasons: List[str]) -> str:
        operation = f"add_to_pending({customer_id}, {account_no}, {amount})"
        self.log_operation_start(operation, {
            'transfer_type': transfer_type,
            'reasons_count': len(reasons)
        })
        
        try:
            key = (customer_id, account_no)
            now = datetime.now()
            
            # Initialize pending list for this account if not exists
            if key not in self.pending_transactions:
                self.pending_transactions[key] = []
            
            # Generate unique transaction ID
            txn_id = f"{customer_id}_{account_no}_{now.strftime('%Y%m%d%H%M%S%f')}"
            
            # Create pending transaction record
            pending_txn = {
                'txn_id': txn_id,
                'amount': amount,
                'transfer_type': transfer_type,
                'ben_id': ben_id,
                'bank_country': bank_country,
                'reasons': reasons,
                'timestamp': now
            }
            
            # Add to pending queue
            self.pending_transactions[key].append(pending_txn)
            
            self.logger.info(f"Transaction {txn_id} added to pending queue with {len(reasons)} reasons")
            self.log_operation_success(operation, {'txn_id': txn_id})
            
            return txn_id
            
        except Exception as e:
            return self.handle_service_error(operation, e)
    
    def get_pending_transactions(self, customer_id: float, account_no: float) -> Dict[str, Any]:
        operation = f"get_pending_transactions({customer_id}, {account_no})"
        self.log_operation_start(operation)
        
        try:
            key = (customer_id, account_no)
            pending = self.pending_transactions.get(key, [])
            
            # Clean up expired transactions (older than 2 hours)
            self._cleanup_expired_transactions(key)
            
            result = {
                "customer_id": customer_id,
                "account_no": account_no,
                "pending_count": len(pending),
                "pending_transactions": [
                    {
                        "txn_id": t['txn_id'],
                        "amount": t['amount'],
                        "transfer_type": t['transfer_type'],
                        "reasons": t['reasons'],
                        "timestamp": t['timestamp'].isoformat()
                    }
                    for t in pending
                ]
            }
            
            self.log_operation_success(operation, {'count': len(pending)})
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "customer_id": customer_id,
                "account_no": account_no,
                "pending_count": 0,
                "pending_transactions": []
            })
    
    def get_all_pending_transactions(self) -> Dict[str, Any]:
        operation = "get_all_pending_transactions"
        self.log_operation_start(operation)
        
        try:
            all_pending = []
            
            # Collect all pending transactions
            for (customer_id, account_no), txns in self.pending_transactions.items():
                for t in txns:
                    all_pending.append({
                        "customer_id": customer_id,
                        "account_no": account_no,
                        "txn_id": t['txn_id'],
                        "amount": t['amount'],
                        "transfer_type": t['transfer_type'],
                        "bank_country": t.get('bank_country', 'Unknown'),
                        "reasons": t['reasons'],
                        "timestamp": t['timestamp'].isoformat()
                    })
            
            # Sort by timestamp (newest first)
            all_pending.sort(key=lambda x: x['timestamp'], reverse=True)
            
            result = {
                "total_pending": len(all_pending),
                "message": "Transactions awaiting user confirmation. Users confirm via /confirm or /cancel endpoints.",
                "pending_transactions": all_pending
            }
            
            self.log_operation_success(operation, {'total_count': len(all_pending)})
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "total_pending": 0,
                "message": "Error retrieving pending transactions",
                "pending_transactions": []
            })
    
    def confirm_pending_transaction(self, customer_id: float, account_no: float, txn_id: str) -> Dict[str, Any]:
        operation = f"confirm_pending_transaction({customer_id}, {account_no}, {txn_id})"
        self.log_operation_start(operation)
        
        try:
            key = (customer_id, account_no)
            
            # Check if account has pending transactions
            if key not in self.pending_transactions:
                raise HTTPException(
                    status_code=404, 
                    detail="No pending transactions for this account"
                )
            
            # Find the specific transaction
            txn = None
            for t in self.pending_transactions[key]:
                if t['txn_id'] == txn_id:
                    txn = t
                    break
            
            if txn is None:
                raise HTTPException(
                    status_code=404, 
                    detail="Transaction not found"
                )
            
            # Remove from pending list
            self.pending_transactions[key] = [
                t for t in self.pending_transactions[key] 
                if t['txn_id'] != txn_id
            ]
            
            # Add to session tracking (transaction is now approved)
            self.data_service.add_transaction_to_session(
                customer_id, account_no, txn['amount']
            )
            
            # Update transaction history
            self.data_service.save_transaction_to_history(
                customer_id, account_no, txn['amount'], 
                txn['transfer_type'], "User Confirmed"
            )
            
            result = {
                "status": "confirmed",
                "message": f"Transaction {txn_id} confirmed and processed",
                "amount": txn['amount'],
                "transfer_type": txn['transfer_type']
            }
            
            self.logger.info(f"Transaction {txn_id} confirmed by user")
            self.log_operation_success(operation, result)
            
            return result
            
        except HTTPException as e:
            self.log_operation_error(operation, e)
            raise e
        except Exception as e:
            self.log_operation_error(operation, e)
            raise HTTPException(
                status_code=500,
                detail=f"Error confirming transaction: {str(e)}"
            )
    
    def cancel_pending_transaction(self, customer_id: float, account_no: float, txn_id: str) -> Dict[str, Any]:
        operation = f"cancel_pending_transaction({customer_id}, {account_no}, {txn_id})"
        self.log_operation_start(operation)
        
        try:
            key = (customer_id, account_no)
            
            # Check if account has pending transactions
            if key not in self.pending_transactions:
                raise HTTPException(
                    status_code=404, 
                    detail="No pending transactions for this account"
                )
            
            # Find the specific transaction
            txn = None
            for t in self.pending_transactions[key]:
                if t['txn_id'] == txn_id:
                    txn = t
                    break
            
            if txn is None:
                raise HTTPException(
                    status_code=404, 
                    detail="Transaction not found"
                )
            
            # Remove from pending list
            self.pending_transactions[key] = [
                t for t in self.pending_transactions[key] 
                if t['txn_id'] != txn_id
            ]
            
            # Update transaction history
            self.data_service.save_transaction_to_history(
                customer_id, account_no, txn['amount'], 
                txn['transfer_type'], "User Cancelled"
            )
            
            result = {
                "status": "cancelled",
                "message": f"Transaction {txn_id} has been cancelled",
                "amount": txn['amount'],
                "transfer_type": txn['transfer_type'],
                "warning": "If you did not initiate this transaction, please secure your account immediately."
            }
            
            self.logger.info(f"Transaction {txn_id} cancelled by user")
            self.log_operation_success(operation, result)
            
            return result
            
        except HTTPException as e:
            self.log_operation_error(operation, e)
            raise e
        except Exception as e:
            self.log_operation_error(operation, e)
            raise HTTPException(
                status_code=500,
                detail=f"Error cancelling transaction: {str(e)}"
            )
    
    def _cleanup_expired_transactions(self, key: Optional[tuple] = None) -> int:
        try:
            timeout_hours = self.config.PENDING_TRANSACTION_TIMEOUT_HOURS
            cutoff_time = datetime.now() - timedelta(hours=timeout_hours)
            cleaned_count = 0
            
            if key:
                # Clean specific account
                if key in self.pending_transactions:
                    original_count = len(self.pending_transactions[key])
                    self.pending_transactions[key] = [
                        t for t in self.pending_transactions[key]
                        if t['timestamp'] > cutoff_time
                    ]
                    cleaned_count = original_count - len(self.pending_transactions[key])
            else:
                # Clean all accounts
                for account_key in list(self.pending_transactions.keys()):
                    original_count = len(self.pending_transactions[account_key])
                    self.pending_transactions[account_key] = [
                        t for t in self.pending_transactions[account_key]
                        if t['timestamp'] > cutoff_time
                    ]
                    cleaned_count += original_count - len(self.pending_transactions[account_key])
                    
                    # Remove empty account entries
                    if not self.pending_transactions[account_key]:
                        del self.pending_transactions[account_key]
            
            if cleaned_count > 0:
                self.logger.info(f"Cleaned up {cleaned_count} expired pending transactions")
            
            return cleaned_count
            
        except Exception as e:
            self.logger.error(f"Error cleaning up expired transactions: {e}")
            return 0
    
    def cleanup_all_expired(self) -> Dict[str, int]:
        operation = "cleanup_all_expired"
        self.log_operation_start(operation)
        
        try:
            cleaned_count = self._cleanup_expired_transactions()
            
            result = {"pending_expired": cleaned_count}
            self.log_operation_success(operation, result)
            
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {"pending_expired": 0})
    
    def get_pending_stats(self) -> Dict[str, Any]:
        try:
            total_accounts = len(self.pending_transactions)
            total_transactions = sum(len(txns) for txns in self.pending_transactions.values())
            
            # Calculate age distribution
            now = datetime.now()
            age_buckets = {"< 1h": 0, "1-2h": 0, "> 2h": 0}
            
            for txns in self.pending_transactions.values():
                for txn in txns:
                    age_hours = (now - txn['timestamp']).total_seconds() / 3600
                    if age_hours < 1:
                        age_buckets["< 1h"] += 1
                    elif age_hours < 2:
                        age_buckets["1-2h"] += 1
                    else:
                        age_buckets["> 2h"] += 1
            
            return {
                "total_accounts_with_pending": total_accounts,
                "total_pending_transactions": total_transactions,
                "age_distribution": age_buckets
            }
            
        except Exception as e:
            self.logger.error(f"Error getting pending stats: {e}")
            return {
                "total_accounts_with_pending": 0,
                "total_pending_transactions": 0,
                "age_distribution": {"< 1h": 0, "1-2h": 0, "> 2h": 0}
            }