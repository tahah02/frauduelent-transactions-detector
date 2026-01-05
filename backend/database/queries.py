from typing import Dict, Any, Optional
import pandas as pd
from datetime import datetime, timedelta

from .connection import DatabaseManager, get_database_manager
from .config import DatabaseConfig


class TransactionQueries:
    
    SELECT_COLUMNS = """
        CustomerId, TransferType, FromAccountCurrency, FromAccountNo, 
        SwiftCode, ReceipentAccount, ReceipentName, Amount, Currency, 
        PurposeCode, Charges, Status, CreateDate, FlagAmount, 
        FlagCurrency, AmountInAed, BankStatus, BankName, PurposeDetails, 
        ChargesAmount, BenId, AccountType, BankCountry, ChannelId
    """
    
    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        self.db = db_manager or get_database_manager()
        self.config = DatabaseConfig()
        self.table_name = self.config.TRANSACTION_HISTORY_TABLE
    
    def _reorder_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        return df
    
    def get_customer_transactions(self, customer_id: float, account_no: float, 
                                limit: Optional[int] = None) -> pd.DataFrame:
        query = f"""
            SELECT {self.SELECT_COLUMNS}
            FROM {self.table_name}
            WHERE CustomerId = :customer_id 
            AND FromAccountNo = :account_no
            ORDER BY CreateDate DESC
        """
        
        if limit:
            query += f" OFFSET 0 ROWS FETCH NEXT {limit} ROWS ONLY"
        
        params = {
            'customer_id': customer_id,
            'account_no': account_no
        }
        
        df = self.db.execute_query(query, params)
        return self._reorder_columns(df)
    
    def get_recent_transactions(self, customer_id: float, account_no: float, 
                              hours: int = 24) -> pd.DataFrame:
        query = f"""
            SELECT {self.SELECT_COLUMNS}
            FROM {self.table_name}
            WHERE CustomerId = :customer_id 
            AND FromAccountNo = :account_no
            AND CreateDate >= :start_date
            ORDER BY CreateDate DESC
        """
        
        start_date = datetime.now() - timedelta(hours=hours)
        params = {
            'customer_id': customer_id,
            'account_no': account_no,
            'start_date': start_date
        }
        
        df = self.db.execute_query(query, params)
        return self._reorder_columns(df)
    
    def get_beneficiary_transactions(self, customer_id: float, account_no: float, 
                                   beneficiary_id: float) -> pd.DataFrame:
        query = f"""
            SELECT {self.SELECT_COLUMNS}
            FROM {self.table_name}
            WHERE CustomerId = :customer_id 
            AND FromAccountNo = :account_no
            AND BenId = :beneficiary_id
            ORDER BY CreateDate DESC
        """
        
        params = {
            'customer_id': customer_id,
            'account_no': account_no,
            'beneficiary_id': beneficiary_id
        }
        
        df = self.db.execute_query(query, params)
        return self._reorder_columns(df)
    
    def get_customer_statistics(self, customer_id: float, account_no: float, 
                              months: int = 6) -> Dict[str, Any]:
        query = f"""
            SELECT 
                COUNT(*) as transaction_count,
                AVG(CAST(Amount as FLOAT)) as avg_amount,
                STDEV(CAST(Amount as FLOAT)) as std_amount,
                MAX(CAST(Amount as FLOAT)) as max_amount,
                MIN(CAST(Amount as FLOAT)) as min_amount,
                COUNT(DISTINCT BenId) as unique_beneficiaries,
                COUNT(DISTINCT BankCountry) as unique_countries
            FROM {self.table_name}
            WHERE CustomerId = :customer_id 
            AND FromAccountNo = :account_no
            AND CreateDate >= :start_date
        """
        
        start_date = datetime.now() - timedelta(days=months * 30)
        params = {
            'customer_id': customer_id,
            'account_no': account_no,
            'start_date': start_date
        }
        
        df = self.db.execute_query(query, params)
        
        if len(df) > 0:
            return df.iloc[0].to_dict()
        else:
            return {
                'transaction_count': 0,
                'avg_amount': 0.0,
                'std_amount': 0.0,
                'max_amount': 0.0,
                'min_amount': 0.0,
                'unique_beneficiaries': 0,
                'unique_countries': 0
            }
    
    def get_velocity_data(self, customer_id: float, account_no: float, 
                         minutes: int = 60) -> pd.DataFrame:
        query = f"""
            SELECT 
                Amount,
                CreateDate
            FROM {self.table_name}
            WHERE CustomerId = :customer_id 
            AND FromAccountNo = :account_no
            AND CreateDate >= :start_time
            ORDER BY CreateDate DESC
        """
        
        start_time = datetime.now() - timedelta(minutes=minutes)
        params = {
            'customer_id': customer_id,
            'account_no': account_no,
            'start_time': start_time
        }
        
        return self.db.execute_query(query, params)
    
    def get_all_transactions_for_training(self, limit: Optional[int] = None) -> pd.DataFrame:
        query = f"""
            SELECT {self.SELECT_COLUMNS}
            FROM {self.table_name}
            ORDER BY CreateDate DESC
        """
        
        if limit:
            query += f" OFFSET 0 ROWS FETCH NEXT {limit} ROWS ONLY"
        
        df = self.db.execute_query(query)
        return self._reorder_columns(df)
    
    def get_table_summary(self) -> Dict[str, Any]:
        try:
            table_info = self.db.get_table_info(self.table_name)
            
            date_query = f"""
                SELECT 
                    MIN(CreateDate) as earliest_date,
                    MAX(CreateDate) as latest_date
                FROM {self.table_name}
            """
            date_df = self.db.execute_query(date_query)
            
            unique_query = f"""
                SELECT 
                    COUNT(DISTINCT CustomerId) as unique_customers,
                    COUNT(DISTINCT FromAccountNo) as unique_accounts,
                    COUNT(DISTINCT TransferType) as unique_transfer_types,
                    COUNT(DISTINCT BankCountry) as unique_countries
                FROM {self.table_name}
            """
            unique_df = self.db.execute_query(unique_query)
            
            return {
                'table_info': table_info,
                'date_range': date_df.iloc[0].to_dict() if len(date_df) > 0 else {},
                'unique_counts': unique_df.iloc[0].to_dict() if len(unique_df) > 0 else {}
            }
            
        except Exception as e:
            return {
                'error': str(e),
                'table_info': None,
                'date_range': {},
                'unique_counts': {}
            }