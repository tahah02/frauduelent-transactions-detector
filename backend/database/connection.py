import pyodbc
import pandas as pd
import logging
from typing import Optional, Dict, Any, List
from contextlib import contextmanager
from sqlalchemy import create_engine, text
from sqlalchemy.pool import QueuePool

from .config import DatabaseConfig, get_database_config


logger = logging.getLogger(__name__)


class DatabaseManager:
    
    def __init__(self, config: Optional[DatabaseConfig] = None):
        self.config = config or get_database_config()
        self._engine = None
        self._connection_string = self.config.get_connection_string()
        self._sqlalchemy_url = self.config.get_sqlalchemy_url()
        
    def _get_engine(self):
        if self._engine is None:
            try:
                self._engine = create_engine(
                    self._sqlalchemy_url,
                    poolclass=QueuePool,
                    pool_size=self.config.POOL_SIZE,
                    max_overflow=self.config.MAX_OVERFLOW,
                    pool_recycle=self.config.POOL_RECYCLE,
                    echo=False
                )
                logger.info("SQLAlchemy engine created successfully")
            except Exception as e:
                logger.error(f"Failed to create SQLAlchemy engine: {e}")
                raise
        return self._engine
    
    def test_connection(self) -> Dict[str, Any]:
        try:
            engine = self._get_engine()
            with engine.connect() as conn:
                result = conn.execute(text("SELECT 1 as test_value"))
                test_value = result.fetchone()[0]
                
                if test_value == 1:
                    logger.info("Database connection test successful")
                    return {
                        'success': True,
                        'message': 'Database connection successful',
                        'server': self.config.SERVER,
                        'database': self.config.DATABASE
                    }
                else:
                    return {
                        'success': False,
                        'message': 'Connection test failed - unexpected result'
                    }
                    
        except Exception as e:
            logger.error(f"Database connection test failed: {e}")
            return {
                'success': False,
                'message': f'Connection failed: {str(e)}',
                'error': str(e)
            }
    
    @contextmanager
    def get_connection(self):
        engine = self._get_engine()
        connection = None
        try:
            connection = engine.connect()
            yield connection
        except Exception as e:
            logger.error(f"Database operation failed: {e}")
            if connection:
                connection.rollback()
            raise
        finally:
            if connection:
                connection.close()
    
    def execute_query(self, query: str, params: Optional[Dict] = None) -> pd.DataFrame:
        try:
            engine = self._get_engine()
            
            if params:
                df = pd.read_sql(text(query), engine, params=params)
            else:
                df = pd.read_sql(text(query), engine)
                
            logger.info(f"Query executed successfully, returned {len(df)} rows")
            return df
            
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            logger.error(f"Query: {query}")
            if params:
                logger.error(f"Params: {params}")
            raise
    
    def execute_scalar(self, query: str, params: Optional[Dict] = None) -> Any:
        try:
            with self.get_connection() as conn:
                if params:
                    result = conn.execute(text(query), params)
                else:
                    result = conn.execute(text(query))
                
                value = result.fetchone()
                return value[0] if value else None
                
        except Exception as e:
            logger.error(f"Scalar query execution failed: {e}")
            raise
    
    def get_table_info(self, table_name: str) -> Dict[str, Any]:
        try:
            columns_query = """
                SELECT 
                    COLUMN_NAME,
                    DATA_TYPE,
                    IS_NULLABLE,
                    COLUMN_DEFAULT
                FROM INFORMATION_SCHEMA.COLUMNS 
                WHERE TABLE_NAME = :table_name
                ORDER BY ORDINAL_POSITION
            """
            
            columns_df = self.execute_query(columns_query, {'table_name': table_name})
            
            count_query = f"SELECT COUNT(*) FROM {table_name}"
            row_count = self.execute_scalar(count_query)
            
            return {
                'table_name': table_name,
                'row_count': row_count,
                'columns': columns_df.to_dict('records'),
                'column_count': len(columns_df)
            }
            
        except Exception as e:
            logger.error(f"Failed to get table info for {table_name}: {e}")
            raise
    
    def close(self):
        if self._engine:
            self._engine.dispose()
            self._engine = None
            logger.info("Database connections closed")


_db_manager = None

def get_database_manager() -> DatabaseManager:
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager