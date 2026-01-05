import os
from typing import Dict, Any


class DatabaseConfig:
    
    SERVER = "10.112.32.4"
    DATABASE = "RetailChannelLogs"
    USERNAME = "dbuser"
    PASSWORD = "Codebase202212?!"
    
    DRIVER = "ODBC Driver 17 for SQL Server"
    CONNECTION_TIMEOUT = 30
    COMMAND_TIMEOUT = 60
    
    TRANSACTION_HISTORY_TABLE = "TransactionHistoryLogs"
    
    POOL_SIZE = 5
    MAX_OVERFLOW = 10
    POOL_RECYCLE = 3600
    
    @classmethod
    def get_connection_string(cls) -> str:
        return (
            f"DRIVER={{{cls.DRIVER}}};"
            f"SERVER={cls.SERVER};"
            f"DATABASE={cls.DATABASE};"
            f"UID={cls.USERNAME};"
            f"PWD={cls.PASSWORD};"
            f"Encrypt=yes;"
            f"TrustServerCertificate=yes;"
            f"Connection Timeout={cls.CONNECTION_TIMEOUT};"
        )
    
    @classmethod
    def get_sqlalchemy_url(cls) -> str:
        return (
            f"mssql+pyodbc://{cls.USERNAME}:{cls.PASSWORD}@{cls.SERVER}/"
            f"{cls.DATABASE}?driver=ODBC+Driver+17+for+SQL+Server"
            f"&Encrypt=yes&TrustServerCertificate=yes"
        )
    
    @classmethod
    def get_config_dict(cls) -> Dict[str, Any]:
        return {
            'server': cls.SERVER,
            'database': cls.DATABASE,
            'username': cls.USERNAME,
            'password': cls.PASSWORD,
            'driver': cls.DRIVER,
            'connection_timeout': cls.CONNECTION_TIMEOUT,
            'command_timeout': cls.COMMAND_TIMEOUT,
            'table_name': cls.TRANSACTION_HISTORY_TABLE
        }


def get_database_config() -> DatabaseConfig:
    return DatabaseConfig()