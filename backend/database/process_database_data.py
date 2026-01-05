import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime

# Add backend to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))

from backend.database import TransactionQueries
from backend.feature_engineering import engineer_features


def extract_database_data():
    print("\n" + "="*60)
    print(" EXTRACTING DATA FROM DATABASE")
    print("="*60)
    
    try:
        queries = TransactionQueries()
        
        print(" Fetching all transactions from TransactionHistoryLogs...")
        df = queries.get_all_transactions_for_training()
        
        print(f" Extracted {len(df):,} transactions")
        print(f" Columns: {list(df.columns)}")
        
        return df
        
    except Exception as e:
        print(f" Data extraction failed: {e}")
        return None


def apply_data_type_conversions(df):
    print("\n" + "="*60)
    print(" APPLYING DATA TYPE CONVERSIONS")
    print("="*60)
    
    try:
        df_converted = df.copy()
        
        # First, reorder columns to match Clean.csv
        clean_csv_order = [
            'CustomerId', 'TransferType', 'FromAccountCurrency', 'FromAccountNo', 
            'SwiftCode', 'ReceipentAccount', 'ReceipentName', 'Amount', 'Currency', 
            'PurposeCode', 'Charges', 'Status', 'CreateDate', 'FlagAmount', 
            'FlagCurrency', 'AmountInAed', 'BankStatus', 'BankName', 'PurposeDetails', 
            'ChargesAmount', 'BenId', 'AccountType', 'BankCountry', 'ChannelId'
        ]
        
        available_columns = [col for col in clean_csv_order if col in df_converted.columns]
        df_converted = df_converted[available_columns]
        print(f" Reordered columns to match Clean.csv format")
        
        # Convert string columns to numeric where needed
        numeric_conversions = {
            'CustomerId': 'float64',
            'FromAccountNo': 'int64', 
            'Amount': 'float64',
            'BenId': 'float64',
            'ChannelId': 'int64',
            'AmountInAed': 'float64',
            'BankStatus': 'int64',
            'FlagAmount': 'float64'
        }
        
        print(" Converting data types...")
        for col, dtype in numeric_conversions.items():
            if col in df_converted.columns:
                try:
                    # Handle string to numeric conversion
                    if df_converted[col].dtype == 'object':
                        # Remove any non-numeric characters and convert
                        df_converted[col] = pd.to_numeric(df_converted[col], errors='coerce')
                    
                    df_converted[col] = df_converted[col].astype(dtype)
                    print(f"    {col}: {df[col].dtype} → {dtype}")
                    
                except Exception as e:
                    print(f"    {col}: Conversion failed - {e}")
        
        # Handle FromAccountNo special case (remove leading zeros if needed)
        if 'FromAccountNo' in df_converted.columns:
            try:
                # Convert account numbers like '011108288013' to 11108288013
                df_converted['FromAccountNo'] = df_converted['FromAccountNo'].astype(str).str.lstrip('0').astype('int64')
                print(f"    FromAccountNo: Cleaned leading zeros")
            except Exception as e:
                print(f"    FromAccountNo: Cleanup failed - {e}")
        
        # Handle date conversion
        if 'CreateDate' in df_converted.columns:
            try:
                df_converted['CreateDate'] = pd.to_datetime(df_converted['CreateDate'])
                print(f"    CreateDate: Converted to datetime")
            except Exception as e:
                print(f"    CreateDate: Conversion failed - {e}")
        
        # Fill NaN values appropriately
        print("\n🔧 Handling missing values...")
        
        # Numeric columns - fill with 0
        numeric_cols = df_converted.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            nan_count = df_converted[col].isna().sum()
            if nan_count > 0:
                df_converted[col] = df_converted[col].fillna(0)
                print(f"    {col}: Filled {nan_count} NaN values with 0")
        
        # String columns - fill with 'Unknown'
        string_cols = df_converted.select_dtypes(include=['object']).columns
        for col in string_cols:
            if col != 'CreateDate':  # Skip datetime column
                nan_count = df_converted[col].isna().sum()
                if nan_count > 0:
                    df_converted[col] = df_converted[col].fillna('Unknown')
                    print(f"    {col}: Filled {nan_count} NaN values with 'Unknown'")
        
        print(f"\n Data type conversions completed")
        print(f" Final shape: {df_converted.shape}")
        
        return df_converted
        
    except Exception as e:
        print(f"Data type conversion failed: {e}")
        return df


def create_clean_database_csv(df):
    print("\n" + "="*60)
    print(" CREATING CLEAN DATABASE CSV")
    print("="*60)
    
    try:
        # Save raw database data (equivalent to Clean.csv)
        # Adjust path to go up two levels from backend/database/
        output_path = "../../data/Clean_DB.csv"
        
        # Create data directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        df.to_csv(output_path, index=False)
        print(f" Saved raw database data to: {output_path}")
        print(f" Records: {len(df):,}")
        print(f" Columns: {len(df.columns)}")
        
        return output_path
        
    except Exception as e:
        print(f" Failed to create Clean_DB.csv: {e}")
        return None


def create_featured_dataset(df):
    print("\n" + "="*60)
    print(" CREATING FEATURED DATASET")
    print("="*60)
    
    try:
        print(" Running feature engineering on database data...")
        
        # Use existing feature engineering function
        featured_df = engineer_features(df)
        
        print(f" Feature engineering completed")
        print(f" Original columns: {len(df.columns)}")
        print(f" Featured columns: {len(featured_df.columns)}")
        print(f" New features added: {len(featured_df.columns) - len(df.columns)}")
        
        # Save featured dataset
        # Adjust path to go up two levels from backend/database/
        output_path = "../../data/db_featured_engineered_data.csv"
        featured_df.to_csv(output_path, index=False)
        
        print(f" Saved featured dataset to: {output_path}")
        
        # Display sample of new features
        print(f"\n🔍 Sample of engineered features:")
        feature_cols = [col for col in featured_df.columns if col not in df.columns]
        if len(feature_cols) > 0:
            sample_features = feature_cols[:10]  # Show first 10 new features
            print(f"   New features: {sample_features}")
            if len(feature_cols) > 10:
                print(f"   ... and {len(feature_cols) - 10} more features")
        
        return featured_df, output_path
        
    except Exception as e:
        print(f" Feature engineering failed: {e}")
        return None, None


def compare_datasets():
    print("\n" + "="*60)
    print(" COMPARING DATASETS")
    print("="*60)
    
    try:
        # Load original CSV (adjust path)
        original_csv_path = "../../data/Clean.csv"
        if os.path.exists(original_csv_path):
            original_df = pd.read_csv(original_csv_path)
            print(f" Original Clean.csv: {len(original_df):,} records")
        else:
            print(" Original Clean.csv not found")
            return
        
        # Load new database CSV (adjust path)
        db_csv_path = "../../data/Clean_DB.csv"
        if os.path.exists(db_csv_path):
            db_df = pd.read_csv(db_csv_path)
            print(f" New Clean_DB.csv: {len(db_df):,} records")
        else:
            print(" Clean_DB.csv not found")
            return
        
        # Compare
        difference = len(db_df) - len(original_df)
        print(f" Data growth: {difference:,} new records ({difference/len(original_df)*100:.1f}% increase)")
        
        # Compare featured datasets (adjust paths)
        original_featured_path = "../../data/featured_dataset.csv"
        db_featured_path = "../../data/db_featured_engineered_data.csv"
        
        if os.path.exists(original_featured_path) and os.path.exists(db_featured_path):
            original_featured = pd.read_csv(original_featured_path)
            db_featured = pd.read_csv(db_featured_path)
            
            print(f" Original featured dataset: {len(original_featured):,} records")
            print(f" New DB featured dataset: {len(db_featured):,} records")
            
            feature_difference = len(db_featured) - len(original_featured)
            print(f" Featured data growth: {feature_difference:,} new records")
        
    except Exception as e:
        print(f" Dataset comparison failed: {e}")


def main():
    print(" DATABASE DATA PROCESSING PIPELINE")
    print("=" * 60)
    print(f" Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Step 1: Extract data from database
    df = extract_database_data()
    if df is None:
        print(" Data extraction failed. Exiting.")
        return
    
    # Step 2: Apply data type conversions
    df_converted = apply_data_type_conversions(df)
    
    # Step 3: Create Clean_DB.csv
    clean_db_path = create_clean_database_csv(df_converted)
    
    # Step 4: Create featured dataset
    featured_df, featured_path = create_featured_dataset(df_converted)
    
    # Step 5: Compare datasets
    compare_datasets()
    
    print("\n" + "="*60)
    print(" DATABASE DATA PROCESSING COMPLETED")
    print("="*60)
    
    if clean_db_path and featured_path:
        print(" Files created:")
        print(f"    Raw data: {clean_db_path}")
        print(f"    Featured data: {featured_path}")
        print("\n Ready for model retraining!")
    else:
        print(" Some files failed to create")


if __name__ == "__main__":
    main()