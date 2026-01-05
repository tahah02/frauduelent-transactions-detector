import time
from typing import Dict, Any
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import JSONResponse
from backend.services import (
    SystemService, DataService, TransactionService, 
    PendingService, SessionService, get_service_instance
)
from backend.services.transaction_service import TransactionRequest, TransactionResponse
from backend.config import get_config
from backend.exceptions import (
    InvalidTransactionError, AccountNotFoundError, create_error_response
)
from backend.logging_config import get_logger, set_correlation_id

config = get_config()
logger = get_logger('api')
app = FastAPI(title=config.API_TITLE, version=config.API_VERSION)

system_service: SystemService = None
data_service: DataService = None
transaction_service: TransactionService = None
pending_service: PendingService = None
session_service: SessionService = None


def get_system_service() -> SystemService:
    return system_service

def get_data_service() -> DataService:
    return data_service

def get_transaction_service() -> TransactionService:
    return transaction_service

def get_pending_service() -> PendingService:
    return pending_service

def get_session_service() -> SessionService:
    return session_service


@app.middleware("http")
async def add_correlation_id(request: Request, call_next):
    correlation_id = set_correlation_id()
    
    logger.info(f"Request started: {request.method} {request.url.path}")
    
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    
 
    logger.info(f"Request completed: {response.status_code} in {process_time:.2f}ms")
    
    
    response.headers["X-Correlation-ID"] = correlation_id
    
    return response

@app.on_event("startup")
async def startup_event():
    global system_service, data_service, transaction_service, pending_service, session_service
    
    try:
        # Initialize services
        system_service = SystemService()
        data_service = DataService()
        transaction_service = TransactionService(data_service)
        pending_service = PendingService(data_service)
        session_service = SessionService()
        
        startup_result = await system_service.startup_system()
        
        model, features, scaler, autoencoder = system_service.get_models()
        transaction_service.set_models(model, features, scaler, autoencoder)
        
        logger.info("API startup completed successfully")
        
    except Exception as e:
        logger.error(f"API startup failed: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    try:
        if system_service:
            await system_service.shutdown_system()
        logger.info("API shutdown completed")
    except Exception as e:
        logger.error(f"API shutdown error: {e}")


@app.exception_handler(InvalidTransactionError)
async def invalid_transaction_handler(request: Request, exc: InvalidTransactionError):
    return JSONResponse(
        status_code=400,
        content=create_error_response(exc)
    )

@app.exception_handler(AccountNotFoundError)
async def account_not_found_handler(request: Request, exc: AccountNotFoundError):
    return JSONResponse(
        status_code=404,
        content=create_error_response(exc)
    )


@app.post("/api/v1/transaction/analyze", response_model=TransactionResponse)
async def analyze_transaction(
    request: TransactionRequest,
    service: TransactionService = Depends(get_transaction_service)
):
    try:
        return service.analyze_transaction(request)
    except (InvalidTransactionError, AccountNotFoundError) as e:
        raise HTTPException(status_code=400, detail=create_error_response(e))
    except Exception as e:
        logger.error(f"Transaction analysis error: {e}")
        raise HTTPException(status_code=500, detail={
            'error': True,
            'message': 'Internal server error occurred',
            'technical_message': str(e)
        })


@app.get("/api/v1/account/limits/{customer_id}/{account_no}")
async def get_account_limits(
    customer_id: float, 
    account_no: float,
    service: DataService = Depends(get_data_service)
):
    try:
        return service.get_account_limits(customer_id, account_no)
    except AccountNotFoundError:
        raise HTTPException(status_code=404, detail="Account not found")
    except Exception as e:
        logger.error(f"Error getting account limits: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/api/v1/pending/{customer_id}/{account_no}")
async def get_pending_transactions(
    customer_id: float, 
    account_no: float,
    service: PendingService = Depends(get_pending_service)
):
    return service.get_pending_transactions(customer_id, account_no)


@app.get("/api/v1/pending/all")
async def get_all_pending_transactions(
    service: PendingService = Depends(get_pending_service)
):
    return service.get_all_pending_transactions()


@app.post("/api/v1/pending/confirm/{customer_id}/{account_no}/{txn_id}")
async def confirm_pending_transaction(
    customer_id: float, 
    account_no: float, 
    txn_id: str,
    service: PendingService = Depends(get_pending_service)
):
    return service.confirm_pending_transaction(customer_id, account_no, txn_id)


@app.post("/api/v1/pending/cancel/{customer_id}/{account_no}/{txn_id}")
async def cancel_pending_transaction(
    customer_id: float, 
    account_no: float, 
    txn_id: str,
    service: PendingService = Depends(get_pending_service)
):
    return service.cancel_pending_transaction(customer_id, account_no, txn_id)


@app.get("/api/v1/session/stats/{customer_id}/{account_no}")
async def get_session_stats(
    customer_id: float, 
    account_no: float,
    service: SessionService = Depends(get_session_service)
):
    return service.get_session_stats(customer_id, account_no)


@app.post("/api/v1/session/clear")
async def clear_session(
    service: SessionService = Depends(get_session_service)
):
    return service.clear_session_data()


@app.get("/health")
async def health_check(
    service: SystemService = Depends(get_system_service)
):
    health = service.get_system_health()
    return {
        "status": health["overall_status"],
        "models_loaded": health["models_loaded_count"],
        "message": health["message"]
    }


@app.get("/api/v1/system/health")
async def detailed_health_check(
    service: SystemService = Depends(get_system_service)
):
    return service.get_system_health()


@app.get("/api/v1/system/cache/stats")
async def get_cache_statistics(
    service: SystemService = Depends(get_system_service)
):
    return service.get_cache_statistics()


@app.post("/api/v1/system/cache/cleanup")
async def cleanup_caches(
    service: SystemService = Depends(get_system_service)
):
    return service.cleanup_caches()


@app.post("/api/v1/system/reload")
async def reload_models(
    service: SystemService = Depends(get_system_service)
):
    try:
        result = service.reload_models()
        
        # Re-inject models into transaction service
        model, features, scaler, autoencoder = service.get_models()
        transaction_service.set_models(model, features, scaler, autoencoder)
        
        return result
    except Exception as e:
        logger.error(f"Model reload error: {e}")
        raise HTTPException(status_code=500, detail="Model reload failed")


@app.get("/api/v1/debug/services")
async def debug_services():
    return {
        "services_initialized": {
            "system_service": system_service is not None,
            "data_service": data_service is not None,
            "transaction_service": transaction_service is not None,
            "pending_service": pending_service is not None,
            "session_service": session_service is not None
        },
        "startup_completed": system_service.startup_completed if system_service else False
    }


# Run server
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
