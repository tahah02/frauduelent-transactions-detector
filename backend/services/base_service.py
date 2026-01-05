from abc import ABC
from typing import Any, Dict, Optional
from backend.logging_config import get_logger
from backend.config import get_config


class BaseService(ABC):
    
    def __init__(self, service_name: str):
        self.service_name = service_name
        self.logger = get_logger(f'service.{service_name}')
        self.config = get_config()
        self.logger.debug(f"{service_name} service initialized")
    
    def log_operation_start(self, operation: str, context: Dict[str, Any] = None) -> None:
       
        context_str = f" - {context}" if context else ""
        self.logger.debug(f"{operation} started{context_str}")
    
    def log_operation_success(self, operation: str, result: Any = None) -> None:
        
        result_str = f" - Result: {type(result).__name__}" if result is not None else ""
        self.logger.debug(f"{operation} completed successfully{result_str}")
    
    def log_operation_error(self, operation: str, error: Exception) -> None:
       
        self.logger.error(f"{operation} failed: {error}")
    
    def handle_service_error(self, operation: str, error: Exception, fallback_result: Any = None) -> Any:
        self.log_operation_error(operation, error)
        
        if fallback_result is not None:
            self.logger.info(f"{operation} using fallback result")
            return fallback_result
        
        # Re-raise the error if no fallback provided
        raise error


class ServiceRegistry:
    _instances: Dict[str, BaseService] = {}
    
    @classmethod
    def get_service(cls, service_class: type, *args, **kwargs) -> BaseService:
        service_name = service_class.__name__
        
        if service_name not in cls._instances:
            cls._instances[service_name] = service_class(*args, **kwargs)
        
        return cls._instances[service_name]
    
    @classmethod
    def clear_registry(cls) -> None:
        cls._instances.clear()


def get_service_instance(service_class: type, *args, **kwargs) -> BaseService:
    return ServiceRegistry.get_service(service_class, *args, **kwargs)