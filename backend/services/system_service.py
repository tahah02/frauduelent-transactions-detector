import asyncio
import pandas as pd
from typing import Dict, Any, Optional, Tuple

from .base_service import BaseService
from backend.model import load_model
from backend.autoencoder import AutoencoderInference
from backend.exceptions import ModelLoadError
from backend.logging_config import log_system_health
from backend.cache import get_cache_stats, cleanup_all_caches


class SystemService(BaseService):
    def __init__(self):
        super().__init__('system')
        
        # Model storage
        self.model = None
        self.features = None
        self.scaler = None
        self.autoencoder = None
        self.df_features = None
        
        # System state
        self.startup_completed = False
        self.background_tasks = []
    
    async def startup_system(self) -> Dict[str, Any]:
        operation = "startup_system"
        self.log_operation_start(operation)
        
        try:
            self.logger.info("=== FRAUD DETECTION SYSTEM STARTUP ===")
            
            # Load all models and data
            startup_results = self.load_all_models()
            
            # Start background tasks
            background_task = asyncio.create_task(self._periodic_cache_cleanup())
            self.background_tasks.append(background_task)
            
            # Mark startup as completed
            self.startup_completed = True
            
            # Generate system health summary
            health_summary = self.get_system_health()
            
            result = {
                "startup_completed": True,
                "models_loaded": startup_results,
                "background_tasks_started": len(self.background_tasks),
                "system_health": health_summary
            }
            
            self.logger.info("System startup completed successfully")
            self.log_operation_success(operation, result)
            
            return result
            
        except Exception as e:
            self.startup_completed = False
            self.log_operation_error(operation, e)
            return {
                "startup_completed": False,
                "error": str(e),
                "models_loaded": {},
                "background_tasks_started": 0
            }
    
    def load_all_models(self) -> Dict[str, Any]:
        operation = "load_all_models"
        self.log_operation_start(operation)
        
        results = {
            "isolation_forest": {"status": "failed", "error": None},
            "autoencoder": {"status": "failed", "error": None},
            "feature_data": {"status": "failed", "error": None}
        }
        
        try:
            # Load Isolation Forest Model
            try:
                self.model, self.features, self.scaler = load_model()
                results["isolation_forest"] = {
                    "status": "loaded",
                    "features_count": len(self.features) if self.features else 0
                }
                log_system_health("isolation_forest", "loaded", {"features": len(self.features)})
                self.logger.info("Isolation Forest model loaded successfully")
                
            except ModelLoadError as e:
                self.logger.error(f"Failed to load Isolation Forest: {e}")
                results["isolation_forest"] = {"status": "failed", "error": str(e)}
                log_system_health("isolation_forest", "failed", {"error": str(e)})
                self.model, self.features, self.scaler = None, None, None
            
            # Load Autoencoder Model
            try:
                self.autoencoder = AutoencoderInference()
                if self.autoencoder.load_artifacts():
                    results["autoencoder"] = {"status": "loaded"}
                    log_system_health("autoencoder", "loaded")
                    self.logger.info("Autoencoder model loaded successfully")
                else:
                    results["autoencoder"] = {"status": "unavailable", "error": "Artifacts not found"}
                    log_system_health("autoencoder", "unavailable")
                    self.logger.warning("Autoencoder artifacts not available")
                    self.autoencoder = None
                    
            except Exception as e:
                self.logger.error(f"Failed to load Autoencoder: {e}")
                results["autoencoder"] = {"status": "failed", "error": str(e)}
                log_system_health("autoencoder", "failed", {"error": str(e)})
                self.autoencoder = None
            
            # Load Feature Data
            try:
                self.df_features = pd.read_csv(self.config.FEATURED_CSV_PATH)
                results["feature_data"] = {
                    "status": "loaded",
                    "records_count": len(self.df_features)
                }
                log_system_health("feature_data", "loaded", {"records": len(self.df_features)})
                self.logger.info(f"Feature data loaded: {len(self.df_features)} records")
                
            except Exception as e:
                self.logger.error(f"Failed to load feature data: {e}")
                results["feature_data"] = {"status": "failed", "error": str(e)}
                log_system_health("feature_data", "failed", {"error": str(e)})
                self.df_features = pd.DataFrame()
            
            # Calculate system health
            components_loaded = sum(1 for r in results.values() if r["status"] == "loaded")
            total_components = len(results)
            
            if components_loaded == 0:
                self.logger.critical("No models loaded successfully - system will have limited functionality")
                log_system_health("system", "degraded", {"components_loaded": f"{components_loaded}/{total_components}"})
            else:
                self.logger.info(f"System startup complete: {components_loaded}/{total_components} components loaded")
                log_system_health("system", "operational", {"components_loaded": f"{components_loaded}/{total_components}"})
            
            self.log_operation_success(operation, results)
            return results
            
        except Exception as e:
            self.logger.critical(f"Critical error during model loading: {e}")
            log_system_health("system", "critical_error", {"error": str(e)})
            self.log_operation_error(operation, e)
            return results
    
    def get_models(self) -> Tuple[Any, Any, Any, Any]:
        return self.model, self.features, self.scaler, self.autoencoder
    
    def get_feature_data(self) -> pd.DataFrame:
        return self.df_features if self.df_features is not None else pd.DataFrame()
    
    def get_system_health(self) -> Dict[str, Any]:
        operation = "get_system_health"
        self.log_operation_start(operation)
        
        try:
            # Check model availability
            models_status = {
                "isolation_forest": self.model is not None,
                "autoencoder": self.autoencoder is not None and self.autoencoder.is_available(),
                "feature_data": self.df_features is not None and not self.df_features.empty
            }
            
            # Calculate overall health
            models_loaded = sum(models_status.values())
            total_models = len(models_status)
            
            if models_loaded == 0:
                overall_status = "critical"
                message = "No models available - system degraded"
            elif models_loaded < total_models:
                overall_status = "degraded"
                message = f"Partial functionality - {models_loaded}/{total_models} models available"
            else:
                overall_status = "healthy"
                message = "All systems operational"
            
            # Get cache statistics
            cache_stats = get_cache_stats()
            
            # Get background task status
            active_tasks = len([t for t in self.background_tasks if not t.done()])
            
            result = {
                "overall_status": overall_status,
                "message": message,
                "startup_completed": self.startup_completed,
                "models_available": models_status,
                "models_loaded_count": f"{models_loaded}/{total_models}",
                "cache_statistics": cache_stats,
                "background_tasks": {
                    "total": len(self.background_tasks),
                    "active": active_tasks,
                    "completed": len(self.background_tasks) - active_tasks
                }
            }
            
            self.log_operation_success(operation, {
                'status': overall_status,
                'models': f"{models_loaded}/{total_models}"
            })
            
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "overall_status": "error",
                "message": f"Health check failed: {str(e)}",
                "startup_completed": False
            })
    
    def get_cache_statistics(self) -> Dict[str, Any]:
        operation = "get_cache_statistics"
        self.log_operation_start(operation)
        
        try:
            stats = get_cache_stats()
            
            result = {
                "cache_statistics": stats,
                "message": "Cache statistics retrieved successfully"
            }
            
            self.log_operation_success(operation, stats)
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "cache_statistics": {},
                "message": "Failed to retrieve cache statistics"
            })
    
    def cleanup_caches(self) -> Dict[str, Any]:
        operation = "cleanup_caches"
        self.log_operation_start(operation)
        
        try:
            cleanup_stats = cleanup_all_caches()
            
            result = {
                "cleanup_results": cleanup_stats,
                "message": "Cache cleanup completed"
            }
            
            total_cleaned = sum(cleanup_stats.values())
            if total_cleaned > 0:
                self.logger.info(f"Cache cleanup: {total_cleaned} entries removed")
            
            self.log_operation_success(operation, cleanup_stats)
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "cleanup_results": {},
                "message": "Cache cleanup failed"
            })
    
    async def _periodic_cache_cleanup(self) -> None:
        self.logger.info("Starting periodic cache cleanup task")
        
        while True:
            try:
                await asyncio.sleep(self.config.CACHE_CLEANUP_INTERVAL)  # 5 minutes
                
                cleanup_stats = cleanup_all_caches()
                total_cleaned = sum(cleanup_stats.values())
                
                if total_cleaned > 0:
                    self.logger.info(f"Periodic cleanup: {total_cleaned} entries removed")
                
            except asyncio.CancelledError:
                self.logger.info("Periodic cache cleanup task cancelled")
                break
            except Exception as e:
                self.logger.error(f"Error in periodic cache cleanup: {e}")
                # Continue running even if cleanup fails
    
    async def shutdown_system(self) -> Dict[str, Any]:
        operation = "shutdown_system"
        self.log_operation_start(operation)
        
        try:
            self.logger.info("Starting system shutdown...")
            
            # Cancel background tasks
            cancelled_tasks = 0
            for task in self.background_tasks:
                if not task.done():
                    task.cancel()
                    cancelled_tasks += 1
            
            # Wait for tasks to complete cancellation
            if self.background_tasks:
                await asyncio.gather(*self.background_tasks, return_exceptions=True)
            
            # Final cache cleanup
            final_cleanup = cleanup_all_caches()
            
            # Clear models from memory
            self.model = None
            self.features = None
            self.scaler = None
            self.autoencoder = None
            self.df_features = None
            
            result = {
                "shutdown_completed": True,
                "background_tasks_cancelled": cancelled_tasks,
                "final_cleanup": final_cleanup,
                "message": "System shutdown completed successfully"
            }
            
            self.logger.info("System shutdown completed")
            self.log_operation_success(operation, result)
            
            return result
            
        except Exception as e:
            self.log_operation_error(operation, e)
            return {
                "shutdown_completed": False,
                "error": str(e),
                "message": "System shutdown encountered errors"
            }
    
    def reload_models(self) -> Dict[str, Any]:
        operation = "reload_models"
        self.log_operation_start(operation)
        
        try:
            self.logger.info("Reloading all models...")
            
            # Clear existing models
            self.model = None
            self.features = None
            self.scaler = None
            self.autoencoder = None
            self.df_features = None
            
            # Reload all models
            reload_results = self.load_all_models()
            
            result = {
                "reload_completed": True,
                "models_reloaded": reload_results,
                "message": "Models reloaded successfully"
            }
            
            self.log_operation_success(operation, result)
            return result
            
        except Exception as e:
            return self.handle_service_error(operation, e, {
                "reload_completed": False,
                "message": "Model reload failed"
            })