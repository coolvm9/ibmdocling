"""
Configuration management for the Docling + Granite Vision pipeline.

Provides centralized configuration for processing modes, model settings,
and pipeline parameters.
"""

import os
import logging
from typing import List, Optional, Dict, Any, Literal
from pathlib import Path
from dataclasses import dataclass, field
from pydantic import BaseModel, Field, validator
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Processing modes
ProcessingMode = Literal["fast", "standard", "comprehensive", "custom"]
OutputFormat = Literal["json", "markdown", "doctags", "html"]


class ModelConfig(BaseModel):
    """Configuration for AI models used in the pipeline."""
    
    # Model backend selection
    vision_backend: str = Field(
        default="huggingface",
        description="Backend for vision model (huggingface, ollama)"
    )
    
    # Hugging Face configuration
    vision_model_name: str = Field(
        default="ibm-granite/granite-vision-3.2-2b",
        description="Hugging Face model identifier for Granite Vision"
    )
    vision_model_device: str = Field(
        default="auto",
        description="Device for vision model (auto, cuda, cpu)"
    )
    vision_model_dtype: str = Field(
        default="bfloat16",
        description="Data type for vision model (float16, bfloat16, float32)"
    )
    
    # Ollama configuration
    ollama_host: str = Field(
        default="http://localhost:11434",
        description="Ollama server URL"
    )
    ollama_model: str = Field(
        default="llava:latest",
        description="Ollama model name for vision analysis (e.g., llava:latest, llava:13b, moondream:latest)"
    )
    ollama_timeout: int = Field(
        default=120,
        description="Timeout for Ollama requests in seconds"
    )
    
    # Docling configuration  
    docling_use_ocr: bool = Field(
        default=True,
        description="Enable OCR for scanned documents"
    )
    docling_table_detection: bool = Field(
        default=True,
        description="Enable advanced table structure detection"
    )
    docling_math_recognition: bool = Field(
        default=True,
        description="Enable mathematical formula recognition"
    )
    
    # Performance settings
    max_memory_gb: Optional[float] = Field(
        default=None,
        description="Maximum memory usage in GB (None for unlimited)"
    )
    batch_size: int = Field(
        default=1,
        description="Batch size for model inference"
    )
    use_flash_attention: bool = Field(
        default=False,
        description="Use flash attention for faster inference (requires flash_attn package)"
    )
    
    @validator("vision_model_device")
    def validate_device(cls, v):
        valid_devices = ["auto", "cuda", "cpu"]
        if v not in valid_devices:
            raise ValueError(f"Device must be one of {valid_devices}")
        return v
    
    @validator("vision_model_dtype")
    def validate_dtype(cls, v):
        valid_dtypes = ["float16", "bfloat16", "float32"]
        if v not in valid_dtypes:
            raise ValueError(f"Data type must be one of {valid_dtypes}")
        return v


class ProcessingConfig(BaseModel):
    """Configuration for document processing pipeline."""
    
    # Processing mode
    mode: ProcessingMode = Field(
        default="standard",
        description="Processing mode determining which components to use"
    )
    
    # Input/Output settings
    input_formats: List[str] = Field(
        default=["pdf", "docx", "pptx", "html", "png", "jpg", "jpeg"],
        description="Supported input document formats"
    )
    output_formats: List[OutputFormat] = Field(
        default=["json", "markdown"],
        description="Output formats to generate"
    )
    output_directory: Path = Field(
        default=Path("data/results"),
        description="Base directory for output files"
    )
    
    # Processing options
    enable_vision_analysis: bool = Field(
        default=True,
        description="Enable Granite Vision analysis"
    )
    enable_chart_extraction: bool = Field(
        default=True,
        description="Extract and analyze charts/graphs"
    )
    enable_table_analysis: bool = Field(
        default=True,
        description="Perform detailed table structure analysis"
    )
    preserve_layout: bool = Field(
        default=True,
        description="Preserve document layout information"
    )
    
    # Quality settings
    ocr_confidence_threshold: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for OCR text extraction"
    )
    table_detection_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for table detection"
    )
    vision_analysis_depth: Literal["fast", "standard", "deep"] = Field(
        default="standard",
        description="Depth of vision analysis"
    )
    
    # Parallel processing
    max_workers: Optional[int] = Field(
        default=None,
        description="Maximum number of worker processes (None for auto)"
    )
    concurrent_documents: int = Field(
        default=1,
        ge=1,
        description="Number of documents to process concurrently"
    )
    
    # Logging and debugging
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR)"
    )
    save_intermediate_files: bool = Field(
        default=False,
        description="Save intermediate processing files for debugging"
    )
    verbose_output: bool = Field(
        default=False,
        description="Enable verbose console output"
    )
    
    @validator("mode")
    def configure_mode_defaults(cls, v, values):
        """Configure default settings based on processing mode."""
        # This will be called after field validation
        return v
    
    def model_post_init(self, __context: Any) -> None:
        """Configure settings based on processing mode after initialization."""
        if self.mode == "fast":
            self.enable_vision_analysis = False
            self.enable_chart_extraction = False
            self.vision_analysis_depth = "fast"
            self.save_intermediate_files = False
        elif self.mode == "comprehensive":
            self.enable_vision_analysis = True
            self.enable_chart_extraction = True
            self.enable_table_analysis = True
            self.vision_analysis_depth = "deep"
            self.preserve_layout = True


@dataclass
class PipelineResults:
    """Container for pipeline processing results."""
    
    document_path: Path
    processing_config: ProcessingConfig
    docling_results: Optional[Dict[str, Any]] = None
    vision_results: Optional[Dict[str, Any]] = None
    extracted_text: Optional[str] = None
    extracted_tables: Optional[List[Dict[str, Any]]] = None
    extracted_charts: Optional[List[Dict[str, Any]]] = None
    layout_analysis: Optional[Dict[str, Any]] = None
    processing_time: Optional[float] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert results to dictionary format."""
        return {
            "document_path": str(self.document_path),
            "processing_config": self.processing_config.dict(),
            "docling_results": self.docling_results,
            "vision_results": self.vision_results,
            "extracted_text": self.extracted_text,
            "extracted_tables": self.extracted_tables,
            "extracted_charts": self.extracted_charts,
            "layout_analysis": self.layout_analysis,
            "processing_time": self.processing_time,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class ConfigManager:
    """Manages configuration loading and environment setup."""
    
    def __init__(self):
        self.config_dir = Path.home() / ".ibmdocling"
        self.config_file = self.config_dir / "config.json"
        self._ensure_config_dir()
    
    def _ensure_config_dir(self):
        """Ensure configuration directory exists."""
        self.config_dir.mkdir(exist_ok=True)
    
    def load_config(
        self,
        config_path: Optional[Path] = None,
        **overrides
    ) -> ProcessingConfig:
        """Load configuration from file or environment with overrides."""
        
        # Start with defaults
        config_data = {}
        
        # Load from file if exists
        if config_path and config_path.exists():
            import json
            with open(config_path, 'r') as f:
                config_data.update(json.load(f))
        elif self.config_file.exists():
            import json
            with open(self.config_file, 'r') as f:
                config_data.update(json.load(f))
        
        # Apply environment variables
        config_data.update(self._load_from_env())
        
        # Apply overrides
        config_data.update(overrides)
        
        return ProcessingConfig(**config_data)
    
    def save_config(self, config: ProcessingConfig, config_path: Optional[Path] = None):
        """Save configuration to file."""
        import json
        
        save_path = config_path or self.config_file
        with open(save_path, 'w') as f:
            json.dump(config.dict(), f, indent=2, default=str)
        
        logger.info(f"Configuration saved to {save_path}")
    
    def load_model_config(self, **overrides) -> ModelConfig:
        """Load model configuration with environment and override support."""
        config_data = self._load_model_config_from_env()
        config_data.update(overrides)
        return ModelConfig(**config_data)
    
    def _load_from_env(self) -> Dict[str, Any]:
        """Load configuration from environment variables."""
        env_mapping = {
            "IBMDOCLING_MODE": "mode",
            "IBMDOCLING_OUTPUT_DIR": "output_directory", 
            "IBMDOCLING_LOG_LEVEL": "log_level",
            "IBMDOCLING_MAX_WORKERS": "max_workers",
            "IBMDOCLING_ENABLE_VISION": "enable_vision_analysis",
            "IBMDOCLING_VERBOSE": "verbose_output",
        }
        
        config_data = {}
        for env_var, config_key in env_mapping.items():
            value = os.getenv(env_var)
            if value is not None:
                # Type conversion
                if config_key in ["max_workers", "concurrent_documents"]:
                    config_data[config_key] = int(value)
                elif config_key in ["enable_vision_analysis", "verbose_output"]:
                    config_data[config_key] = value.lower() in ("true", "1", "yes")
                elif config_key == "output_directory":
                    config_data[config_key] = Path(value)
                else:
                    config_data[config_key] = value
        
        return config_data
    
    def _load_model_config_from_env(self) -> Dict[str, Any]:
        """Load model configuration from environment variables."""
        env_mapping = {
            "GRANITE_VISION_MODEL": "vision_model_name",
            "GRANITE_VISION_DEVICE": "vision_model_device",
            "GRANITE_VISION_DTYPE": "vision_model_dtype",
            "DOCLING_USE_OCR": "docling_use_ocr",
            "DOCLING_TABLE_DETECTION": "docling_table_detection",
            "MAX_MEMORY_GB": "max_memory_gb",
            "USE_FLASH_ATTENTION": "use_flash_attention",
        }
        
        config_data = {}
        for env_var, config_key in env_mapping.items():
            value = os.getenv(env_var)
            if value is not None:
                # Type conversion
                if config_key in ["docling_use_ocr", "docling_table_detection", "use_flash_attention"]:
                    config_data[config_key] = value.lower() in ("true", "1", "yes")
                elif config_key in ["max_memory_gb"]:
                    config_data[config_key] = float(value) if value else None
                else:
                    config_data[config_key] = value
        
        return config_data


def setup_logging(config: ProcessingConfig):
    """Set up logging based on configuration."""
    
    level = getattr(logging, config.log_level.upper(), logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler for detailed logs
    if config.save_intermediate_files:
        log_dir = config.output_directory / "logs"
        log_dir.mkdir(exist_ok=True, parents=True)
        
        file_handler = logging.FileHandler(log_dir / "pipeline.log")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    logger.info(f"Logging configured at level {config.log_level}")


# Global configuration manager instance
config_manager = ConfigManager()