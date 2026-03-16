"""
Docling + Granite Vision Pipeline

A comprehensive document processing pipeline that combines IBM Docling for document 
parsing and conversion with Granite Vision for intelligent visual document analysis.
"""

__version__ = "0.1.0"
__author__ = "IBM DocLing Team"

from .pipeline import DocumentAnalysisPipeline
from .config import ProcessingConfig, ModelConfig
from .docling_processor import DocumentProcessor
from .granite_vision import GraniteVisionAnalyzer

__all__ = [
    "DocumentAnalysisPipeline",
    "ProcessingConfig", 
    "ModelConfig",
    "DocumentProcessor",
    "GraniteVisionAnalyzer",
]