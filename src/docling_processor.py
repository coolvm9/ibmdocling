"""
Docling document processor for the pipeline.

Handles document parsing, conversion, and structure extraction using IBM Docling.
Supports multiple input formats and provides various output options.
"""

import logging
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
from dataclasses import dataclass, field
import json

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline

from .config import ProcessingConfig, ModelConfig
from .utils.file_handler import FileHandler, FileMetadata
from .utils.validation import DocumentValidator, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class DoclingResults:
    """Results from Docling document processing."""
    
    # Basic information
    document_path: Path
    processing_time: float
    success: bool = True
    
    # Content extraction
    text_content: Optional[str] = None
    markdown_content: Optional[str] = None
    doctags_content: Optional[str] = None
    json_content: Optional[Dict[str, Any]] = None
    
    # Structure analysis
    layout_elements: Optional[List[Dict[str, Any]]] = None
    tables: Optional[List[Dict[str, Any]]] = None
    figures: Optional[List[Dict[str, Any]]] = None
    headers: Optional[List[Dict[str, Any]]] = None
    paragraphs: Optional[List[Dict[str, Any]]] = None
    
    # Metadata
    page_count: Optional[int] = None
    document_metadata: Optional[Dict[str, Any]] = None
    processing_metadata: Optional[Dict[str, Any]] = None
    
    # Error handling
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    
    def add_error(self, message: str):
        """Add an error message."""
        self.errors.append(message)
        self.success = False
    
    def add_warning(self, message: str):
        """Add a warning message."""
        self.warnings.append(message)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert results to dictionary."""
        return {
            "document_path": str(self.document_path),
            "processing_time": self.processing_time,
            "success": self.success,
            "text_content": self.text_content,
            "markdown_content": self.markdown_content,
            "doctags_content": self.doctags_content,
            "json_content": self.json_content,
            "layout_elements": self.layout_elements,
            "tables": self.tables,
            "figures": self.figures,
            "headers": self.headers,
            "paragraphs": self.paragraphs,
            "page_count": self.page_count,
            "document_metadata": self.document_metadata,
            "processing_metadata": self.processing_metadata,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class DocumentProcessor:
    """
    Handles document processing using IBM Docling.
    
    Supports various input formats and provides comprehensive document
    structure analysis and content extraction capabilities.
    """
    
    def __init__(
        self,
        config: ProcessingConfig,
        model_config: ModelConfig,
        file_handler: Optional[FileHandler] = None,
        validator: Optional[DocumentValidator] = None
    ):
        """Initialize the document processor.
        
        Args:
            config: Processing configuration
            model_config: Model configuration
            file_handler: File handler instance (optional)
            validator: Document validator instance (optional)
        """
        self.config = config
        self.model_config = model_config
        self.file_handler = file_handler or FileHandler()
        self.validator = validator or DocumentValidator()
        
        # Initialize Docling converter
        self._init_docling_converter()
        
        logger.info("DocumentProcessor initialized")
    
    def _init_docling_converter(self):
        """Initialize the Docling document converter with configuration."""
        try:
            # Configure pipeline options based on settings
            pipeline_options = PdfPipelineOptions()
            
            # Configure OCR
            pipeline_options.do_ocr = self.model_config.docling_use_ocr
            
            # Configure table detection
            pipeline_options.do_table_structure = self.model_config.docling_table_detection
            
            # Create format options
            pdf_format_option = PdfFormatOption(
                pipeline_options=pipeline_options
            )
            
            # Initialize converter
            self.converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: pdf_format_option,
                }
            )
            
            logger.info("Docling converter initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Docling converter: {e}")
            raise
    
    def process_document(
        self,
        document_path: Union[str, Path],
        output_dir: Optional[Path] = None,
        save_results: bool = True
    ) -> DoclingResults:
        """Process a single document with Docling.
        
        Args:
            document_path: Path to the document to process
            output_dir: Directory to save results (optional)
            save_results: Whether to save processing results to files
            
        Returns:
            DoclingResults with processing results and extracted content
        """
        start_time = time.time()
        doc_path = Path(document_path)
        results = DoclingResults(
            document_path=doc_path,
            processing_time=0.0
        )
        
        try:
            # Validate document first
            validation = self.validator.validate_document(doc_path)
            if not validation.is_valid:
                for error in validation.errors:
                    results.add_error(f"Validation error: {error}")
                results.processing_time = time.time() - start_time
                return results
            
            # Add validation warnings
            for warning in validation.warnings:
                results.add_warning(f"Validation warning: {warning}")
            
            logger.info(f"Processing document: {doc_path}")
            
            # Process with Docling
            docling_result = self.converter.convert(str(doc_path))
            
            # Extract content in various formats
            self._extract_content(docling_result, results)
            
            # Analyze document structure
            self._analyze_structure(docling_result, results)
            
            # Extract metadata
            self._extract_metadata(docling_result, results)
            
            # Save results if requested
            if save_results and output_dir:
                self._save_results(results, output_dir)
            
            results.processing_time = time.time() - start_time
            logger.info(f"Document processed successfully in {results.processing_time:.2f}s: {doc_path}")
            
        except Exception as e:
            results.add_error(f"Processing failed: {str(e)}")
            results.processing_time = time.time() - start_time
            logger.error(f"Document processing failed for {doc_path}: {e}")
        
        return results
    
    def process_batch(
        self,
        document_paths: List[Union[str, Path]],
        output_dir: Optional[Path] = None,
        save_results: bool = True
    ) -> List[DoclingResults]:
        """Process multiple documents in batch.
        
        Args:
            document_paths: List of document paths to process
            output_dir: Base directory for saving results
            save_results: Whether to save processing results
            
        Returns:
            List of DoclingResults for each processed document
        """
        results = []
        
        logger.info(f"Starting batch processing of {len(document_paths)} documents")
        
        for i, doc_path in enumerate(document_paths, 1):
            logger.info(f"Processing document {i}/{len(document_paths)}: {doc_path}")
            
            # Create individual output directory if needed
            if output_dir and save_results:
                doc_name = Path(doc_path).stem
                doc_output_dir = self.file_handler.create_output_directory(
                    output_dir, doc_name
                )
            else:
                doc_output_dir = None
            
            # Process document
            result = self.process_document(
                doc_path,
                output_dir=doc_output_dir,
                save_results=save_results
            )
            results.append(result)
        
        # Log batch summary
        successful = sum(1 for r in results if r.success)
        failed = len(results) - successful
        total_time = sum(r.processing_time for r in results)
        
        logger.info(f"Batch processing complete: {successful} successful, {failed} failed, total time: {total_time:.2f}s")
        
        return results
    
    def _extract_content(self, docling_result, results: DoclingResults):
        """Extract content in various formats from Docling result."""
        try:
            # Extract markdown content
            if hasattr(docling_result.document, 'export_to_markdown'):
                results.markdown_content = docling_result.document.export_to_markdown()
            
            # Extract text content
            if hasattr(docling_result.document, 'export_to_text'):
                results.text_content = docling_result.document.export_to_text()
            elif results.markdown_content:
                # Fallback: extract plain text from markdown
                import re
                text = re.sub(r'[#*`_\\[\\]()~]', '', results.markdown_content)
                text = re.sub(r'\\n+', '\\n', text)
                results.text_content = text.strip()
            
            # Extract DocTags content if available
            if hasattr(docling_result.document, 'export_to_doctags'):
                results.doctags_content = docling_result.document.export_to_doctags()
            
            # Extract JSON representation
            if hasattr(docling_result.document, 'export_to_dict'):
                results.json_content = docling_result.document.export_to_dict()
            elif hasattr(docling_result.document, 'model_dump'):
                results.json_content = docling_result.document.model_dump()
            
            logger.debug(f"Content extraction completed")
            
        except Exception as e:
            results.add_error(f"Content extraction failed: {str(e)}")
            logger.error(f"Content extraction error: {e}")
    
    def _analyze_structure(self, docling_result, results: DoclingResults):
        """Analyze document structure and extract layout elements."""
        try:
            doc = docling_result.document
            
            # Extract layout elements
            if hasattr(doc, 'body') and hasattr(doc.body, 'elements'):
                elements = []
                tables = []
                figures = []
                headers = []
                paragraphs = []
                
                for element in doc.body.elements:
                    element_dict = self._element_to_dict(element)
                    elements.append(element_dict)
                    
                    # Categorize elements
                    element_type = element_dict.get('type', '').lower()
                    
                    if 'table' in element_type:
                        tables.append(element_dict)
                    elif 'figure' in element_type or 'image' in element_type:
                        figures.append(element_dict)
                    elif 'header' in element_type or 'title' in element_type:
                        headers.append(element_dict)
                    elif 'paragraph' in element_type or 'text' in element_type:
                        paragraphs.append(element_dict)
                
                results.layout_elements = elements
                results.tables = tables
                results.figures = figures
                results.headers = headers
                results.paragraphs = paragraphs
                
                logger.debug(f"Structure analysis found {len(elements)} elements")
            
        except Exception as e:
            results.add_warning(f"Structure analysis failed: {str(e)}")
            logger.warning(f"Structure analysis error: {e}")
    
    def _extract_metadata(self, docling_result, results: DoclingResults):
        """Extract document and processing metadata."""
        try:
            doc = docling_result.document
            
            # Document metadata
            doc_metadata = {}
            if hasattr(doc, 'metadata'):
                doc_metadata = self._metadata_to_dict(doc.metadata)
            
            # Page count
            if hasattr(doc, 'pages'):
                results.page_count = len(doc.pages)
            elif hasattr(doc, 'page_count'):
                results.page_count = doc.page_count
            
            results.document_metadata = doc_metadata
            
            # Processing metadata
            proc_metadata = {
                'docling_version': getattr(docling_result, 'version', 'unknown'),
                'processing_config': {
                    'use_ocr': self.model_config.docling_use_ocr,
                    'table_detection': self.model_config.docling_table_detection,
                    'math_recognition': self.model_config.docling_math_recognition,
                },
                'document_format': results.document_path.suffix.lower(),
            }
            results.processing_metadata = proc_metadata
            
            logger.debug("Metadata extraction completed")
            
        except Exception as e:
            results.add_warning(f"Metadata extraction failed: {str(e)}")
            logger.warning(f"Metadata extraction error: {e}")
    
    def _save_results(self, results: DoclingResults, output_dir: Path):
        """Save processing results to files."""
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save complete results as JSON
            self.file_handler.save_json(
                results.to_dict(),
                output_dir / "docling_results.json"
            )
            
            # Save content in different formats
            if results.markdown_content:
                self.file_handler.save_text(
                    results.markdown_content,
                    output_dir / "content.md"
                )
            
            if results.text_content:
                self.file_handler.save_text(
                    results.text_content,
                    output_dir / "content.txt"
                )
            
            if results.doctags_content:
                self.file_handler.save_text(
                    results.doctags_content,
                    output_dir / "content.doctags"
                )
            
            if results.json_content:
                self.file_handler.save_json(
                    results.json_content,
                    output_dir / "document_structure.json"
                )
            
            # Save structure analysis
            if results.layout_elements:
                self.file_handler.save_json(
                    {
                        "layout_elements": results.layout_elements,
                        "tables": results.tables,
                        "figures": results.figures,
                        "headers": results.headers,
                        "paragraphs": results.paragraphs,
                    },
                    output_dir / "structure_analysis.json"
                )
            
            logger.info(f"Results saved to: {output_dir}")
            
        except Exception as e:
            results.add_error(f"Failed to save results: {str(e)}")
            logger.error(f"Error saving results to {output_dir}: {e}")
    
    def _element_to_dict(self, element) -> Dict[str, Any]:
        """Convert a document element to dictionary representation."""
        try:
            if hasattr(element, 'model_dump'):
                return element.model_dump()
            elif hasattr(element, '__dict__'):
                return {k: v for k, v in element.__dict__.items() if not k.startswith('_')}
            else:
                return {"type": str(type(element)), "content": str(element)}
        except Exception as e:
            logger.warning(f"Failed to convert element to dict: {e}")
            return {"type": "unknown", "error": str(e)}
    
    def _metadata_to_dict(self, metadata) -> Dict[str, Any]:
        """Convert metadata object to dictionary."""
        try:
            if hasattr(metadata, 'model_dump'):
                return metadata.model_dump()
            elif hasattr(metadata, '__dict__'):
                return {k: v for k, v in metadata.__dict__.items() if not k.startswith('_')}
            elif isinstance(metadata, dict):
                return metadata
            else:
                return {"raw": str(metadata)}
        except Exception as e:
            logger.warning(f"Failed to convert metadata to dict: {e}")
            return {"error": str(e)}
    
    def get_processing_stats(self, results_list: List[DoclingResults]) -> Dict[str, Any]:
        """Generate processing statistics for a list of results.
        
        Args:
            results_list: List of DoclingResults
            
        Returns:
            Dictionary with processing statistics
        """
        if not results_list:
            return {"total_documents": 0}
        
        successful = [r for r in results_list if r.success]
        failed = [r for r in results_list if not r.success]
        
        # Calculate timing stats
        processing_times = [r.processing_time for r in results_list if r.processing_time]
        avg_time = sum(processing_times) / len(processing_times) if processing_times else 0
        total_time = sum(processing_times)
        
        # Count content types
        with_tables = sum(1 for r in successful if r.tables)
        with_figures = sum(1 for r in successful if r.figures)
        total_pages = sum(r.page_count or 0 for r in successful)
        
        # Error analysis
        all_errors = []
        all_warnings = []
        for result in results_list:
            all_errors.extend(result.errors)
            all_warnings.extend(result.warnings)
        
        return {
            "total_documents": len(results_list),
            "successful": len(successful),
            "failed": len(failed),
            "success_rate": len(successful) / len(results_list) * 100,
            "total_processing_time": total_time,
            "average_processing_time": avg_time,
            "documents_with_tables": with_tables,
            "documents_with_figures": with_figures,
            "total_pages_processed": total_pages,
            "total_errors": len(all_errors),
            "total_warnings": len(all_warnings),
            "error_messages": all_errors,
            "warning_messages": all_warnings,
        }