"""
Main pipeline orchestration for the Docling + Granite Vision system.

Coordinates document processing workflow, combining Docling document parsing
with Granite Vision analysis for comprehensive document understanding.
"""

import logging
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Iterator
from dataclasses import dataclass, field
import json

from .config import ProcessingConfig, ModelConfig, PipelineResults, setup_logging
from .docling_processor import DocumentProcessor, DoclingResults
from .granite_vision import GraniteVisionAnalyzer, VisionResults
from .ollama_vision import OllamaVisionAnalyzer
from .utils.file_handler import FileHandler, FileMetadata
from .utils.validation import DocumentValidator, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class IntegratedResults:
    """Integrated results from both Docling and Granite Vision processing."""
    
    # Basic information
    document_path: Path
    total_processing_time: float
    success: bool = True
    
    # Component results
    docling_results: Optional[DoclingResults] = None
    vision_results: Optional[VisionResults] = None
    validation_result: Optional[ValidationResult] = None
    
    # Integrated analysis
    combined_analysis: Optional[Dict[str, Any]] = None
    summary: Optional[str] = None
    insights: Optional[List[str]] = None
    recommendations: Optional[List[str]] = None
    
    # Metadata
    processing_metadata: Optional[Dict[str, Any]] = None
    quality_metrics: Optional[Dict[str, Any]] = None
    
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
            "total_processing_time": self.total_processing_time,
            "success": self.success,
            "docling_results": self.docling_results.to_dict() if self.docling_results else None,
            "vision_results": self.vision_results.to_dict() if self.vision_results else None,
            "validation_result": self.validation_result.to_dict() if self.validation_result else None,
            "combined_analysis": self.combined_analysis,
            "summary": self.summary,
            "insights": self.insights,
            "recommendations": self.recommendations,
            "processing_metadata": self.processing_metadata,
            "quality_metrics": self.quality_metrics,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class DocumentAnalysisPipeline:
    """
    Main pipeline for comprehensive document analysis.
    
    Orchestrates the complete workflow from document ingestion through
    Docling processing and Granite Vision analysis to final results.
    """
    
    def __init__(
        self,
        config: Optional[ProcessingConfig] = None,
        model_config: Optional[ModelConfig] = None
    ):
        """Initialize the document analysis pipeline.
        
        Args:
            config: Processing configuration (optional, will use defaults)
            model_config: Model configuration (optional, will use defaults)
        """
        # Load configuration
        from .config import config_manager
        
        self.config = config or config_manager.load_config()
        self.model_config = model_config or config_manager.load_model_config()
        
        # Setup logging
        setup_logging(self.config)
        
        # Initialize components
        self.file_handler = FileHandler(self.config.output_directory)
        self.validator = DocumentValidator()
        self.docling_processor = None
        self.vision_analyzer = None
        
        # Processing statistics
        self.processing_stats = {
            "documents_processed": 0,
            "successful_processes": 0,
            "total_processing_time": 0.0,
            "average_processing_time": 0.0,
        }
        
        # Initialize processors based on configuration
        self._init_processors()
        
        logger.info("DocumentAnalysisPipeline initialized")
    
    def _init_processors(self):
        """Initialize document processors based on configuration."""
        try:
            # Initialize Docling processor
            self.docling_processor = DocumentProcessor(
                self.config,
                self.model_config,
                self.file_handler,
                self.validator
            )
            
            # Initialize Vision analyzer if enabled
            if self.config.enable_vision_analysis:
                if self.model_config.vision_backend == "ollama":
                    self.vision_analyzer = OllamaVisionAnalyzer(
                        self.config,
                        self.model_config,
                        self.file_handler
                    )
                else:  # Default to huggingface
                    self.vision_analyzer = GraniteVisionAnalyzer(
                        self.config,
                        self.model_config,
                        self.file_handler
                    )
            
            logger.info("Document processors initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize processors: {e}")
            raise
    
    def process_document(
        self,
        document_path: Union[str, Path],
        output_dir: Optional[Path] = None,
        save_results: bool = True
    ) -> IntegratedResults:
        """Process a single document through the complete pipeline.
        
        Args:
            document_path: Path to the document to process
            output_dir: Directory to save results (optional)
            save_results: Whether to save processing results
            
        Returns:
            IntegratedResults with complete analysis results
        """
        start_time = time.time()
        doc_path = Path(document_path)
        
        # Create integrated results container
        results = IntegratedResults(
            document_path=doc_path,
            total_processing_time=0.0
        )
        
        try:
            logger.info(f"Starting pipeline processing for: {doc_path}")
            
            # Step 1: Document validation
            validation_result = self.validator.validate_document(doc_path)
            results.validation_result = validation_result
            
            if not validation_result.is_valid:
                for error in validation_result.errors:
                    results.add_error(f"Validation failed: {error}")
                results.total_processing_time = time.time() - start_time
                return results
            
            # Add validation warnings
            for warning in validation_result.warnings:
                results.add_warning(f"Validation warning: {warning}")
            
            # Step 2: Create output directory
            if output_dir is None:
                output_dir = self.file_handler.create_output_directory(
                    self.config.output_directory,
                    doc_path.stem
                )
            
            # Step 3: Docling processing
            docling_results = self.docling_processor.process_document(
                doc_path,
                output_dir=output_dir / "docling" if save_results else None,
                save_results=save_results
            )
            results.docling_results = docling_results
            
            if not docling_results.success:
                for error in docling_results.errors:
                    results.add_error(f"Docling processing failed: {error}")
            
            # Add Docling warnings
            for warning in docling_results.warnings:
                results.add_warning(f"Docling warning: {warning}")
            
            # Step 4: Vision analysis (if enabled and Docling succeeded)
            if self.config.enable_vision_analysis and self.vision_analyzer and docling_results.success:
                vision_results = self.vision_analyzer.analyze_document(
                    doc_path,
                    output_dir=output_dir / "vision" if save_results else None,
                    save_results=save_results
                )
                results.vision_results = vision_results
                
                if not vision_results.success:
                    for error in vision_results.errors:
                        results.add_error(f"Vision analysis failed: {error}")
                
                # Add vision warnings
                for warning in vision_results.warnings:
                    results.add_warning(f"Vision warning: {warning}")
            
            # Step 5: Integrate results
            self._integrate_results(results)
            
            # Step 6: Generate insights and recommendations
            self._generate_insights(results)
            
            # Step 7: Calculate quality metrics
            self._calculate_quality_metrics(results)
            
            # Step 8: Save integrated results
            if save_results:
                self._save_integrated_results(results, output_dir)
            
            # Update processing statistics
            self._update_statistics(results)
            
            results.total_processing_time = time.time() - start_time
            logger.info(f"Pipeline processing completed in {results.total_processing_time:.2f}s: {doc_path}")
            
        except Exception as e:
            results.add_error(f"Pipeline processing failed: {str(e)}")
            results.total_processing_time = time.time() - start_time
            logger.error(f"Pipeline processing error for {doc_path}: {e}")
        
        return results
    
    def process_batch(
        self,
        document_paths: List[Union[str, Path]],
        output_base_dir: Optional[Path] = None,
        save_results: bool = True,
        max_workers: Optional[int] = None
    ) -> List[IntegratedResults]:
        """Process multiple documents in parallel.
        
        Args:
            document_paths: List of document paths to process
            output_base_dir: Base directory for saving results
            save_results: Whether to save processing results
            max_workers: Maximum number of parallel workers
            
        Returns:
            List of IntegratedResults for each processed document
        """
        logger.info(f"Starting batch processing of {len(document_paths)} documents")
        
        # Determine number of workers
        if max_workers is None:
            max_workers = self.config.max_workers or min(4, len(document_paths))
        
        results = []
        
        if max_workers == 1 or len(document_paths) == 1:
            # Sequential processing
            results = self._process_batch_sequential(
                document_paths, output_base_dir, save_results
            )
        else:
            # Parallel processing
            results = self._process_batch_parallel(
                document_paths, output_base_dir, save_results, max_workers
            )
        
        # Generate batch summary
        self._log_batch_summary(results)
        
        return results
    
    def _process_batch_sequential(
        self,
        document_paths: List[Union[str, Path]],
        output_base_dir: Optional[Path],
        save_results: bool
    ) -> List[IntegratedResults]:
        """Process documents sequentially."""
        results = []
        
        for i, doc_path in enumerate(document_paths, 1):
            logger.info(f"Processing document {i}/{len(document_paths)}: {doc_path}")
            
            # Create individual output directory
            if output_base_dir and save_results:
                doc_output_dir = self.file_handler.create_output_directory(
                    output_base_dir, Path(doc_path).stem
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
        
        return results
    
    def _process_batch_parallel(
        self,
        document_paths: List[Union[str, Path]],
        output_base_dir: Optional[Path],
        save_results: bool,
        max_workers: int
    ) -> List[IntegratedResults]:
        """Process documents in parallel."""
        results = [None] * len(document_paths)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_index = {}
            for i, doc_path in enumerate(document_paths):
                # Create individual output directory
                if output_base_dir and save_results:
                    doc_output_dir = self.file_handler.create_output_directory(
                        output_base_dir, Path(doc_path).stem
                    )
                else:
                    doc_output_dir = None
                
                future = executor.submit(
                    self.process_document,
                    doc_path,
                    doc_output_dir,
                    save_results
                )
                future_to_index[future] = i
            
            # Collect results as they complete
            from concurrent.futures import as_completed
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    result = future.result()
                    results[index] = result
                    logger.info(f"Completed processing: {document_paths[index]}")
                except Exception as e:
                    # Create error result
                    error_result = IntegratedResults(
                        document_path=Path(document_paths[index]),
                        total_processing_time=0.0
                    )
                    error_result.add_error(f"Parallel processing failed: {str(e)}")
                    results[index] = error_result
                    logger.error(f"Parallel processing error for {document_paths[index]}: {e}")
        
        return results
    
    def _integrate_results(self, results: IntegratedResults):
        """Integrate Docling and Vision results into combined analysis."""
        try:
            combined = {}
            
            # Combine text content
            if results.docling_results and results.docling_results.text_content:
                combined["extracted_text"] = results.docling_results.text_content
            
            if results.vision_results and results.vision_results.extracted_text:
                combined["visual_text"] = results.vision_results.extracted_text
            
            # Combine structural information
            if results.docling_results:
                combined["document_structure"] = {
                    "layout_elements": results.docling_results.layout_elements,
                    "tables": results.docling_results.tables,
                    "figures": results.docling_results.figures,
                    "headers": results.docling_results.headers,
                    "page_count": results.docling_results.page_count,
                }
            
            # Combine visual analysis
            if results.vision_results:
                combined["visual_analysis"] = {
                    "document_description": results.vision_results.document_description,
                    "chart_analyses": results.vision_results.chart_analyses,
                    "table_analyses": results.vision_results.table_analyses,
                    "figure_descriptions": results.vision_results.figure_descriptions,
                    "layout_understanding": results.vision_results.layout_understanding,
                }
            
            results.combined_analysis = combined
            logger.debug("Results integration completed")
            
        except Exception as e:
            results.add_warning(f"Results integration failed: {str(e)}")
    
    def _generate_insights(self, results: IntegratedResults):
        """Generate insights and recommendations from analysis results."""
        try:
            insights = []
            recommendations = []
            
            # Analyze document characteristics
            if results.docling_results:
                dr = results.docling_results
                
                if dr.page_count:
                    insights.append(f"Document contains {dr.page_count} pages")
                
                if dr.tables:
                    insights.append(f"Found {len(dr.tables)} tables with structured data")
                    recommendations.append("Consider extracting table data for further analysis")
                
                if dr.figures:
                    insights.append(f"Document includes {len(dr.figures)} figures/images")
                
                if dr.headers:
                    insights.append(f"Document structure includes {len(dr.headers)} headers/sections")
            
            # Analyze vision results
            if results.vision_results:
                vr = results.vision_results
                
                if vr.chart_analyses:
                    insights.append(f"Identified {len(vr.chart_analyses)} charts/graphs")
                    recommendations.append("Charts contain data that could be extracted for analysis")
                
                if vr.document_description:
                    insights.append(f"Document type: {vr.document_description[:100]}...")
            
            # Processing performance insights
            if results.total_processing_time > 60:
                recommendations.append("Consider using fast mode for quicker processing of similar documents")
            
            results.insights = insights
            results.recommendations = recommendations
            
        except Exception as e:
            results.add_warning(f"Insight generation failed: {str(e)}")
    
    def _calculate_quality_metrics(self, results: IntegratedResults):
        """Calculate quality metrics for the processing results."""
        try:
            metrics = {}
            
            # Processing success metrics
            docling_success = results.docling_results and results.docling_results.success
            vision_success = results.vision_results and results.vision_results.success
            
            metrics["docling_success"] = docling_success
            metrics["vision_success"] = vision_success
            metrics["overall_success"] = results.success
            
            # Content extraction metrics
            text_extracted = bool(results.docling_results and results.docling_results.text_content)
            structure_analyzed = bool(results.docling_results and results.docling_results.layout_elements)
            visual_analyzed = bool(results.vision_results and results.vision_results.document_description)
            
            metrics["text_extraction_success"] = text_extracted
            metrics["structure_analysis_success"] = structure_analyzed
            metrics["visual_analysis_success"] = visual_analyzed
            
            # Performance metrics
            metrics["total_processing_time"] = results.total_processing_time
            metrics["docling_time"] = results.docling_results.processing_time if results.docling_results else 0
            metrics["vision_time"] = results.vision_results.processing_time if results.vision_results else 0
            
            # Error and warning counts
            metrics["error_count"] = len(results.errors)
            metrics["warning_count"] = len(results.warnings)
            
            results.quality_metrics = metrics
            
        except Exception as e:
            results.add_warning(f"Quality metrics calculation failed: {str(e)}")
    
    def _save_integrated_results(self, results: IntegratedResults, output_dir: Path):
        """Save integrated results to files."""
        try:
            # Save complete integrated results
            self.file_handler.save_json(
                results.to_dict(),
                output_dir / "integrated_results.json"
            )
            
            # Save summary report
            if results.summary or results.insights:
                summary_content = []
                
                if results.summary:
                    summary_content.append(f"# Document Analysis Summary\\n\\n{results.summary}\\n")
                
                if results.insights:
                    summary_content.append("## Key Insights\\n")
                    for insight in results.insights:
                        summary_content.append(f"- {insight}")
                    summary_content.append("")
                
                if results.recommendations:
                    summary_content.append("## Recommendations\\n")
                    for rec in results.recommendations:
                        summary_content.append(f"- {rec}")
                
                self.file_handler.save_text(
                    "\\n".join(summary_content),
                    output_dir / "analysis_summary.md"
                )
            
            logger.info(f"Integrated results saved to: {output_dir}")
            
        except Exception as e:
            results.add_error(f"Failed to save integrated results: {str(e)}")
    
    def _update_statistics(self, results: IntegratedResults):
        """Update processing statistics."""
        self.processing_stats["documents_processed"] += 1
        if results.success:
            self.processing_stats["successful_processes"] += 1
        
        self.processing_stats["total_processing_time"] += results.total_processing_time
        
        if self.processing_stats["documents_processed"] > 0:
            self.processing_stats["average_processing_time"] = (
                self.processing_stats["total_processing_time"] / 
                self.processing_stats["documents_processed"]
            )
    
    def _log_batch_summary(self, results: List[IntegratedResults]):
        """Log summary of batch processing results."""
        successful = sum(1 for r in results if r.success)
        failed = len(results) - successful
        total_time = sum(r.total_processing_time for r in results)
        avg_time = total_time / len(results) if results else 0
        
        logger.info(f"Batch processing summary:")
        logger.info(f"  Total documents: {len(results)}")
        logger.info(f"  Successful: {successful}")
        logger.info(f"  Failed: {failed}")
        logger.info(f"  Success rate: {successful/len(results)*100:.1f}%")
        logger.info(f"  Total time: {total_time:.2f}s")
        logger.info(f"  Average time per document: {avg_time:.2f}s")
    
    def get_processing_statistics(self) -> Dict[str, Any]:
        """Get current processing statistics."""
        return self.processing_stats.copy()
    
    def cleanup(self):
        """Cleanup resources and models."""
        try:
            if self.vision_analyzer:
                self.vision_analyzer.cleanup()
            
            logger.info("Pipeline cleanup completed")
            
        except Exception as e:
            logger.warning(f"Error during pipeline cleanup: {e}")


# Convenience function for simple document processing
def process_document_simple(
    document_path: Union[str, Path],
    mode: str = "standard",
    output_dir: Optional[Path] = None,
    enable_vision: bool = True
) -> IntegratedResults:
    """Simple interface for processing a single document.
    
    Args:
        document_path: Path to the document
        mode: Processing mode ('fast', 'standard', 'comprehensive')
        output_dir: Output directory (optional)
        enable_vision: Whether to enable vision analysis
        
    Returns:
        IntegratedResults with processing results
    """
    from .config import ProcessingConfig, ModelConfig
    
    # Create configuration
    config = ProcessingConfig(
        mode=mode,
        enable_vision_analysis=enable_vision
    )
    
    model_config = ModelConfig()
    
    # Create and run pipeline
    pipeline = DocumentAnalysisPipeline(config, model_config)
    
    try:
        result = pipeline.process_document(
            document_path,
            output_dir=output_dir,
            save_results=output_dir is not None
        )
        return result
    finally:
        pipeline.cleanup()